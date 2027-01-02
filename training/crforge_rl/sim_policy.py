"""Fixed FirstLight inference over seat-local crforge game states."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from math import floor, isfinite, sqrt
from operator import index
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from cr_agent.policy import spell_view
from cr_agent.policy.firstlight_adapter import (
    BOARD_HEIGHT,
    BOARD_WIDTH,
    GRID_HEIGHT,
    GRID_WIDTH,
    FirstLightAdapter,
    _physical_mask_for,
    cr_tile_to_firstlight,
)
from cr_agent.policy.firstlight_v4.catalogs import UNKNOWN_CARD_VOCAB_ID
from cr_agent.policy.firstlight_v4.config import CHILD_FEATURE_NAMES, GROUP_FEATURE_NAMES
from cr_agent.policy.firstlight_v4.tensors import (
    BattleGroupSetV4,
    RecurrentPolicyStateV4,
    concatenate_padded_tensor_records,
)
from cr_agent.state.schemas import ActionCommand, GameState
from cr_agent.state.tables import Catalog, resolve_card_name


WAIT = 0
_HAND_SLOTS = 4
_BOARD_CELLS = GRID_WIDTH * GRID_HEIGHT
_PLAY_ACTIONS = _HAND_SLOTS * _BOARD_CELLS
_TICK_SECONDS = 0.05
Mask = Sequence[int | bool] | np.ndarray


# Action codec from crforge python/crforge_env/schema.py
# @ 4fc26db10e3b83ce08f9b99b31e0ab5360b06af1 (https://github.com/voonhous/crforge).
def encode_play(slot: int, x: int, y: int) -> int:
    """Encode a 0-based hand slot and integer tile indices in the seat's frame."""
    slot, x, y = index(slot), index(x), index(y)
    if not (0 <= slot < _HAND_SLOTS and 0 <= x < GRID_WIDTH and 0 <= y < GRID_HEIGHT):
        raise ValueError(f"no play for slot {slot} at tile ({x}, {y})")
    return 1 + slot * _BOARD_CELLS + y * GRID_WIDTH + x


def decode_play(action: int) -> tuple[int, int, int]:
    """Return (slot, x, y); wait and ability actions are not play actions."""
    action = index(action)
    if not 1 <= action <= _PLAY_ACTIONS:
        raise ValueError(f"not a play action: {action}")
    slot, cell = divmod(action - 1, _BOARD_CELLS)
    y, x = divmod(cell, GRID_WIDTH)
    return slot, x, y


@dataclass
class MaskStats:
    """Counts of proposed plays; displacement is measured only for moved plays."""

    exact: int = 0
    projected: int = 0
    closed_slot: int = 0
    displacement_sum: float = 0.0

    @property
    def plays(self) -> int:
        return self.exact + self.projected + self.closed_slot

    @property
    def mean_displacement(self) -> float:
        return self.displacement_sum / self.projected if self.projected else 0.0


def project_play(action: int, mask: Mask, stats: MaskStats) -> int:
    """Keep an open play, move it within its slot, or wait if the slot is shut."""
    action = index(action)
    if action == WAIT:
        return WAIT
    slot, x, y = decode_play(action)
    mask = np.asarray(mask)
    if mask.ndim != 1 or mask.size < 1 + _PLAY_ACTIONS:
        raise ValueError("expected a flat crforge action mask including wait and all plays")
    if mask[action]:
        stats.exact += 1
        return action
    start = 1 + slot * _BOARD_CELLS
    cells = np.flatnonzero(mask[start : start + _BOARD_CELLS])
    if not cells.size:
        stats.closed_slot += 1
        return WAIT
    rows, cols = np.divmod(cells, GRID_WIDTH)
    distances_sq = (cols - x) ** 2 + (rows - y) ** 2
    nearest = int(distances_sq.argmin())  # Equal distances prefer lower row-major indices.
    stats.projected += 1
    stats.displacement_sum += sqrt(int(distances_sq[nearest]))
    return start + int(cells[nearest])


class CachedFirstLightAdapter(FirstLightAdapter):
    """FirstLightAdapter with a pure placement-mask cache.

    ``_physical_mask_for`` depends only on the resolved card name/kind and the
    destroyed enemy lanes (it explicitly discards ``ready`` and ``state``).
    Caching its result changes no encoded field; ``test_cached_adapter_encode
    _matches_base`` asserts field-by-field equality against the base adapter.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._placement_cache: dict[tuple, tuple[list[list[bool]], int]] = {}
        # Keyed by id(): every row list handed out is kept alive by _placement_cache.
        self._placement_tensors: dict[int, tuple[torch.Tensor, float]] = {}
        # Constant records; nothing downstream writes to an encoded observation.
        self._empties = super()._empty_effects(), super()._empty_events(), super()._empty_edges()

    def _empty_effects(self):
        return self._empties[0]

    def _empty_events(self):
        return self._empties[1]

    def _empty_edges(self):
        return self._empties[2]

    def _placement(self, rows):
        found = self._placement_tensors.get(id(rows))
        if found is None:
            found = self._placement_tensors[id(rows)] = super()._placement(rows)
        return found

    def _candidates(self, state: GameState) -> list[dict]:
        elixir = min(10.0, max(0.0, float(state.own_elixir)))
        destroyed = self._open_lanes()
        plan = []
        for slot in state.hand:
            vocab = self._candidate_vocab(slot)
            cost = self.card_cost(slot.name, slot.cost) if slot.name else int(slot.cost or 0)
            resolved_name = resolve_card_name(slot.name) if slot.name else None
            kind = "unknown"
            if self.catalog is not None and slot.name:
                stats = self.catalog.get(slot.name)
                kind = "unknown" if stats is None else stats.kind
            legal = bool(slot.ready)
            if legal:
                key = (resolved_name, kind, destroyed)
                cached = self._placement_cache.get(key)
                if cached is None:
                    placement_rows = _physical_mask_for(
                        card_name=resolved_name,
                        card_kind=kind,
                        ready=legal,
                        state=state,
                        destroyed=destroyed,
                    )
                    legal_tiles = sum(1 for row in placement_rows for cell in row if cell)
                    cached = (placement_rows, legal_tiles)
                    self._placement_cache[key] = cached
                placement_rows, legal_tiles = cached
            else:
                placement_rows = None
                legal_tiles = 0
            plan.append(
                {
                    "slot": int(slot.index),
                    "legal": legal,
                    "vocab": int(vocab if vocab >= 2 or (legal and vocab == UNKNOWN_CARD_VOCAB_ID) else 0),
                    "form": 1 if slot.evolution_ready else 0,
                    "cost": float(cost if legal else 0.0),
                    "kind": kind,
                    "name": resolved_name,
                    "elixir": elixir,
                    "placement_rows": placement_rows,
                    "legal_tiles": legal_tiles,
                }
            )
        return plan

    def _planes(self, state: GameState):
        """Equivalent to FirstLightAdapter._planes, without a tensor operation per unit."""
        config = self.config
        height, width = int(config.board_height), int(config.board_width)
        planes = np.zeros((1, int(config.explicit_spatial_channels), height, width), dtype=np.float32)
        for unit in state.units:
            if unit.side not in {"ally", "enemy"} or unit.category == spell_view.AREA:
                continue
            fx, fy = cr_tile_to_firstlight(unit.x, unit.y)
            cell_x = min(width - 1, max(0, int(fx)))
            cell_y = min(height - 1, max(0, int(fy)))
            base = 0 if unit.side == "ally" else 7
            if base + 6 >= planes.shape[1]:
                continue
            category = {"building": 2, "spell_projectile": 3}.get(unit.category, 1 if unit.air else 0)
            planes[0, base + category, cell_y, cell_x] += np.float32(1.)
            planes[0, base + 4, cell_y, cell_x] += np.float32(0. if unit.hp_ratio is None else unit.hp_ratio)
        return torch.from_numpy(planes)

    def _groups(self, state: GameState):
        """Equivalent to FirstLightAdapter._groups, writing only active rows."""
        config = self.config
        units = [unit for unit in state.units if unit.side in {"ally", "enemy", "unknown"}][
            :int(config.max_battle_groups)]
        group_count = int(config.max_battle_groups)
        child_count = int(config.max_children_total)
        group_width = int(config.group_feature_dim)
        child_width = int(config.child_feature_dim)
        cache = self.__dict__.setdefault("_group_templates", {})
        key = (group_count, child_count, group_width, child_width)
        template = cache.get(key)
        if template is None:
            template = cache[key] = {
                "source_card_vocab_id": torch.zeros(1, group_count, dtype=torch.long),
                "group_type": torch.zeros(1, group_count, dtype=torch.long),
                "owner_type": torch.full((1, group_count), 2, dtype=torch.long),
                "runtime_form": torch.zeros(1, group_count, dtype=torch.long),
                "features": torch.zeros(1, group_count, group_width, dtype=torch.float32),
                "position": torch.zeros(1, group_count, 2, dtype=torch.float32),
                "extent": torch.zeros(1, group_count, 4, dtype=torch.float32),
                "mask": torch.zeros(1, group_count, dtype=torch.bool),
                "child_archetype_id": torch.zeros(1, child_count, dtype=torch.long),
                "child_group_index": torch.zeros(1, child_count, dtype=torch.long),
                "child_type": torch.zeros(1, child_count, dtype=torch.long),
                "child_features": torch.zeros(1, child_count, child_width, dtype=torch.float32),
                "child_position": torch.zeros(1, child_count, 2, dtype=torch.float32),
                "child_extent": torch.zeros(1, child_count, 4, dtype=torch.float32),
                "child_radius": torch.zeros(1, child_count, dtype=torch.float32),
                "child_mask": torch.zeros(1, child_count, dtype=torch.bool),
            }
        out = {name: tensor.clone() for name, tensor in template.items()}
        count = len(units)
        if count:
            member_idx = GROUP_FEATURE_NAMES.index("member_count_over_16")
            group_hp_idx = GROUP_FEATURE_NAMES.index("mean_hitpoints_ratio")
            child_hp_idx = CHILD_FEATURE_NAMES.index("hitpoints_ratio")
            child_x_idx = CHILD_FEATURE_NAMES.index("x_over_board_width")
            child_y_idx = CHILD_FEATURE_NAMES.index("y_over_board_height")
            source, gtype, owner, form = [], [], [], []
            gfeat, gpos, gext, gmask = [], [], [], []
            archetype, child_group, child_type = [], [], []
            cfeat, cpos, cext, cmask, cradius = [], [], [], [], []
            for index, unit in enumerate(units):
                vocab = self.vocab_of(unit.name)
                fx, fy = cr_tile_to_firstlight(unit.x, unit.y)
                side = 0 if unit.side == "ally" else 1 if unit.side == "enemy" else 2
                building = unit.category == "building"
                half = 0.6 if building else spell_view.radius(unit)
                spell = spell_view.is_spell(unit)
                feature = [0.0] * group_width
                if member_idx < group_width:
                    feature[member_idx] = 1.0 / 16.0
                hp = 0.0 if spell else 1.0 if unit.hp_ratio is None else float(unit.hp_ratio)
                if group_hp_idx < group_width:
                    feature[group_hp_idx] = hp
                child = [0.0] * child_width
                if child_hp_idx < child_width:
                    child[child_hp_idx] = hp
                if child_x_idx < child_width:
                    child[child_x_idx] = fx / BOARD_WIDTH
                if child_y_idx < child_width:
                    child[child_y_idx] = fy / BOARD_HEIGHT
                source.append(vocab if vocab >= 2 else UNKNOWN_CARD_VOCAB_ID)
                if spell:
                    spell_view.describe(unit, feature, child)
                gtype.append(spell_view.AREA_GROUP if unit.category == spell_view.AREA else 0)
                owner.append(side)
                form.append(1 if unit.evolved or unit.category == "evolution" else 0)
                gfeat.append(feature)
                gpos.append((fx, fy))
                gext.append((fx - half, fy - half, fx + half, fy + half))
                gmask.append(True)
                archetype.append(UNKNOWN_CARD_VOCAB_ID)
                child_group.append(index)
                child_type.append(1 if building else spell_view.CHILD_TYPE.get(unit.category, 0))
                cfeat.append(child)
                cpos.append((fx, fy))
                cext.append((fx - half, fy - half, fx + half, fy + half))
                cmask.append(True)
                cradius.append(spell_view.radius(unit))
            out["source_card_vocab_id"].numpy()[0, :count] = source
            out["group_type"].numpy()[0, :count] = gtype
            out["owner_type"].numpy()[0, :count] = owner
            out["runtime_form"].numpy()[0, :count] = form
            out["features"].numpy()[0, :count] = gfeat
            out["position"].numpy()[0, :count] = gpos
            out["extent"].numpy()[0, :count] = gext
            out["mask"].numpy()[0, :count] = gmask
            out["child_archetype_id"].numpy()[0, :count] = archetype
            out["child_group_index"].numpy()[0, :count] = child_group
            out["child_type"].numpy()[0, :count] = child_type
            out["child_features"].numpy()[0, :count] = cfeat
            out["child_position"].numpy()[0, :count] = cpos
            out["child_extent"].numpy()[0, :count] = cext
            out["child_mask"].numpy()[0, :count] = cmask
            out["child_radius"].numpy()[0, :count] = cradius
        return BattleGroupSetV4(**out)


@dataclass
class _SeatMemory:
    adapter: FirstLightAdapter
    recurrent: RecurrentPolicyStateV4
    last_tick: int | None = None
    next_decision: float | int | None = None


class BatchedFirstLight:
    """Share one network, but retain one adapter, policy clock and LSTM per seat.

    ``encoding_s`` and ``inference_s`` are cumulative wall seconds. Encoding
    includes CPU collation; inference includes device transfers and synchronized
    CUDA completion, but excludes simulator-mask projection.
    """

    def __init__(
        self,
        net,
        bundle: dict,
        catalog: Catalog | None = None,
        *,
        temperature: float = 0.0,
        decision_ticks: int = 5,
        legacy_names: bool = False,
    ) -> None:
        self.net = net.eval()
        self.device = next(net.parameters()).device
        self.catalog = catalog
        self.bundle = bundle  # Treat as read-only; evaluators can share the raw bundle.
        self._names = dict(bundle.get("name_to_vocab") or {})
        self._raw_ids = tuple(int(value) for value in bundle["raw_card_ids"])
        self._legacy_names = legacy_names
        self.temperature = float(temperature)
        self.decision_ticks = index(decision_ticks)
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if self.decision_ticks < 1:
            raise ValueError("decision_ticks must be positive")
        self._seats: dict[Hashable, _SeatMemory] = {}
        self.stats = MaskStats()
        self.encoding_s = 0.0
        self.inference_s = 0.0
        self.batch_calls = 0
        self.policy_steps = 0

    @classmethod
    def load(
        cls,
        path: str | Path,
        catalog: Catalog | None = None,
        device: torch.device | str | None = None,
        *,
        bundle_path: str | Path | None = None,
        temperature: float = 0.0,
        decision_ticks: int = 5,
        legacy_names: bool = False,
    ) -> BatchedFirstLight:
        """Load a local checkpoint and catalog bundle without modifying weights."""
        from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model

        bundle = load_catalog_bundle(bundle_path)
        net = load_firstlight_model(path, bundle=bundle, device=device)
        return cls(
            net, bundle, catalog, temperature=temperature, decision_ticks=decision_ticks,
            legacy_names=legacy_names,
        )

    def reset(self, seat: Hashable) -> None:
        """Forget one seat, without changing the others or the cumulative counters."""
        self._seats.pop(seat, None)

    def _new_seat(self) -> _SeatMemory:
        adapter = CachedFirstLightAdapter(
            self.net.config, self._names, self._raw_ids, self.catalog, legacy_names=self._legacy_names,
        )
        return _SeatMemory(adapter, self.net.initial_state(1, device=self.device))

    @torch.inference_mode()
    def act(
        self,
        requests: Mapping[Hashable, tuple[GameState, Mask]],
        *,
        ticks: Mapping[Hashable, int] | None = None,
    ) -> dict[Hashable, int]:
        """Return one action per request, using native ticks when supplied.

        For simulator calls, ``ticks`` must contain the engine tick for each
        requested seat. Native cadence is independent of the gameplay clock,
        which can start late or freeze. When omitted, use live-style elapsed
        seconds as the cadence clock.
        """
        actions = dict.fromkeys(requests, WAIT)
        due_rows = []
        batches = []
        native = ticks is not None
        period = self.decision_ticks if native else self.decision_ticks * _TICK_SECONDS
        epsilon = 0 if native else 1e-9
        start = perf_counter()
        for seat, (state, mask) in requests.items():
            if state.screen != "battle":
                self.reset(seat)
                continue
            memory = self._seats.get(seat)
            elapsed = float(state.elapsed_s)
            tick = index(ticks[seat]) if ticks is not None else None
            if tick is not None and tick < 0:
                raise ValueError(f"native tick must be nonnegative for seat {seat!r}")
            if memory is not None:
                if tick is not None:
                    rewind = memory.last_tick is None or tick < memory.last_tick
                else:
                    rewind = memory.last_tick is not None or elapsed < memory.adapter.last_t
            else:
                rewind = False
            if memory is None or rewind:
                memory = self._seats[seat] = self._new_seat()
            memory.last_tick = tick
            memory.adapter.note_time(state)
            clock = elapsed if tick is None else tick
            due = memory.next_decision
            if due is not None and clock + epsilon < due:
                continue
            batch, plan = memory.adapter.encode(state)
            batches.append(batch)
            due_rows.append((seat, memory, mask, plan, clock, due))

        if not batches:
            return actions
        batch = concatenate_padded_tensor_records(tuple(batches))
        self.encoding_s += perf_counter() - start

        # Bracket the timed block so queued CUDA work does not under- or over-count it.
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        batch = batch.to(self.device)
        recurrent = concatenate_padded_tensor_records(tuple(row[1].recurrent for row in due_rows))
        output = self._infer(batch, recurrent)
        # command_from only reads the gate, count and first micro-action, like live.
        picked = output.actions
        picked_cpu = torch.stack(
            (picked.gate, picked.micro_action_count, picked.candidate_index[:, 0], picked.target_cell[:, 0]),
            dim=1,
        ).cpu()
        for row, (_, memory, _, _, _, _) in enumerate(due_rows):
            memory.recurrent = RecurrentPolicyStateV4(
                hidden=output.next_state.hidden[row : row + 1].clone(),
                cell=output.next_state.cell[row : row + 1].clone(),
            )
        if cuda:
            torch.cuda.synchronize(self.device)
        self.inference_s += perf_counter() - start
        self.batch_calls += 1
        self.policy_steps += len(due_rows)

        for row, (seat, memory, mask, plan, clock, due) in enumerate(due_rows):
            gate, count, candidate, target = picked_cpu[row : row + 1].T
            single = SimpleNamespace(
                actions=SimpleNamespace(gate=gate, micro_action_count=count,
                                        candidate_index=candidate[:, None], target_cell=target[:, None])
            )
            command = memory.adapter.command_from(single, plan)
            proposed = _command_action(command)
            executed = project_play(proposed, mask, self.stats)
            actions[seat] = executed
            # Preserve the live adapter's vocab/form, but remember the tile that
            # was actually sent; a fully closed slot is an executed wait.
            if executed == WAIT:
                memory.adapter.remember_wait()
            elif executed != proposed:
                _, x, y = decode_play(executed)
                previous = memory.adapter.previous
                memory.adapter.remember_action(previous["vocab"], previous["form"], y * GRID_WIDTH + x)
            # Keep cadence through small delays, re-anchor after a skipped period.
            anchor = clock if due is None or clock + epsilon >= due + period else due
            memory.next_decision = anchor + period
        return actions

    def _infer(self, batch, recurrent):
        if self.temperature == 0.0:
            return self.net.act(batch, recurrent, validate=False)
        # The public act() is argmax-only. Use live's sampling entry point once
        # for the entire batch and restore the shared network's settings.
        net = self.net
        gate = net.ppo_gate_temperature
        action = net.ppo_action_temperature
        sampling = net.ppo_rollout_sampling
        try:
            net.set_ppo_gate_temperature(max(self.temperature, 1e-6))
            net.set_ppo_action_temperature(max(self.temperature, 1e-6))
            net.set_ppo_rollout_sampling(True)
            return net.sample_for_ppo_rollout(batch, recurrent, validate=False)
        finally:
            net.set_ppo_gate_temperature(gate)
            net.set_ppo_action_temperature(action)
            net.set_ppo_rollout_sampling(sampling)


def _command_action(command: ActionCommand) -> int:
    if command.kind == "wait":
        return WAIT
    assert command.card_slot is not None and command.target_x is not None and command.target_y is not None
    # The live adapter returns continuous tile centres in the seat's own frame.
    return encode_play(command.card_slot, floor(command.target_x), floor(command.target_y))
