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

from cr_agent.policy.firstlight_adapter import GRID_HEIGHT, GRID_WIDTH, FirstLightAdapter
from cr_agent.policy.firstlight_v4.tensors import (
    RecurrentPolicyStateV4,
    concatenate_padded_tensor_records,
)
from cr_agent.state.schemas import ActionCommand, GameState
from cr_agent.state.tables import Catalog, resolve_card_name

from .sim_state import CRFORGE_ALIASES


WAIT = 0
_HAND_SLOTS = 4
_BOARD_CELLS = GRID_WIDTH * GRID_HEIGHT
_PLAY_ACTIONS = _HAND_SLOTS * _BOARD_CELLS
_TICK_SECONDS = 0.05
Mask = Sequence[int | bool] | np.ndarray


def _adapter_names(names: Mapping[str, int], catalog: Catalog | None) -> dict[str, int]:
    """Add declared canonical aliases without overriding native vocabulary IDs."""
    result = dict(names)
    inferred: dict[str, set[int]] = {}
    catalog_aliases = catalog.aliases if catalog is not None else {}
    for key, vocab in names.items():
        # Do not infer from spelling, entity suffixes or prototype similarity.
        alias = CRFORGE_ALIASES.get(key, catalog_aliases.get(key))
        if alias is None:
            continue
        target = resolve_card_name(alias)
        if target in names or (catalog is not None and target not in catalog.cards):
            continue
        inferred.setdefault(target, set()).add(int(vocab))
    for target, ids in inferred.items():
        if len(ids) == 1:
            result[target] = next(iter(ids))
    return result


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
    ) -> None:
        self.net = net.eval()
        self.device = next(net.parameters()).device
        self.catalog = catalog
        self._names = _adapter_names(bundle.get("name_to_vocab") or {}, catalog)
        self._raw_ids = tuple(int(value) for value in bundle["raw_card_ids"])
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
    ) -> BatchedFirstLight:
        """Load a local checkpoint and catalog bundle without modifying weights."""
        from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model

        bundle = load_catalog_bundle(bundle_path)
        net = load_firstlight_model(path, bundle=bundle, device=device)
        return cls(net, bundle, catalog, temperature=temperature, decision_ticks=decision_ticks)

    def reset(self, seat: Hashable) -> None:
        """Forget one seat, without changing the others or the cumulative counters."""
        self._seats.pop(seat, None)

    def _new_seat(self) -> _SeatMemory:
        adapter = FirstLightAdapter(self.net.config, self._names, self._raw_ids, self.catalog)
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
