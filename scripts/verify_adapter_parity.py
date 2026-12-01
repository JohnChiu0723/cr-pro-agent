"""部署忠實度：視覺 FirstLightAdapter 對上 yes-delay 上游 tensorizer。

從 data/firstlight_tv/*.npz 或 data/bc_dataset/*.npz 讀狀態。
欄位是 states 的 json 才算一份可重建的對局狀態；不夠 200 筆時，
用固定種子補一份 parity_corpus.npz。比對觀測張量、合法落點、
argmax 格子，以及 top-k 動作機率的 KL。

src/cr_agent 不 import 這個檔，也不 import external。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YES = ROOT / "external" / "FirstLight_CR" / "external" / "FirstLight_CR-yes-delay"
sys.path.insert(0, str(YES))
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_store import legal_mask_from_plan
from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_checkpoint, load_firstlight_model
from cr_agent.policy.firstlight_v4.decoding import (
    ShadowCandidateLegality as VendoredShadow,
    elixir_multiplier_from_match_scalars as vendored_elixir,
)
from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState, TowerState
from cr_agent.state.tables import CardStats, Catalog


CORPUS = ROOT / "data" / "firstlight_tv" / "parity_corpus.npz"
REPORT = ROOT / "runs" / "parity" / "adapter_parity.json"
TOP_K = 8
KL_LIMIT = 1e-5


def _snake(name: str) -> str:
    chars: list[str] = []
    for index, char in enumerate(name):
        previous = name[index - 1] if index else ""
        nxt = name[index + 1] if index + 1 < len(name) else ""
        if char.isupper() and index and (previous.islower() or (previous.isupper() and nxt.islower())):
            chars.append("_")
        chars.append(char.lower())
    return "".join(chars).replace("-", "_").replace(" ", "_")


def _load_json_states(folder: Path) -> list[dict]:
    import numpy as np

    if not folder.is_dir():
        return []
    found: list[dict] = []
    for path in sorted(folder.glob("*.npz")):
        payload = np.load(path, allow_pickle=False)
        try:
            if "states" not in payload.files:
                continue
            for raw in payload["states"].tolist():
                found.append(json.loads(str(raw)))
        finally:
            payload.close()
    return found


def _write_corpus(path: Path, states: list[dict]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.array([json.dumps(item, ensure_ascii=False) for item in states])
    np.savez_compressed(path, states=encoded)


def _kind(spec) -> str:
    return str(getattr(spec.kind, "value", spec.kind))


class Upstream:
    def __init__(self) -> None:
        import torch
        from native_runner.arena import card_placement_mask
        from native_runner.card_logic import build_static_card_logic_catalog
        from native_runner.card_specs import build_card_catalog
        from native_runner.contracts import (
            ActionKind,
            ActionMaskV1,
            ObservationTier,
            ObservationV1,
            PlayerStateV1,
            TimeStateV1,
            TowerStateV1,
        )
        from native_runner.effect_catalog import build_effect_catalog
        from native_runner.projectile_catalog import build_projectile_catalog
        from native_runner.training.tracking import DeterministicPublicTracker
        from native_runner.training.v4.catalog import (
            AbilityCatalogV1,
            CardCatalogV1,
            EntityArchetypeCatalogV1,
            normal_mode_card_specs,
        )
        from native_runner.training.v4.decoding import (
            ShadowCandidateLegality,
            elixir_multiplier_from_match_scalars,
        )
        from native_runner.training.v4.mechanics import EffectSemanticCatalogV1, MechanicProfileCatalogV1
        from native_runner.training.v4.model import UniversalCardPolicyV4
        from native_runner.training.v4.tensorizer import UniversalObservationTensorizerV4

        native = build_card_catalog()
        specs = {int(spec.card_id): spec for spec in native.specs}
        cards = CardCatalogV1.from_card_spec_catalog(native)
        static_logic = build_static_card_logic_catalog(card_catalog=native)
        projectile = build_projectile_catalog(static_logic)
        normal = normal_mode_card_specs(native.by_id, require_frozen_baseline=True)
        abilities = AbilityCatalogV1.from_card_spec_catalog(native)
        archetypes = EntityArchetypeCatalogV1.from_card_specs(
            normal, static_logic=static_logic, projectile_catalog=projectile
        )
        effects = EffectSemanticCatalogV1.from_native_catalog(
            normal, static_logic=static_logic, native_effect_catalog=build_effect_catalog(static_logic)
        )
        mechanics = MechanicProfileCatalogV1.from_compiled()
        bundle = load_catalog_bundle(ROOT / "models" / "firstlight" / "catalog_bundle.pt")
        payload = load_checkpoint(ROOT / "models" / "firstlight" / "everlight.pt")
        if tuple(int(item) for item in cards.raw_card_ids) != tuple(int(item) for item in bundle["raw_card_ids"]):
            raise RuntimeError("catalog bundle 的卡序和 yes-delay 目錄不一致")
        self.torch = torch
        self.specs = specs
        self.cards = cards
        self.abilities = abilities
        self.archetypes = archetypes
        self.effects = effects
        self.mechanics = mechanics
        self.names = dict(bundle.get("name_to_vocab") or {})
        self.raw_ids = tuple(int(item) for item in bundle["raw_card_ids"])
        self.bundle = bundle
        self.payload = payload
        self.placement = card_placement_mask
        self.tracker_type = DeterministicPublicTracker
        self.tensorizer_type = UniversalObservationTensorizerV4
        self.policy_type = UniversalCardPolicyV4
        self.shadow_type = ShadowCandidateLegality
        self.elixir_fn = elixir_multiplier_from_match_scalars
        self.contracts = {
            "ActionKind": ActionKind,
            "ActionMaskV1": ActionMaskV1,
            "ObservationTier": ObservationTier,
            "ObservationV1": ObservationV1,
            "PlayerStateV1": PlayerStateV1,
            "TimeStateV1": TimeStateV1,
            "TowerStateV1": TowerStateV1,
        }
        self.pool = self._pool()
        self.ruleset = "a" * 64
        self._masks: dict[tuple, object] = {}

    def _pool(self) -> list[dict]:
        pool = []
        for card_id in self.cards.raw_card_ids:
            spec = self.specs[int(card_id)]
            if getattr(spec, "ability_ids", None):
                continue
            if int(card_id) == 28_000_006:
                continue
            key = _snake(spec.name)
            if key not in self.names:
                key = key.replace("_", "")
            if key not in self.names:
                continue
            kind = _kind(spec)
            if kind == "building":
                continue
            cost = spec.elixir_cost
            if cost is None:
                continue
            pool.append({"id": int(card_id), "name": key, "cost": int(cost), "kind": kind})
        if len(pool) < 16:
            raise RuntimeError(f"可用卡只有 {len(pool)} 張，不夠組多樣牌組")
        return pool

    def mask_rows(self, card_id: int, lanes: tuple[str, ...]):
        key = (int(card_id), lanes)
        cached = self._masks.get(key)
        if cached is None:
            cached = self.placement(
                self.specs[int(card_id)],
                0,
                ruleset_id=self.ruleset,
                destroyed_enemy_princess_lanes=lanes,
            )
            self._masks[key] = cached
        return cached

    def fresh_tensorizer(self, deck: tuple[int, ...], config):
        return self.tensorizer_type(
            actor_owner=0,
            card_catalog=self.cards,
            ability_catalog=self.abilities,
            entity_archetype_catalog=self.archetypes,
            effect_catalog=self.effects,
            card_specs={int(card_id): self.specs[int(card_id)] for card_id in self.cards.raw_card_ids},
            deck=deck,
            deck_roles={int(card_id): (False, False) for card_id in deck},
            config=config,
            tracker=self.tracker_type(
                decks={0: deck, 1: deck},
                card_costs={int(card_id): float(self.specs[int(card_id)].elixir_cost) for card_id in deck},
                ability_cost_by_owner={0: 1.0, 1: 1.0},
                ability_cooldown_ms_by_owner={0: 1000, 1: 1000},
                evolution_cycle_required={},
            ),
        )


def generate_states(upstream: Upstream, count: int, seed: int = 15535) -> list[dict]:
    import random

    rng = random.Random(seed)
    pool = upstream.pool
    states = []
    while len(states) < count:
        deck = rng.sample(pool, 8)
        hand = deck[:4]
        cycle = deck[4:]
        ready = [True, True, True, True]
        for index in rng.sample(range(4), rng.choice((0, 0, 1, 2))):
            ready[index] = False
        if not any(ready):
            ready[0] = True
        lanes = []
        left = rng.random() < 0.25
        right = rng.random() < 0.25
        if left:
            lanes.append("left")
        if right:
            lanes.append("right")
        ratios = {
            "ally_king": rng.choice((1.0, 0.75, 0.5)),
            "ally_left": rng.choice((1.0, 0.5, 0.25)),
            "ally_right": rng.choice((1.0, 0.5, 0.25)),
            "enemy_king": rng.choice((1.0, 0.75, 0.5)),
            "enemy_left": 0.0 if left else rng.choice((1.0, 0.5, 0.25)),
            "enemy_right": 0.0 if right else rng.choice((1.0, 0.5, 0.25)),
        }
        revealed = rng.sample(pool, rng.choice((0, 0, 1, 2, 3)))
        phase = rng.choice((1, 1, 2, 3))
        overtime = phase > 1 and rng.random() < 0.3
        elapsed = rng.choice((5.0, 20.0, 45.0, 90.0, 150.0, 170.0))
        remaining = max(0.0, (300.0 if overtime else 180.0) - elapsed)
        states.append(
            {
                "deck": [item["name"] for item in deck],
                "deck_ids": [item["id"] for item in deck],
                "hand": [
                    {"name": item["name"], "cost": item["cost"], "kind": item["kind"], "id": item["id"], "ready": flag}
                    for item, flag in zip(hand, ready)
                ],
                "next": {"name": cycle[0]["name"], "cost": cycle[0]["cost"], "id": cycle[0]["id"]},
                "cycle_ids": [item["id"] for item in cycle],
                "own_elixir": rng.choice((0.0, 2.5, 4.0, 5.5, 7.0, 9.0, 10.0)),
                "enemy_high": rng.choice((0.0, 2.0, 4.0, 6.5, 8.0, 10.0)),
                "phase": phase,
                "overtime": overtime,
                "elapsed_s": elapsed,
                "time_left_s": remaining,
                "lanes": lanes,
                "towers": ratios,
                "revealed": [{"name": item["name"], "id": item["id"]} for item in revealed],
            }
        )
    return states


def _tower_pair(kind: str, ratio: float) -> tuple[float, float, bool]:
    maximum = 4000.0 if kind == "king" else 3000.0
    current = 0.0 if ratio <= 0.0 else maximum * float(ratio)
    return current, maximum, current > 0.0


def game_state(record: dict) -> GameState:
    towers = {}
    for key, ratio in record["towers"].items():
        kind = "king" if "king" in key else "princess"
        current, maximum, _alive = _tower_pair(kind, float(ratio))
        if float(ratio) <= 0.0:
            towers[key] = TowerState(hp=maximum, hp_ratio=0.0)
        else:
            towers[key] = TowerState(hp=current, hp_ratio=float(ratio))
    hand = tuple(
        CardSlot(index, item["name"], int(item["cost"]), bool(item["ready"]))
        for index, item in enumerate(record["hand"])
    )
    nxt = record["next"]
    return GameState(
        elapsed_s=float(record["elapsed_s"]),
        phase=int(record["phase"]),
        own_elixir=float(record["own_elixir"]),
        hand=hand,
        next_card=CardSlot(0, nxt["name"], int(nxt["cost"]), False),
        opponent_elixir=ElixirInterval(0.0, float(record["enemy_high"])),
        opponent_cycle=CycleState(
            known_cards=tuple(item["name"] for item in record["revealed"]),
            play_log=(),
            hand=None,
            hand_excluded=(),
            unseen_count=max(0, 8 - len(record["revealed"])),
            evolution_charges={},
            evolution_ready=(),
            ready_in_hand=(),
        ),
        time_left_s=float(record["time_left_s"]),
        overtime=bool(record["overtime"]),
        towers=towers,
        screen="battle",
        own_deck=tuple(record["deck"]),
    )


def observation(upstream: Upstream, record: dict, tick: int):
    contracts = upstream.contracts
    lanes = tuple(record["lanes"])
    placements = {}
    hand_slots = []
    for slot, item in enumerate(record["hand"]):
        legal = bool(item["ready"])
        hand_slots.append(legal)
        if not legal:
            continue
        mask = upstream.mask_rows(int(item["id"]), lanes)
        placements[str(slot)] = {
            "card_id": int(item["id"]),
            "effective_cost": float(item["cost"]),
            "form_code": 0,
            "shape": [32, 18],
            "row_major": [list(map(bool, row)) for row in mask.rows],
        }
    native_towers = []
    layout = (
        (1, 0, "king", (9000, 3000), "ally_king"),
        (2, 0, "princess_left", (3500, 6500), "ally_left"),
        (3, 0, "princess_right", (14500, 6500), "ally_right"),
        (4, 1, "king", (9000, 29000), "enemy_king"),
        (5, 1, "princess_left", (3500, 25500), "enemy_left"),
        (6, 1, "princess_right", (14500, 25500), "enemy_right"),
    )
    for entity_id, owner, kind, position, key in layout:
        current, maximum, alive = _tower_pair(kind, float(record["towers"][key]))
        troop = None if kind == "king" else 159_000_000
        native_towers.append(
            contracts["TowerStateV1"](entity_id, owner, kind, position, current, maximum, troop, active=alive)
        )
    hand_ids = tuple(int(item["id"]) for item in record["hand"])
    cycle_ids = tuple(int(item) for item in record["cycle_ids"])
    phase = "overtime" if record["overtime"] else "regulation"
    return contracts["ObservationV1"](
        tier=contracts["ObservationTier"].FAIR,
        owner=0,
        tick=int(tick),
        episode_id=f"parity-{tick}",
        phase=phase,
        time=contracts["TimeStateV1"](
            elapsed_ms=int(round(float(record["elapsed_s"]) * 1000.0)),
            remaining_ms=int(round(float(record["time_left_s"]) * 1000.0)),
            elixir_multiplier=float(record["phase"]),
        ),
        players=(
            contracts["PlayerStateV1"](
                owner=0,
                elixir_exact=float(record["own_elixir"]),
                elixir_visible=float(record["own_elixir"]),
                hand=hand_ids,
                next_card=int(record["next"]["id"]),
                deck=tuple(int(item) for item in record["deck_ids"]),
                cycle=cycle_ids,
                private_state_visible=True,
                metadata={
                    "hand_slot_by_card": {str(card_id): slot for slot, card_id in enumerate(hand_ids)},
                    "hand_runtime_by_slot": {str(slot): {"form_code": 0} for slot in range(4)},
                },
            ),
            contracts["PlayerStateV1"](
                owner=1,
                revealed_cards=tuple(int(item["id"]) for item in record["revealed"]),
            ),
        ),
        towers=tuple(native_towers),
        action_mask=contracts["ActionMaskV1"](
            kinds={
                contracts["ActionKind"].WAIT.value: True,
                contracts["ActionKind"].PLAY_CARD.value: True,
            },
            hand_slots=tuple(hand_slots),
            placement_masks=placements,
            reasons={"effective_elixir": float(record["own_elixir"]), "reserved_elixir": 0.0},
        ),
    )


def _walk_diff(left, right) -> tuple[float, list[str]]:
    import torch

    notes: list[str] = []
    worst = 0.0

    def visit(prefix, lhs, rhs) -> None:
        nonlocal worst
        if torch.is_tensor(lhs) and torch.is_tensor(rhs):
            if tuple(lhs.shape) != tuple(rhs.shape):
                notes.append(f"{prefix} shape {tuple(lhs.shape)} vs {tuple(rhs.shape)}")
                worst = max(worst, 1.0)
                return
            if lhs.numel() == 0:
                return
            if lhs.dtype == torch.bool or not lhs.is_floating_point():
                mismatch = int((lhs.cpu() != rhs.cpu()).sum().item())
                if mismatch:
                    notes.append(f"{prefix} mismatch {mismatch}")
                    worst = max(worst, 1.0)
                return
            diff = float((lhs.detach().cpu().float() - rhs.detach().cpu().float()).abs().max().item())
            if diff > 0.0:
                notes.append(f"{prefix} {diff:.3g}")
                worst = max(worst, diff)
            return
        fields = getattr(lhs, "__dataclass_fields__", None)
        if fields:
            for name in fields:
                visit(f"{prefix}.{name}", getattr(lhs, name), getattr(rhs, name))

    visit("batch", left, right)
    return worst, notes


def _choice(model, batch):
    state = model.initial_state(1, device=batch.match_scalars.device)
    output = model.act(batch.to(batch.match_scalars.device) if False else batch, state, validate=False)
    gate = int(output.actions.gate[0].item())
    if gate != 1:
        return {"gate": 0, "card": 0, "slot": -1, "cell": -1}
    index = int(output.actions.candidate_index[0, 0].item())
    return {
        "gate": 1,
        "card": int(batch.candidates.effective_card_vocab_id[0, index].item()),
        "slot": int(batch.candidates.native_hand_slot[0, index].item()),
        "cell": int(output.actions.target_cell[0, 0].item()),
    }


def _factors(model, batch, shadow_type, elixir_fn):
    import torch

    state = model.initial_state(1, device=batch.match_scalars.device)
    context = model.forward(batch, state, validate=False)
    shadow = shadow_type(
        batch.candidates,
        model.config,
        elixir_multiplier=elixir_fn(batch.match_scalars),
        allowed_delay_bins=model._inference_delay_offset_mask,
    )
    legal = shadow.candidate_mask()
    gate_logits = model.gate_head(context.policy_context).float()
    gate_mask = torch.stack((torch.ones(1, dtype=torch.bool, device=gate_logits.device), legal.any(dim=-1)), dim=-1)
    gate = torch.softmax(gate_logits.masked_fill(~gate_mask, -1e9), dim=-1)[0]
    decoder = model._decoder_context(model.decoder_initial(context.policy_context), context.encoded)
    candidate_logits = model.candidate_logits(decoder, context.encoded.candidate_memory).float()
    candidate = torch.softmax(candidate_logits.masked_fill(~legal, -1e9), dim=-1)[0]
    scores: dict[tuple, float] = {(-1, -1): float(gate[0].item())}
    memory = context.encoded.candidate_memory
    spatial = context.encoded.spatial_memory
    for index in range(int(candidate.shape[0])):
        if not bool(legal[0, index].item()):
            continue
        chosen = torch.tensor([index], device=batch.match_scalars.device)
        selected = model._selected_candidate_memory(memory, chosen)
        logits, _keys = model._location_logits(decoder, selected, spatial)
        flat = logits.float().reshape(-1)
        placement = batch.candidates.placement[0, index].reshape(-1)
        cell = torch.softmax(flat.masked_fill(~placement, -1e9), dim=-1)
        weight = float(gate[1].item()) * float(candidate[index].item())
        top = torch.topk(cell, k=min(TOP_K, int(cell.shape[0])))
        for value, cell_index in zip(top.values.tolist(), top.indices.tolist()):
            scores[(index, int(cell_index))] = weight * float(value)
    return scores


def _kl(left: dict[tuple, float], right: dict[tuple, float]) -> float:
    import math

    keys = set(left) | set(right)
    ranked = sorted(keys, key=lambda key: max(left.get(key, 0.0), right.get(key, 0.0)), reverse=True)[:TOP_K]
    eps = 1e-12
    total_left = sum(left.get(key, 0.0) for key in ranked) + eps
    total_right = sum(right.get(key, 0.0) for key in ranked) + eps
    kl = 0.0
    for key in ranked:
        p = (left.get(key, 0.0) + eps) / total_left
        q = (right.get(key, 0.0) + eps) / total_right
        kl += p * math.log(p / q)
    return float(kl)


def collect_states(count: int, upstream: Upstream) -> list[dict]:
    loaded = _load_json_states(ROOT / "data" / "firstlight_tv")
    loaded.extend(_load_json_states(ROOT / "data" / "bc_dataset"))
    if len(loaded) >= count:
        return loaded[:count]
    generated = generate_states(upstream, count, seed=15535)
    _write_corpus(CORPUS, generated)
    return generated


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="比對 FirstLightAdapter 和上游 V4 觀測")
    parser.add_argument("--states", type=int, default=200)
    args = parser.parse_args()
    if args.states < 200:
        print("K 至少 200")
        return 2
    upstream = Upstream()
    payload = upstream.payload
    from cr_agent.policy.firstlight_v4.build import model_config_from_mapping

    config = model_config_from_mapping(dict((payload.get("contract") or {}).get("model_config") or {}))
    catalog = Catalog(
        {
            item["name"]: CardStats(item["name"], int(item["cost"]), item["kind"])
            for item in upstream.pool
        }
    )
    adapter = FirstLightAdapter(config, upstream.names, upstream.raw_ids, catalog)
    device = "cuda" if upstream.torch.cuda.is_available() else "cpu"
    vendored = load_firstlight_model(ROOT / "models" / "firstlight" / "everlight.pt", bundle=upstream.bundle, device=device)
    native_net = upstream.policy_type(
        upstream.cards,
        ability_catalog=upstream.abilities,
        entity_archetype_catalog=upstream.archetypes,
        effect_catalog=upstream.effects,
        mechanic_profile_catalog=upstream.mechanics,
        config=config,
    )
    native_net.load_state_dict(payload["model_state_dict"], strict=True)
    native_net.to(device).eval()
    vendored.eval()
    states = collect_states(args.states, upstream)
    print(f"狀態 {len(states)}  裝置 {device}  牌池 {len(upstream.pool)}")
    worst_diff = 0.0
    mask_bad = 0
    choice_bad = 0
    worst_kl = 0.0
    notes: list[str] = []
    for index, record in enumerate(states):
        adapter.reset()
        local, plan = adapter.encode(game_state(record))
        legal_tiles, _slot_legal = legal_mask_from_plan(plan)
        tensorizer = upstream.fresh_tensorizer(tuple(int(item) for item in record["deck_ids"]), config)
        tick = 2000 + index
        seen = observation(upstream, record, tick)
        tensorizer.start_episode(
            seen,
            initial_elixir={0: float(record["own_elixir"]), 1: float(record["enemy_high"])},
        )
        remote = tensorizer.tensorize(seen, validate=False)
        diff, detail = _walk_diff(local, remote)
        worst_diff = max(worst_diff, diff)
        lanes = tuple(record["lanes"])
        for slot, item in enumerate(record["hand"]):
            if not item["ready"]:
                continue
            expected = upstream.mask_rows(int(item["id"]), lanes)
            got = legal_tiles[slot]
            same = all(bool(got[y, x]) == bool(expected.rows[y][x]) for y in range(32) for x in range(18))
            if not same:
                mask_bad += 1
                if len(notes) < 8:
                    notes.append(f"state {index} slot {slot} {item['name']} mask")
        if diff > 0.0 and len(notes) < 12:
            notes.append(f"state {index} " + "; ".join(detail[:4]))
        if diff == 0.0:
            moved_local = local.to(device)
            moved_remote = remote.to(device)
            with upstream.torch.inference_mode():
                left_choice = _choice(vendored, moved_local)
                right_choice = _choice(native_net, moved_remote)
                if left_choice != right_choice:
                    choice_bad += 1
                    if len(notes) < 12:
                        notes.append(f"state {index} argmax {left_choice} vs {right_choice}")
                kl = _kl(
                    _factors(vendored, moved_local, VendoredShadow, vendored_elixir),
                    _factors(native_net, moved_remote, upstream.shadow_type, upstream.elixir_fn),
                )
            worst_kl = max(worst_kl, kl)
        if index % 25 == 0:
            print(f"  {index} diff {worst_diff:.3g} mask_bad {mask_bad} choice_bad {choice_bad} kl {worst_kl:.3g}", flush=True)
    passed = worst_diff == 0.0 and mask_bad == 0 and choice_bad == 0 and worst_kl <= KL_LIMIT
    report = {
        "states": len(states),
        "observation_max_abs_diff": worst_diff,
        "legal_tile_mask_mismatches": mask_bad,
        "argmax_mismatches": choice_bad,
        "topk_kl": worst_kl,
        "pass": passed,
        "notes": notes,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"觀測 max-abs-diff {worst_diff:.6g}  "
        f"mask 不一致 {mask_bad}  "
        f"argmax 不一致 {choice_bad}  "
        f"top-{TOP_K} KL {worst_kl:.6g}  "
        f"{'PASS' if passed else 'FAIL'}"
    )
    print(f"報表 {REPORT}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
