"""把 FirstLight / IL_Replay 的 Parquet 重播轉成 train_bc.py 能讀的 npz。

每場寫一個 fl_*.npz，和 TV Royale 的 tv_*.npz 放在同一個 data/bc_dataset 裡一起訓練。
特徵鍵與 label 的正規化跟 scripts/train_bc.py、scripts/record_dataset.py 相同。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.estimator.clock import multiplier
from cr_agent.policy.bc_policy import featurize
from cr_agent.policy.firstlight_adapter import firstlight_to_cr_tile
from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState
from cr_agent.state.tables import load_catalog, resolve_card_name


ROOT = Path(__file__).resolve().parents[1]
STEP_S = 0.25


def card_index_from_catalog(path: Path) -> dict[str, int]:
    catalog = load_catalog(str(path))
    return {name: index + 1 for index, name in enumerate(sorted(catalog.cards))}, catalog


def _snake(value: str) -> str:
    return resolve_card_name(str(value).strip().lower().replace("-", "_").replace(" ", "_"))


def _deck_names(payload: dict) -> list[str]:
    battle = payload.get("battle") or {}
    team = battle.get("team") or {}
    players = team.get("players") or []
    if not players:
        return []
    names = []
    for card in players[0].get("deck") or []:
        if isinstance(card, dict) and card.get("card_key"):
            names.append(_snake(card["card_key"]))
    return names


def _duration(payload: dict, events: list) -> float:
    replay = payload.get("replay") or {}
    duration = replay.get("duration") or {}
    seconds = duration.get("timeline_seconds")
    if isinstance(seconds, (int, float)) and seconds > 0:
        return float(seconds)
    ticks = [int(event.get("replay_tick_20hz") or 0) for event in events if isinstance(event, dict)]
    return (max(ticks) if ticks else 20) / 20.0 + 1.0


def _plays(events: list) -> list[dict]:
    plays = []
    for event in events:
        if not isinstance(event, dict) or event.get("kind") != "play_card":
            continue
        tick = event.get("replay_tick_20hz")
        if not isinstance(tick, int):
            continue
        coordinates = event.get("coordinates") or {}
        cell = coordinates.get("grid_cell_floor") or {}
        plays.append(
            {
                "time": tick / 20.0,
                "side": str(event.get("side") or ""),
                "card": _snake(str(event.get("card_key") or "")),
                "x": float(cell.get("x") or 0.0),
                "y": float(cell.get("y") or 0.0),
            }
        )
    plays.sort(key=lambda item: (item["time"], item["side"]))
    return plays


def _cost(catalog, name: str) -> int:
    if catalog is None:
        return 1
    cost = catalog.cost(name)
    return 1 if cost is None else int(cost)


def _cycle_hand(deck: list[str], played: list[str]) -> list[str]:
    hand = list(deck[:4])
    queue = list(deck[4:8])
    while len(hand) < 4:
        hand.append(hand[-1] if hand else "knight")
    for card in played:
        if card in hand:
            slot = hand.index(card)
        else:
            slot = 0
        if not queue:
            hand[slot] = card
            continue
        hand[slot] = queue.pop(0)
        queue.append(card)
    return hand


def _state(catalog, card_index, deck, hand, elixir, elapsed, opponent_log) -> GameState:
    del card_index
    slots = []
    for index, name in enumerate(hand[:4]):
        cost = _cost(catalog, name)
        slots.append(CardSlot(index, name, cost, cost <= elixir + 1e-6))
    cycle = empty_cycle()
    opponent = CycleState(
        known_cards=tuple(dict.fromkeys(opponent_log)),
        play_log=tuple(opponent_log),
        hand=None,
        hand_excluded=cycle.hand_excluded,
        unseen_count=max(0, 8 - len(set(opponent_log))),
        evolution_charges={},
        evolution_ready=(),
        ready_in_hand=(),
    )
    return GameState(
        elapsed_s=elapsed,
        phase=multiplier(elapsed),
        own_elixir=elixir,
        hand=tuple(slots),
        opponent_elixir=ElixirInterval(0.0, 10.0),
        opponent_cycle=opponent,
        screen="battle",
    )


def match_samples(payload: dict, catalog, card_index: dict[str, int], *, stride: int) -> list[dict]:
    deck = _deck_names(payload)
    if len(deck) < 4:
        return []
    events = payload.get("events") or []
    if not isinstance(events, list):
        events = []
    plays = _plays(events)
    duration = _duration(payload, events)
    team_plays = [play for play in plays if play["side"] == "team"]
    opponent_plays = [play for play in plays if play["side"] == "opponent"]
    samples = []
    wait_seen = 0
    elixir = 5.0
    own_played: list[str] = []
    opponent_log: list[str] = []
    team_index = 0
    opponent_index = 0
    steps = max(1, int(duration / STEP_S) + 1)
    for step in range(steps):
        moment = step * STEP_S
        if step:
            elixir = min(10.0, elixir + STEP_S / 2.8)
        while opponent_index < len(opponent_plays) and opponent_plays[opponent_index]["time"] <= moment + 1e-6:
            card = opponent_plays[opponent_index]["card"]
            if card:
                opponent_log.append(card)
            opponent_index += 1
        chosen = None
        if team_index < len(team_plays) and team_plays[team_index]["time"] <= moment + STEP_S * 0.5:
            chosen = team_plays[team_index]
            team_index += 1
        hand_before = _cycle_hand(deck, own_played)
        label = {"slot": 4, "x": 0.0, "y": 0.0, "drag": False}
        keep = True
        if chosen is None:
            wait_seen += 1
            keep = stride <= 1 or (wait_seen - 1) % stride == 0
        else:
            card = chosen["card"] or hand_before[0]
            slot = hand_before.index(card) if card in hand_before else 0
            x, y = firstlight_to_cr_tile(float(chosen["x"]) + 0.5, float(chosen["y"]) + 0.5)
            label = {"slot": slot, "x": x, "y": y, "drag": False}
        if keep:
            state = _state(catalog, card_index, deck, hand_before, elixir, moment, opponent_log)
            if chosen is not None:
                slots = list(state.hand)
                played = slots[label["slot"]]
                slots[label["slot"]] = CardSlot(label["slot"], played.name, played.cost, True)
                state = GameState(
                    elapsed_s=state.elapsed_s,
                    phase=state.phase,
                    own_elixir=state.own_elixir,
                    hand=tuple(slots),
                    opponent_elixir=state.opponent_elixir,
                    opponent_cycle=state.opponent_cycle,
                    screen="battle",
                )
            samples.append({"features": featurize(state, card_index), "label": label})
        if chosen is not None:
            own_played.append(chosen["card"] or hand_before[0])
            elixir = max(0.0, elixir - _cost(catalog, own_played[-1]))
    return samples


def write_npz(path: Path, samples: list[dict]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.array([json.dumps(sample, ensure_ascii=False) for sample in samples])
    np.savez_compressed(path, samples=encoded)


def iter_payloads(folder: Path):
    import pyarrow.parquet as pq

    files = sorted(folder.rglob("*.parquet"))
    for path in files:
        table = pq.read_table(path)
        names = set(table.column_names)
        if "payload_json" not in names:
            continue
        tags = table.column("replay_tag").to_pylist() if "replay_tag" in names else [""] * table.num_rows
        payloads = table.column("payload_json").to_pylist()
        for tag, raw in zip(tags, payloads):
            if raw is None:
                continue
            payload = json.loads(raw)
            if isinstance(payload, dict):
                payload.setdefault("replay_tag", str(tag or ""))
                yield payload


def convert(
    input_dir: Path,
    output_dir: Path,
    *,
    cards: Path,
    require_card: list[str],
    max_matches: int | None,
    stride: int,
) -> int:
    card_index, catalog = card_index_from_catalog(cards)
    required = [_snake(name) for name in require_card if name]
    written = 0
    seen = 0
    for payload in iter_payloads(input_dir):
        deck = set(_deck_names(payload))
        if required and not set(required) <= deck:
            continue
        if max_matches is not None and seen >= max_matches:
            break
        seen += 1
        samples = match_samples(payload, catalog, card_index, stride=max(1, stride))
        if not samples:
            continue
        path = output_dir / f"fl_{written:04d}.npz"
        write_npz(path, samples)
        plays = sum(1 for sample in samples if int(sample["label"].get("slot", 4)) < 4)
        print(f"{path.name} 樣本 {len(samples)} play {plays}", flush=True)
        written += 1
    print(f"寫了 {written} 個 npz 到 {output_dir}", flush=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="FirstLight Parquet 重播轉成 BC npz")
    parser.add_argument("--input-dir", default="data/firstlight_parquet")
    parser.add_argument("--output-dir", default="data/bc_dataset")
    parser.add_argument("--cards", default="configs/cards.yaml")
    parser.add_argument("--require-card", action="append", default=[], help="只保留牌組含這張卡的對局，可重複")
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1, help="wait 幀每隔幾張留一張，play 幀全部保留")
    args = parser.parse_args()
    source = Path(args.input_dir)
    if not source.exists():
        print(f"找不到 {source}。下載方式見 data/firstlight_parquet/README.md")
        return 2
    written = convert(
        source,
        Path(args.output_dir),
        cards=Path(args.cards),
        require_card=list(args.require_card),
        max_matches=args.max_matches,
        stride=args.stride,
    )
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
