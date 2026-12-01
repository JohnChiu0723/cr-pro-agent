"""從對戰錄影反推出手，寫成行為克隆用的 npz。

第 T 幀手牌從就緒變成冷卻或被換掉，而且聖水剛好少了那張牌的費用時，
往後看 [T+0.8s, T+1.3s] 裡新出現的友軍（法術用特效中心）當成落點。
其餘幀記成 wait。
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
from cr_agent.policy.bc_policy import featurize
from cr_agent.state.schemas import ActionCommand, CardSlot, ElixirInterval, GameState, play_action, wait_action
from cr_agent.state.tables import resolve_card_name


WINDOW_LO = 0.8
WINDOW_HI = 1.3
SPAWN_TARGET = 1.0


def demo_state() -> GameState:
    hand = [CardSlot(i, None, 0, False) for i in range(4)]
    hand[0] = CardSlot(0, "hog_rider", 4, True)
    return GameState(
        elapsed_s=30,
        phase=1,
        own_elixir=6.0,
        hand=tuple(hand),
        opponent_elixir=ElixirInterval(4, 8, 0, 0),
        opponent_cycle=empty_cycle(),
    )


def sample_from_state(state: GameState, card_index: dict[str, int], label: dict) -> dict:
    return {"features": featurize(state, card_index), "label": label}


def append_jsonl(path: Path, sample: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(sample, ensure_ascii=False) + "\n")


def label_timeline(
    frames: list[dict],
    *,
    window_lo: float = WINDOW_LO,
    window_hi: float = WINDOW_HI,
) -> list[ActionCommand]:
    """每一幀一個動作。出手幀帶落點，其他是 wait。"""
    labels = [wait_action() for _ in frames]
    for index in range(1, len(frames)):
        previous = frames[index - 1]
        current = frames[index]
        moment = float(current["time_s"])
        for slot in range(4):
            if not _slot_spent(previous, current, slot):
                continue
            point = _ally_spawn(frames, index, moment, previous["names"][slot], window_lo, window_hi)
            if point is None:
                continue
            labels[index] = play_action(slot, point[0], point[1], reason="replay")
            break
    return labels


def _slot_spent(previous: dict, current: dict, slot: int) -> bool:
    was_ready = bool(previous["ready"][slot])
    now_ready = bool(current["ready"][slot])
    old_name = previous["names"][slot]
    new_name = current["names"][slot]
    cooled = was_ready and not now_ready
    replaced = bool(old_name) and old_name != new_name
    if not (cooled or replaced):
        return False
    cost = int(previous["costs"][slot] or 0)
    if cost <= 0:
        return False
    drop = float(previous["elixir"]) - float(current["elixir"])
    return (cost - 0.35) <= drop <= (cost + 0.35)


def _ally_spawn(frames, index: int, moment: float, card: str | None, window_lo: float, window_hi: float):
    baseline = frames[index].get("allies") or []
    target_time = moment + SPAWN_TARGET
    best = None
    best_gap = None
    resolved = resolve_card_name(card) if card else ""
    for later in frames[index:]:
        delta = float(later["time_s"]) - moment
        if delta < window_lo:
            continue
        if delta > window_hi:
            break
        newcomers = [unit for unit in later.get("allies") or [] if _is_new(unit, baseline)]
        if not newcomers:
            continue
        matched = [unit for unit in newcomers if resolve_card_name(unit.get("name") or "") == resolved]
        chosen = (matched or newcomers)[0]
        gap = abs(float(later["time_s"]) - target_time)
        if best is None or gap < best_gap:
            best = chosen
            best_gap = gap
    if best is None:
        return None
    return float(best["x"]), float(best["y"])


def _is_new(unit: dict, baseline: list[dict], radius: float = 1.2) -> bool:
    name = resolve_card_name(unit.get("name") or "")
    for old in baseline:
        if resolve_card_name(old.get("name") or "") != name:
            continue
        distance = ((float(old["x"]) - float(unit["x"])) ** 2 + (float(old["y"]) - float(unit["y"])) ** 2) ** 0.5
        if distance <= radius:
            return False
    return True


def snapshot_from_state(state: GameState, time_s: float) -> dict:
    allies = []
    for unit in state.units:
        if unit.side != "ally":
            continue
        allies.append(
            {
                "name": unit.name,
                "x": unit.x,
                "y": unit.y,
                "category": unit.category,
            }
        )
    return {
        "time_s": time_s,
        "ready": [slot.ready for slot in state.hand],
        "names": [slot.name for slot in state.hand],
        "costs": [slot.cost for slot in state.hand],
        "elixir": state.own_elixir,
        "allies": allies,
        "state": state,
    }


def write_shard(path: Path, frames: list[dict], commands: list[ActionCommand], card_index: dict[str, int]) -> None:
    import numpy as np

    samples = []
    for frame, command in zip(frames, commands):
        state = frame.get("state")
        if state is None:
            continue
        if command.kind == "wait":
            label = {"slot": 4, "x": 0.0, "y": 0.0, "drag": False}
        else:
            label = {
                "slot": int(command.card_slot),
                "x": float(command.target_x),
                "y": float(command.target_y),
                "drag": bool(command.is_drag),
            }
        samples.append(sample_from_state(state, card_index, label))
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.array([json.dumps(sample, ensure_ascii=False) for sample in samples])
    np.savez_compressed(path, samples=encoded)


def annotate_video(path: Path, output_dir: Path, *, allow_mock: bool) -> Path | None:
    import cv2

    from cr_agent.estimator.belief_engine import BeliefEngine
    from cr_agent.loop.engine import Engine
    from cr_agent.perception.capture import Frame, prepare_window_image
    from cr_agent.perception.detector import MockDetector, select_detector
    from cr_agent.perception.hud_reader import HudReader, TemplateCardClassifier
    from cr_agent.policy.base import WaitPolicy
    from cr_agent.state.tables import load_arena, load_catalog

    root = Path(__file__).resolve().parents[1]
    catalog = load_catalog(str(root / "configs" / "cards.yaml"))
    arena = load_arena(str(root / "configs" / "arena_calibration.yaml"))
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        print(f"打不開影片：{path}")
        return None
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    detector = MockDetector() if allow_mock else select_detector(calibration=arena)
    hud = HudReader(catalog, TemplateCardClassifier(root / "assets" / "cards"))
    engine = Engine(
        BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table()),
        WaitPolicy(),
        catalog,
        arena,
        detector=detector,
        hud=hud,
        execute=False,
    )
    frames: list[dict] = []
    index = 0
    while True:
        ok, bgr = video.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = prepare_window_image(rgb, arena.viewport_crop)
        frame = Frame(image, image.shape[1], image.shape[0], index / fps)
        result = engine.tick_frame(frame, index / fps)
        frames.append(snapshot_from_state(result.state, index / fps))
        index += 1
    video.release()
    if not frames:
        print(f"影片沒有幀：{path}")
        return None
    commands = label_timeline(frames)
    card_index = {name: i + 1 for i, name in enumerate(sorted(catalog.cards))}
    out = output_dir / f"{path.stem}.npz"
    write_shard(out, frames, commands, card_index)
    plays = sum(1 for command in commands if command.kind == "play")
    waits = sum(1 for command in commands if command.kind == "wait")
    weight = getattr(detector, "weights_path", "")
    via = f"，偵測 {Path(weight).name}" if weight else ""
    print(f"{path.name}：{len(frames)} 幀，play {plays}，wait {waits}{via} → {out}")
    return out


def annotate_directory(input_dir: Path, output_dir: Path, *, allow_mock: bool) -> int:
    videos = sorted(input_dir.glob("*.mp4"))
    if not videos:
        print(f"{input_dir} 裡沒有 mp4。把對戰錄影放進來後再跑一次。")
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in videos:
        if annotate_video(path, output_dir, allow_mock=allow_mock) is not None:
            written += 1
    print(f"寫了 {written} 個 npz 到 {output_dir}")
    return 0 if written else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="錄製狀態-動作樣本")
    parser.add_argument("--demo", action="store_true", help="寫一筆合成 jsonl，不開遊戲")
    parser.add_argument("--out", default="data/samples.jsonl")
    parser.add_argument("--input-dir", default="data/raw_replays")
    parser.add_argument("--output-dir", default="data/bc_dataset")
    parser.add_argument("--allow-mock-detector", action="store_true")
    args = parser.parse_args()
    if args.demo:
        sample = sample_from_state(
            demo_state(),
            {"hog_rider": 1},
            {"slot": 0, "x": 4.5, "y": 11.0, "drag": False},
        )
        out = Path(args.out)
        append_jsonl(out, sample)
        print(f"已寫入 {out}")
        return 0
    return annotate_directory(
        Path(args.input_dir),
        Path(args.output_dir),
        allow_mock=args.allow_mock_detector,
    )


if __name__ == "__main__":
    raise SystemExit(main())
