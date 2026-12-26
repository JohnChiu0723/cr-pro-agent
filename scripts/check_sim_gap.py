"""比對實戰紀錄與 crforge 模擬：反應、下牌到看見、聖水、走速、偵測抖動與漏偵測。

    py -3.12 scripts/check_sim_gap.py --live runs/live_verify/2026-12-22_match* --out runs/verify/sim_gap.json

只讀 decision.jsonl，不碰 MuMu 也不用顯示卡。--skip-sim 只量實戰那一側。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

NEAR_X, NEAR_Y = 2.5, 3.0  # 新單位離落點多近才算是剛下的那張
MAX_WAIT_S = 4.0
MAX_GAP_S = 0.5
FULL = 9.5
MIN_WALKS = 8


def read_match(folder: Path) -> list[dict]:
    rows = []
    with (folder / "decision.jsonl").open(encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # 中斷時最後一行可能不完整
            if row.get("screen") == "battle" and "elapsed_s_exact" in row:
                rows.append(row)
    return rows


def spread(values) -> dict | None:
    if not len(values):
        return None
    p10, p50, p90 = np.percentile(values, (10, 50, 90))
    return {"n": len(values), "p10": float(p10), "p50": float(p50), "p90": float(p90), "mean": float(np.mean(values))}


def _played(row) -> bool:
    return row["engine"]["action"] == "play" and bool(row["driver_called"])


def _near(row, name, target, skip=frozenset()):
    return any(u["side"] == "ally" and u["name"] == name and u["track_id"] not in skip
               and abs(u["x"] - target[0]) < NEAR_X and abs(u["y"] - target[1]) < NEAR_Y for u in row["units"])


def play_times(rows, out) -> None:
    for i, row in enumerate(rows[:-1]):
        now = row["elapsed_s_exact"]
        if not _played(row):
            out["frame"].append(rows[i + 1]["elapsed_s_exact"] - now)
            continue
        slot, target = row["engine"]["slot"], row["engine"]["target"]
        name = row["hand"][slot]["name"]
        later = [r for r in rows[i + 1:i + 200] if r["elapsed_s_exact"] - now <= MAX_WAIT_S]
        left = next((r for r in later if r["hand"][slot]["name"] != name), None)
        if left is not None:
            out["reaction"].append(left["elapsed_s_exact"] - now)
        # 落點附近原本就有同名單位時，分不出哪個是新的
        if name is None or _near(row, name, target):
            continue
        old = {u["track_id"] for u in row["units"]}
        seen = next((r for r in later if _near(r, name, target, old)), None)
        if seen is not None:
            out["deploy"].append(seen["elapsed_s_exact"] - now)


def elixir_steps(rows, out, sizes) -> None:
    """實戰只讀得到整格，所以量相鄰兩格隔多久；格距另外記，刻度沒對準時不會是 1。"""
    before, since = None, None
    for row in rows:
        value = row["own_elixir"]
        if value is None:
            continue
        step = 0. if before is None else value - before
        if abs(step) > .4:
            now, up = row["elapsed_s_exact"], .7 < step < 1.3
            if up:
                sizes.append(step)
                if since is not None:
                    out[row["phase"]].append(1 / (now - since))
            since = now if up else None
        before = value


def track_motion(rows, out) -> None:
    tracks, times = defaultdict(list), [r["elapsed_s_exact"] for r in rows]
    for frame, row in enumerate(rows):
        for u in row["units"]:
            if u["track_id"] is not None and u["side"] in ("ally", "enemy"):
                tracks[u["track_id"], u["side"], u["name"]].append((frame, times[frame], u["x"], u["y"]))
    for (_, side, name), points in tracks.items():
        frames = np.array([p[0] for p in points])
        t, x, y = np.array([p[1:] for p in points]).T
        gaps, waits = np.diff(frames), np.diff(t)
        short = waits <= MAX_GAP_S
        out["missing"] += int((gaps[short] - 1).sum())
        out["present"] += int(short.sum())
        for start in np.arange(t[0], t[-1] - .6, .6):
            part = (t >= start) & (t < start + .6)
            if part.sum() >= 6:
                for axis in (x, y):
                    fit = np.polyval(np.polyfit(t[part] - start, axis[part], 1), t[part] - start)
                    out["jitter"].append(float(np.std(axis[part] - fit, ddof=2)))
        forward = y if side == "ally" else -y
        for start in np.arange(t[0], t[-1] - 1.5, .75):
            part = (t >= start) & (t <= start + 2.25)
            if part.sum() < 8 or t[part][-1] - t[part][0] < 1.5:
                continue
            slope, base = np.polyfit(t[part] - start, forward[part], 1)
            moved = slope * (t[part][-1] - t[part][0])
            if moved >= 1.0 and np.std(forward[part] - slope * (t[part] - start) - base) < .3:
                out["walk"][name].append(float(slope))


def measure_live(folders) -> dict:
    plays, regen, sizes = defaultdict(list), defaultdict(list), []
    motion = {"missing": 0, "present": 0, "jitter": [], "walk": defaultdict(list)}
    decks, used = set(), []
    for folder in folders:
        if not (folder / "decision.jsonl").is_file():
            print(f"略過 {folder.name}：沒有 decision.jsonl")
            continue
        rows = read_match(folder)
        if len(rows) < 2:
            print(f"略過 {folder.name}：沒有戰鬥畫面")
            continue
        used.append(folder.name)
        play_times(rows, plays)
        elixir_steps(rows, regen, sizes)
        track_motion(rows, motion)
        decks.update(tuple(r["own_deck"]) for r in rows[-1:] if len(r.get("own_deck") or ()) == 8)
    total = motion["missing"] + motion["present"]
    return {
        "matches": used, "decks": sorted(decks),
        "frame_interval_s": spread(plays["frame"]), "reaction_s": spread(plays["reaction"]),
        "deploy_s": spread(plays["deploy"]),
        "elixir_per_s": {str(k): spread(v) for k, v in sorted(regen.items(), key=str)},
        "elixir_reading_step": spread(sizes),
        # 走路途中會被擋或停下打人，取第 75 百分位接近沒受阻的速度
        "walk_tiles_per_s": {name: {"n": len(v), "p75": float(np.percentile(v, 75))}
                             for name, v in sorted(motion["walk"].items()) if len(v) >= MIN_WALKS},
        "position_jitter_tiles": spread(motion["jitter"]),
        "unit_dropout": {"n": total, "share": motion["missing"] / total} if total else None,
    }


def measure_sim(decks) -> dict:
    from training.crforge_rl import duel
    from training.crforge_rl.live_conditions import DELAYS
    from training.crforge_rl.sim_policy import encode_play
    from training.crforge_rl.sim_state import NameMap, SeatState, convert_observation
    from training.crforge_rl.vision_noise import NoiseConfig

    step_s = duel.DECISION_TICKS / 20
    deploy, walk, slopes = {}, {}, defaultdict(list)
    with duel.open_engine(1) as vector:
        names, cache = NameMap(vector.metadata), duel.DeckRowCache(vector)
        wait = vector.schema.wait

        def look(memory):
            return convert_observation(vector.observations[0, 0], vector.schema, names, memory)

        def advance(action=wait, other=wait):
            vector.actions[0] = action, other
            vector.step()

        for deck in decks:
            rows = cache(deck)
            for card in deck:
                if card in deploy or names.cards[card]["kind"] != "troop":
                    continue
                # 換種子直到起手就有這張
                for seed in range(60):
                    vector.reset([seed], rows, rows)
                    memory = SeatState()
                    slot = next((s.index for s in look(memory).hand if s.name == card), None)
                    if slot is not None:
                        break
                else:
                    continue
                action = encode_play(slot, 3, 10)
                while not vector.masks[0, 0, action]:
                    advance()
                advance(action)
                track = []
                for tick in range(1, 60):
                    units = [u for u in look(memory).units if u.side == "ally" and u.name == card]
                    if units:
                        deploy.setdefault(card, tick * step_s)
                        track.append((tick * step_s, max(u.y for u in units)))
                    advance()
                moving = [(t, y) for t, y in track if 11 <= y <= 17]  # 再往前，遠程單位會停下打塔
                if len(moving) >= 4:
                    t, y = np.array(moving).T
                    walk[card] = float(np.polyfit(t, y, 1)[0])
        if decks:
            rows, last = cache(decks[0]), None
            vector.reset([0], rows, rows)
            memory = SeatState()
            # 開頭量 1 倍，然後都不出牌，免得比賽在 2 倍開始前就分出勝負
            while not vector.dones[0]:
                state = look(memory)
                if last is not None and last[0] == state.phase and last[1] < state.own_elixir < FULL:
                    slopes[str(state.phase)].append((state.own_elixir - last[1]) / step_s)
                last = state.phase, state.own_elixir
                plays = [wait, wait]
                if state.own_elixir >= 8 and (state.elapsed_s < 20 or state.phase > 1):
                    for side in range(2):
                        legal = np.flatnonzero(vector.masks[0, side, 1:vector.schema.first_ability]) + 1
                        plays[side] = int(legal[0]) if len(legal) else wait
                advance(*plays)
    noise = NoiseConfig()
    return {
        "reaction_s": sum(n * p for n, p in DELAYS) * step_s, "deploy_s": deploy, "walk_tiles_per_s": walk,
        "elixir_per_s": {phase: float(np.median(v)) for phase, v in sorted(slopes.items())},
        "position_jitter_tiles": noise.position_std_tiles, "unit_dropout": noise.unit_miss_prob,
    }


def table(live, sim) -> list[tuple]:
    """(項目, 實戰, 模擬, 樣本數)；沒有的值是 None。"""
    def row(label, cell, key, other):
        return label, cell and cell[key], other, cell["n"] if cell else 0

    sim = sim or {}
    deploys = list((sim.get("deploy_s") or {}).values())
    # 實戰的「決定到看見」含手的延遲，模擬那邊要加上同樣的延遲才能比
    seen = float(np.median(deploys)) + sim["reaction_s"] if deploys else None
    lines = [row("反應延遲（秒，中位）", live["reaction_s"], "p50", None),
             row("反應延遲（秒，平均）", live["reaction_s"], "mean", sim.get("reaction_s")),
             row("決定到看見單位（秒）", live["deploy_s"], "p50", seen)]
    lines += [row(f"聖水回復 {phase} 倍（每秒）", cell, "p50", (sim.get("elixir_per_s") or {}).get(phase))
              for phase, cell in live["elixir_per_s"].items()]
    lines.append(row("聖水多 1 點時讀數增加", live["elixir_reading_step"], "p50", 1.))
    lines += [row(f"走速 {name}（格／秒）", cell, "p75", (sim.get("walk_tiles_per_s") or {}).get(name))
              for name, cell in live["walk_tiles_per_s"].items()]
    lines += [row("位置抖動（格）", live["position_jitter_tiles"], "p50", sim.get("position_jitter_tiles")),
              row("單位漏偵測比例", live["unit_dropout"], "share", sim.get("unit_dropout"))]
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", nargs="+", required=True, help="有 decision.jsonl 的對局資料夾，可用萬用字元")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args(argv)
    folders = sorted({Path(match) for pattern in args.live for match in glob.glob(pattern)})
    live = measure_live(folders)
    if not live["matches"]:
        parser.error("沒有可用的實戰紀錄")
    sim = None if args.skip_sim else measure_sim(live["decks"])
    print(f"實戰 {len(live['matches'])} 場")
    print("項目\t實戰\t模擬\t差距\t樣本")
    for label, ours, theirs, count in table(live, sim):
        text = lambda v: "-" if v is None else f"{v:.3f}"
        gap = None if ours is None or theirs is None else theirs - ours
        print(f"{label}\t{text(ours)}\t{text(theirs)}\t{text(gap)}\t{count}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"live": live, "sim": sim}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
