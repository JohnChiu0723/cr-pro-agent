"""整理實機戰績與輸的原因。

讀 runs/autoplay 底下每一場的 metrics.jsonl 和 decision.jsonl，寫出 report.json。
原因是依紀錄推估的線索，不是證明；看不到的敵人只能從塔掉血時附近沒有敵人反推。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .analyze_live_match import _rows
else:
    from analyze_live_match import _rows

ROOT = Path(__file__).resolve().parents[1]
TOWER_XY = {"ally_left": (3.5, 6.5), "ally_right": (14.5, 6.5), "ally_king": (9.0, 3.0)}
RIVER_Y = 16.0
NEAR_TILES = 7.0   # 多數遠程單位打得到塔的距離，再留一點誤差
MIN_DROP = 0.03    # 比這小的變動當成讀數誤差
LOOKBACK_S = 2.0   # 打塔的單位可能剛死，往回看兩秒
CALM_S = 3.0


def tower_damage(frames: list[dict]) -> list[dict]:
    """我方塔每次掉血，以及當時附近看得到的敵人。"""
    events, last, recent = [], {}, []
    for frame in frames:
        t = frame["elapsed_s"]
        enemies = [u for u in frame["units"] if u.get("side") == "enemy"]
        recent = [(when, units) for when, units in recent if t - when <= LOOKBACK_S] + [(t, enemies)]
        for name, (x, y) in TOWER_XY.items():
            ratio = (frame["towers"].get(name) or {}).get("hp_ratio")
            if ratio is None:
                continue
            before = last.get(name)
            if before is not None and ratio > before:
                last[name] = ratio
            elif before is None or before - ratio >= MIN_DROP or ratio == 0 < before:
                last[name] = ratio
                if before is not None:
                    near = {u["name"] for _, units in recent for u in units
                            if (u["x"] - x) ** 2 + (u["y"] - y) ** 2 <= NEAR_TILES ** 2}
                    events.append({"t": round(t, 1), "tower": name, "drop": round(before - ratio, 3),
                                   "left": ratio, "near": sorted(near)})
    return events


def response_times(frames: list[dict], play_times: list[float]) -> list[float]:
    """敵人過河後，隔多久才出下一張牌。"""
    waits, last_seen, plays = [], None, sorted(play_times)
    for frame in frames:
        t = frame["elapsed_s"]
        if any(u.get("side") == "enemy" and u["y"] < RIVER_Y for u in frame["units"]):
            if last_seen is None or t - last_seen > CALM_S:
                reply = next((p for p in plays if p >= t), None)
                if reply is not None:
                    waits.append(reply - t)
            last_seen = t
    return waits


def report_match(folder: Path) -> dict | None:
    metrics, decisions = folder / "metrics.jsonl", folder / "decision.jsonl"
    if not metrics.is_file() or not decisions.is_file():
        return None
    outcome, finished, plays = None, False, []
    for row in _rows(metrics):
        if row.get("kind") == "play":
            plays.append(row)
        elif row.get("kind") == "match":
            outcome, finished = row.get("outcome"), True
    frames = [r for r in _rows(decisions) if r.get("screen") == "battle"]
    if not finished or not frames:
        return None

    deck = set(frames[-1].get("own_deck") or ())
    full = seconds = 0.0
    allies = strangers = 0
    for before, after in zip(frames, frames[1:]):
        gap = after["elapsed_s"] - before["elapsed_s"]
        if 0 < gap <= 1:
            seconds += gap
            full += gap if (before.get("own_elixir") or 0) >= 9.5 else 0
    for frame in frames:
        for unit in frame["units"]:
            if unit.get("side") == "ally":
                allies += 1
                strangers += bool(deck) and unit["name"] not in deck
    damage = tower_damage(frames)
    lost = sum(e["drop"] for e in damage)
    unseen = sum(e["drop"] for e in damage if not e["near"])
    by_card = Counter()
    for event in damage:
        for name in event["near"]:
            by_card[name] += event["drop"] / len(event["near"])
    waits = response_times(frames, [p["t"] for p in plays])
    falls = [e["t"] for e in damage if e["left"] == 0]
    return {
        "folder": str(folder), "outcome": outcome,
        "duration_s": round(frames[-1]["elapsed_s"] - frames[0]["elapsed_s"], 1),
        "plays": len(plays),
        "full_elixir_share": round(full / seconds, 3) if seconds else None,
        "median_response_s": round(statistics.median(waits), 1) if waits else None,
        "tower_damage": round(lost, 2),
        "unseen_damage_share": round(unseen / lost, 3) if lost else None,
        "damage_by_enemy": {k: round(v, 2) for k, v in by_card.most_common(5)},
        "first_tower_lost_s": falls[0] if falls else None,
        "wrong_ally_share": round(strangers / allies, 3) if deck and allies else None,
    }


def clues(match: dict) -> list[str]:
    """輸的那一場，哪些數字明顯不對。"""
    found = []
    if (match["unseen_damage_share"] or 0) >= 0.3:
        found.append(f"塔掉的血有 {match['unseen_damage_share']:.0%} 看不到是誰打的，可能漏認敵人")
    if (match["wrong_ally_share"] or 0) >= 0.2:
        found.append(f"認成我方的單位有 {match['wrong_ally_share']:.0%} 不在牌組裡，可能認錯敵我或卡名")
    if (match["full_elixir_share"] or 0) >= 0.15:
        found.append(f"有 {match['full_elixir_share']:.0%} 的時間聖水是滿的")
    if (match["median_response_s"] or 0) >= 4:
        found.append(f"敵人過河後，通常 {match['median_response_s']:.1f} 秒才出牌")
    if not found and match["damage_by_enemy"]:
        name = next(iter(match["damage_by_enemy"]))
        found.append(f"沒有明顯失誤，塔血主要是在 {name} 靠近時掉的")
    return found


def build_report(folders: list[Path]) -> dict:
    matches = [m for m in map(report_match, folders) if m]
    outcomes = Counter(m["outcome"] for m in matches)
    known = outcomes["victory"] + outcomes["defeat"]
    for match in matches:
        match["clues"] = clues(match) if match["outcome"] == "defeat" else []
    enemies = Counter()
    for match in matches:
        enemies.update(match["damage_by_enemy"])
    return {
        "matches": len(matches), "wins": outcomes["victory"], "losses": outcomes["defeat"],
        "unknown": len(matches) - known,
        "win_rate": round(outcomes["victory"] / known, 3) if known else None,
        "damage_by_enemy": {k: round(v, 2) for k, v in enemies.most_common(10)},
        "per_match": matches,
    }


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path, default=[ROOT / "runs" / "autoplay"])
    parser.add_argument("--out", type=Path, default=None, help="預設寫到第一個資料夾的 report.json。")
    args = parser.parse_args(argv)
    folders = sorted({p.parent for root in args.roots for p in root.rglob("metrics.jsonl")})
    report = build_report(folders)
    if not report["matches"]:
        print("沒有打完的場次。")
        return 1
    out = args.out or args.roots[0] / "report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rate = "" if report["win_rate"] is None else f"，勝率 {report['win_rate']:.0%}"
    print(f"{report['matches']} 場：{report['wins']} 勝 {report['losses']} 敗，"
          f"{report['unknown']} 場未讀到{rate}")
    for match in report["per_match"]:
        if match["clues"]:
            print(f"{Path(match['folder']).name}：" + "；".join(match["clues"]))
    print(f"完整報告：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
