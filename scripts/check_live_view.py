"""模型在實戰看到的畫面有多準：只讀 decision.jsonl 與 metrics.jsonl，不開模型也不開模擬器。

    py -3.12 scripts/check_live_view.py <一場或一批的資料夾> [...] [--out report.json]

以自己出的牌當標準答案，所以不需要人工標記。沒有真的開打（沒有出牌）的場次會略過。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

SPELLS = {"spell_projectile"}
WATCH_S = 12.  # 出牌後看這麼久


def read_match(folder: Path) -> tuple[list[dict], list[dict]] | None:
    """回傳 (對戰幀, 出牌)，沒有真的開打就回 None。程式還在寫的最後一行可能不完整。"""
    def rows(name):
        for line in (folder / name).read_text(encoding="utf-8").splitlines():
            try:
                yield json.loads(line)
            except ValueError:
                continue

    if not (folder / "decision.jsonl").is_file() or not (folder / "metrics.jsonl").is_file():
        return None
    plays = [row for row in rows("metrics.jsonl") if row.get("kind") == "play"]
    frames = [row for row in rows("decision.jsonl")
              if row.get("screen") == "battle" and row.get("elapsed_s_exact", 0) > 0]
    return (frames, plays) if plays and frames else None


def ghosts(frames) -> Counter:
    """單位最後一次真的被看到之後，還留在模型輸入裡的份量。框和前一幀完全相同代表只是沿用。

    沒有 track_id 的是程式依剛出的牌先補上的單位，不是偵測到的，另外計數。
    """
    tracks, out = defaultdict(list), Counter()
    for index, frame in enumerate(frames):
        for unit in frame["units"]:
            if unit["category"] in SPELLS:
                continue
            if unit["track_id"] is None:
                out[unit["side"] + "_assumed"] += 1
            else:
                tracks[unit["track_id"]].append((index, unit["bbox"], unit["side"]))
    for seen in tracks.values():
        side = seen[0][2]
        out[side] += len(seen)
        if seen[-1][0] == len(frames) - 1:
            continue  # 結束時還在場上
        held = 0
        while held < len(seen) - 1 and seen[-1 - held][1] == seen[-2 - held][1]:
            held += 1
        out[side + "_ghost"] += held
        out["ended"] += 1
        out["held"] += held
    return out


def own_card(frames, plays, card):
    """每次出這張牌：(多久後首次看到或 None, 首次到最後一次之間的幀數, 其中沒看到的幀數)。"""
    times = [play["t"] for play in plays if play["card"] == card]
    for start, following in zip(times, times[1:] + [float("inf")]):
        before = [f for f in frames if start - 3 <= f["elapsed_s_exact"] <= start]
        if any(u["name"] == card and u["side"] == "ally" for f in before for u in f["units"]):
            continue  # 場上本來就有一隻，分不清
        window = [f for f in frames if start < f["elapsed_s_exact"] < min(start + WATCH_S, following)]
        shown = [any(u["name"] == card and u["side"] == "ally" for u in f["units"]) for f in window]
        if True not in shown:
            yield None, 0, 0
            continue
        first, last = shown.index(True), len(shown) - 1 - shown[::-1].index(True)
        yield window[first]["elapsed_s_exact"] - start, last - first + 1, shown[first:last + 1].count(False)


def measure(folders) -> dict:
    share, latency, interval, deck_at = Counter(), [], [], []
    cards = defaultdict(list)
    for folder in folders:
        match = read_match(Path(folder))
        if match is None:
            continue
        frames, plays = match
        share += ghosts(frames)
        latency += [(play["react_ms"] + play["touch_ms"]) / 1000 for play in plays]
        interval += [b["elapsed_s_exact"] - a["elapsed_s_exact"] for a, b in zip(frames, frames[1:])
                     if not a["driver_called"]]
        deck_at.append(next((f["elapsed_s_exact"] for f in frames if len(f["own_deck"]) == 8), None))
        for card in {play["card"] for play in plays if play["card_kind"] != "spell"}:
            cards[card] += own_card(frames, plays, card)
    if not deck_at:
        raise SystemExit("這些資料夾裡沒有打過的場次")
    steps = np.maximum(1, np.round(np.array(latency) / .25)).astype(int)
    return {
        "matches": len(deck_at),
        "ghost_share": {side: share[side + "_ghost"] / max(1, share[side]) for side in ("ally", "enemy")},
        "assumed_share": {side: share[side + "_assumed"] / max(1, share[side] + share[side + "_assumed"])
                          for side in ("ally", "enemy")},
        "ghost_frames": share["held"] / max(1, share["ended"]),
        "deck_known_at_s": deck_at,
        "play_latency_s": {"mean": float(np.mean(latency)), "median": float(np.median(latency)), "plays": len(latency)},
        "delay_mix": [float(np.mean(steps == step)) for step in range(1, steps.max() + 1)],
        "decision_interval_s": {"mean": float(np.mean(interval)),
                                "p10_p90": [float(x) for x in np.percentile(interval, (10, 90))]},
        "own_cards": {card: {
            "played": len(found),
            "never_seen": sum(first is None for first, _, _ in found),
            "first_seen_median_s": float(np.median([f for f, _, _ in found if f is not None] or [np.nan])),
            "missing_share": sum(gone for _, _, gone in found) / max(1, sum(total for _, total, _ in found)),
        } for card, found in sorted(cards.items()) if found},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    found = [match for folder in args.folders
             for match in (sorted(folder.glob("match*/")) if not (folder / "decision.jsonl").is_file() else [folder])]
    report = measure(found)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
