"""用人工標註的留出實戰畫面比較偵測權重。每個標註點最多配一個偵測框。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from cr_agent.perception.detector import YOLODetector

LABELS = ROOT / "data" / "perception_labels" / "live_holdout_1222" / "points.json"
MATCH_PX = 42.0


def greedy_pairs(cost) -> list[tuple[int, int]]:
    order = sorted((value, i, j) for i, row in enumerate(cost) for j, value in enumerate(row) if value < 1000.0)
    rows, cols, pairs = set(), set(), []
    for _value, i, j in order:
        if i not in rows and j not in cols:
            rows.add(i)
            cols.add(j)
            pairs.append((i, j))
    return pairs


def evaluate(weights: str, threshold: float, imgsz: int | None, verbose: bool) -> dict:
    detector = YOLODetector(weights, threshold=threshold, imgsz=imgsz)
    total: Counter = Counter()
    missed: Counter = Counter()
    for match, number, column, points in json.loads(LABELS.read_text(encoding="utf-8"))["frames"]:
        path = ROOT / f"runs/live_verify/2026-12-22_match{match}/raw/f{number:06d}.jpg"
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        found = [d for d in detector.detect(rgb) if d.category != "spell_projectile"]
        truth = [("ally" if s == "a" else "enemy", n, (x - 666.667 * column) * 1.08, y * 1.08 + 60) for s, n, x, y in points]
        total["truth"] += len(truth)
        total["found"] += len(found)
        if verbose:
            print(match, number, [(d.side, d.name, round(d.confidence, 2)) for d in found])
        if not truth or not found:
            missed.update(t[1] for t in truth)
            continue
        cost = []
        for side, name, x, y in truth:
            row = []
            for det in found:
                left, top, w, h = det.bbox
                gap = (((left + w / 2) * 720 - x) ** 2 + ((top + h / 2) * 1280 - y) ** 2) ** 0.5
                row.append(1000.0 if gap > MATCH_PX else gap - 60.0 * (det.name == name) - 20.0 * (det.side == side))
            cost.append(row)
        paired = set()
        for i, j in greedy_pairs(cost):
            paired.add(i)
            total["seen"] += 1
            total["side_ok"] += found[j].side == truth[i][0]
            total["name_ok"] += found[j].name == truth[i][1]
            total["both_ok"] += found[j].side == truth[i][0] and found[j].name == truth[i][1]
        missed.update(t[1] for i, t in enumerate(truth) if i not in paired)
    print(f"{weights} conf={threshold} imgsz={detector.imgsz} {dict(total)}")
    print(f"  看到 {total['seen'] / total['truth']:.0%}　敵我與卡名都對 {total['both_ok'] / total['truth']:.0%}　"
          f"多餘的框 {total['found'] - total['seen']}　漏掉 {missed.most_common(8)}")
    return dict(total)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+")
    parser.add_argument("--conf", type=float, nargs="+", default=[0.5])
    parser.add_argument("--imgsz", type=int, default=None, help="不給就用權重訓練時的尺寸")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    for weights in args.weights:
        for conf in args.conf:
            evaluate(weights, conf, args.imgsz, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
