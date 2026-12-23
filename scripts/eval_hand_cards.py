"""用沒進訓練的實機手牌驗收手牌分類器，亮牌與灰牌分開算。

答案來自 assets/live_cards 的模板比對（分數 0.65 以上），只涵蓋那 8 張牌；
KataCR 的手牌截圖另外補 8 張，介面是舊版。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np

from cr_agent.perception.card_cnn import CardSlotCNNClassifier
from cr_agent.state.tables import load_arena

KATACR = ROOT / "data" / "katacr_raw" / "images" / "card_classification"
KATACR_NAMES = ("cannon", "fireball", "hog-rider", "ice-golem", "ice-spirit", "musketeer", "skeletons", "the-log")


def is_grey(crop) -> bool:
    # 底部的聖水滴在亮牌是洋紅，灰牌整張無彩度。
    return float(np.ptp(crop[8:-25].astype(np.int16), axis=2).mean()) < 9.0


def template_name(crop, templates) -> tuple[str | None, float]:
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (55, 59), interpolation=cv2.INTER_AREA)
    best = (None, -1.0)
    for name, template in templates.items():
        score = float(cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED).max())
        if score > best[1]:
            best = (name, score)
    return best


def live_samples(folders, rois, templates, stride: int):
    for folder in folders:
        for path in sorted((folder / "raw").glob("*.jpg"))[::stride]:
            bgr = cv2.imread(str(path))
            if bgr is None or bgr.shape[:2] != (1280, 720):
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for x1, y1, x2, y2 in rois:
                crop = rgb[y1:y2, x1:x2]
                name, score = template_name(crop, templates)
                if score >= 0.65:
                    yield name, ("gray" if is_grey(crop) else "color"), crop


def katacr_samples():
    for name in KATACR_NAMES:
        for path in sorted((KATACR / name).glob("*")):
            bgr = cv2.imread(str(path))
            if bgr is None:
                continue
            height, width = bgr.shape[:2]
            # 舊版截圖含卡框與下緣費用，裁到和手牌槽相同的範圍。
            crop = bgr[int(height * 0.12):int(height * 0.84), int(width * 0.06):int(width * 0.94)]
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            yield name.replace("-", "_"), "katacr_gray" if is_grey(crop) else "katacr_color", crop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", help="一或多個 card_cnn.pt；旁邊要有 card_cnn_meta.json")
    parser.add_argument("--matches", default="runs/live_verify/2026-12-2*_*")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    rois = [tuple(int(v) for v in roi) for roi in load_arena(str(ROOT / "configs/arena_calibration.yaml")).hand_rois]
    templates = {}
    for path in sorted((ROOT / "assets/live_cards").glob("*.png")):
        grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        templates[path.stem] = cv2.resize(grey, (55, 59), interpolation=cv2.INTER_AREA)[4:-12, 4:-4]
    samples = [*live_samples(sorted(ROOT.glob(args.matches)), rois, templates, args.stride), *katacr_samples()]
    report = {}
    for weights in map(Path, args.weights):
        reader = CardSlotCNNClassifier(weights, weights.with_name("card_cnn_meta.json"))
        right, total, wrong = Counter(), Counter(), defaultdict(Counter)
        for start in range(0, len(samples), 256):
            batch = samples[start:start + 256]
            for (truth, mode, _), guess in zip(batch, reader.identify_many([crop for *_, crop in batch])):
                total[mode] += 1
                right[mode] += guess == truth
                if guess != truth:
                    wrong[mode][f"{truth}→{guess}"] += 1
        report[str(weights)] = {
            mode: {"correct": right[mode], "total": total[mode], "accuracy": round(right[mode] / total[mode], 4),
                   "wrong": dict(wrong[mode].most_common(8))}
            for mode in sorted(total)
        }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
