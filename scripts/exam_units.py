"""固定考題：辨識模型沒練過的真實畫面，逐張卡算認對幾成。換權重或改辨識程式前後各跑一次。

畫面是 KataCR 人工標註的對戰影片，整段影片沒有進訓練（scripts/build_real_yolo.py 的 real_val）。
沒有出現在考題裡的卡會另外列出來，那些卡的好壞不知道，不能當成會。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MIN_SEEN = 10


def split_name(raw: str) -> tuple[str, str]:
    """類別名稱拆成（敵我, 卡名）；覺醒的算同一張卡。"""
    side, _, name = raw.partition("_")
    return side, name.removeprefix("evo_")


def overlap(a, b) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def grade(truth, found, least: float = 0.4) -> list[tuple[str, str | None]]:
    """每個標註配一個重疊最多的框，回傳（正確類別, 認成的類別或 None）。"""
    pairs = sorted(
        ((overlap(box, other), i, j) for i, (_n, box) in enumerate(truth) for j, (_m, other) in enumerate(found)),
        reverse=True,
    )
    match: dict[int, int] = {}
    for share, i, j in pairs:
        if share >= least and i not in match and j not in match.values():
            match[i] = j
    return [(name, found[match[i]][0] if i in match else None) for i, (name, _box) in enumerate(truth)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", help="第二個權重只用來認第一個沒學過的卡，和實戰相同。")
    parser.add_argument("--data", type=Path, required=True, help="有 data.yaml 的資料夾，考 images/real_val。")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--every", type=int, default=1, help="每幾張考一張。")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import cv2
    import yaml
    from ultralytics import YOLO

    names = yaml.safe_load((args.data / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else names
    models = [YOLO(path) for path in args.weights]
    known = {split_name(name)[1] for name in models[0].names.values()}
    seen, side_name, name_only, missed = Counter(), Counter(), Counter(), Counter()
    confused: dict[str, Counter] = defaultdict(Counter)
    for path in sorted((args.data / "images" / "real_val").iterdir())[:: args.every]:
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        truth = []
        for line in (args.data / "labels" / "real_val" / f"{path.stem}.txt").read_text().splitlines():
            kind, x, y, w, h = map(float, line.split()[:5])
            truth.append((names[int(kind)], ((x - w / 2) * width, (y - h / 2) * height,
                                             (x + w / 2) * width, (y + h / 2) * height)))
        found = []
        for index, model in enumerate(models):
            result = model.predict(image, conf=args.conf if index == 0 else 0.5, imgsz=896, device=args.device,
                                   verbose=False)[0].boxes
            for kind, box in zip(result.cls.tolist(), result.xyxy.tolist()):
                raw = model.names[int(kind)]
                if index == 0 or split_name(raw)[1] not in known:
                    found.append((raw, tuple(box)))
        for right, read in grade(truth, found):
            side, card = split_name(right)
            seen[card] += 1
            if read is None:
                missed[card] += 1
                continue
            name_only[card] += split_name(read)[1] == card
            side_name[card] += split_name(read) == (side, card)
            if split_name(read) != (side, card):
                confused[card][read] += 1
    rows = [{"card": card, "seen": n, "right": side_name[card] / n, "name_right": name_only[card] / n,
             "missed": missed[card] / n, "read_as": confused[card].most_common(3)} for card, n in seen.items()]
    rows.sort(key=lambda row: row["right"])
    total = sum(seen.values())
    print(f"{total} 個單位，敵我和卡名都對 {sum(side_name.values()) / total:.1%}，沒看到 {sum(missed.values()) / total:.1%}")
    for row in rows:
        if row["seen"] >= MIN_SEEN:
            print(f"{row['card']:<20} {row['seen']:>5}  對 {row['right']:.0%}  沒看到 {row['missed']:.0%}  {row['read_as']}")
    every = {split_name(name)[1] for model in models for name in model.names.values()}
    print("考題不足（少於 10 個），不知道會不會：", " ".join(sorted(c for c in every if seen[c] < MIN_SEEN)))
    if args.out:
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
