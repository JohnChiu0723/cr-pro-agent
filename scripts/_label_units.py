"""從空場差異裡收巨人身體和矛哥布林，畫出來給人對。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "runs" / "live_b" / "overlay"
OUT = ROOT / "runs" / "live_b" / "review" / "units"
LABELS = ROOT / "data" / "perception_labels" / "live_b.jsonl"


def components(mask: np.ndarray, *, min_area: int, max_area: int):
    count, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    found = []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < min_area or area > max_area:
            continue
        if w < 8 or h < 10:
            continue
        found.append((x, y, w, h, area))
    return found


def propose(image: np.ndarray, base: np.ndarray):
    diff = cv2.absdiff(image, base).max(axis=2) > 28
    field = np.zeros(diff.shape, dtype=bool)
    field[230:990, 50:670] = True
    diff &= field
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    skin = ((hue <= 20) | ((hue >= 8) & (hue <= 28))) & (sat > 70) & (val > 90)
    green = (hue >= 35) & (hue <= 85) & (sat > 80) & (val > 60)
    giant_mask = diff & skin
    # 身體塊。炸彈和等級牌是小塊，先拿大的。
    giants = [box for box in components(giant_mask, min_area=400, max_area=20000) if box[3] >= 36 and box[2] >= 28]
    giants.sort(key=lambda item: item[4], reverse=True)
    giant_boxes = giants[:1]
    covered = np.zeros(diff.shape, dtype=bool)
    for x, y, w, h, _area in giant_boxes:
        covered[max(0, y - 8) : y + h + 28, max(0, x - 8) : x + w + 8] = True
    kernel = np.ones((3, 3), np.uint8)
    goblin_mask = cv2.dilate((diff & green & ~covered).astype(np.uint8), kernel, iterations=1).astype(bool)
    goblins = []
    for box in components(goblin_mask, min_area=160, max_area=1400):
        x, y, w, h, area = box
        if not (16 <= w <= 58 and 18 <= h <= 72):
            continue
        if 540 <= y <= 600 or 790 <= y <= 870 or y < 280:
            continue
        if x + w / 2 > 210 or y < 390:
            continue
        patch = green[y : y + h, x : x + w]
        if patch.size == 0 or float(patch.mean()) < 0.35:
            continue
        if w < 28 or h < 28:
            continue
        goblins.append(box)
    giants_kept = []
    for box in giant_boxes:
        x, y, w, h, area = box
        if not (70 <= w <= 140 and 80 <= h <= 180):
            continue
        if not (70 <= x <= 200 and 310 <= y <= 680):
            continue
        giants_kept.append((x, y, w, h, area))
    return giants_kept, _clusters(goblins)


def _clusters(boxes, gap: float = 70.0):
    """挨在一起的矛哥布林收成一群一個框。"""

    pending = list(boxes)
    groups = []
    while pending:
        seed = pending.pop(0)
        group = [seed]
        changed = True
        while changed:
            changed = False
            rest = []
            for box in pending:
                if any(_close(box, other, gap) for other in group):
                    group.append(box)
                    changed = True
                else:
                    rest.append(box)
            pending = rest
        xs = [box[0] for box in group]
        ys = [box[1] for box in group]
        xe = [box[0] + box[2] for box in group]
        ye = [box[1] + box[3] for box in group]
        x, y = min(xs), min(ys)
        w, h = max(xe) - x, max(ye) - y
        if 28 <= w <= 160 and 28 <= h <= 120:
            groups.append((x, y, w, h, w * h))
    return groups


def _close(left, right, gap: float) -> bool:
    lx = left[0] + left[2] / 2
    ly = left[1] + left[3] / 2
    rx = right[0] + right[2] / 2
    ry = right[1] + right[3] / 2
    return ((lx - rx) ** 2 + (ly - ry) ** 2) ** 0.5 <= gap


def draw(image, giants, goblins):
    canvas = image.copy()
    for x, y, w, h, _area in giants:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 255), 2)
    for x, y, w, h, _area in goblins:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 80, 255), 2)
    return canvas


def _pack(arena, name: str, box, width: int, height: int) -> dict:
    x, y, w, h, _area = box
    ax, ay = arena.screen_to_arena(x + w / 2.0, y + h)
    return {
        "name": name,
        "side": "enemy",
        "x": round(float(ax), 2),
        "y": round(float(ay), 2),
        "bbox": [
            round(x / width, 4),
            round(y / height, 4),
            round(w / width, 4),
            round(h / height, 4),
        ],
    }


def main() -> None:
    import sys

    from cr_agent.state.tables import load_arena

    sys.path.insert(0, str(ROOT / "src"))
    write = "--write" in sys.argv
    base = cv2.imread(str(FOLDER / "f000001.jpg"))
    labels = [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    arena = load_arena(str(ROOT / "configs" / "arena_calibration.yaml"))
    OUT.mkdir(parents=True, exist_ok=True)
    boxed = {}
    for row in labels:
        number = int(row["frame"][1:7])
        if number <= 25 or not row.get("units"):
            continue
        image = cv2.imread(str(FOLDER / row["frame"]))
        giants, goblins = propose(image, base)
        height, width = image.shape[:2]
        units = [_pack(arena, "giant", box, width, height) for box in giants]
        units.extend(_pack(arena, "spear_goblins", box, width, height) for box in goblins)
        boxed[row["frame"]] = units
        canvas = draw(image, giants, goblins)
        cv2.imwrite(str(OUT / f"box_{row['frame']}"), canvas[220:980, 40:680])
        print(
            row["frame"],
            "G",
            [(x, y, w, h) for x, y, w, h, _a in giants],
            "S",
            [(x, y, w, h) for x, y, w, h, _a in goblins],
        )
    if not write:
        return
    changed = 0
    for row in labels:
        number = int(row["frame"][1:7])
        if number <= 25:
            row["units"] = []
            changed += 1
            continue
        if row["frame"] not in boxed:
            continue
        units = boxed[row["frame"]]
        row["units"] = units if units else None
        changed += 1
    LABELS.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in labels),
        encoding="utf-8",
    )
    print(f"已改 {changed} 幀的單位標註", flush=True)


if __name__ == "__main__":
    main()
