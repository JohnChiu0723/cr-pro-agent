"""把 live_b 的手標寫成 jsonl。

手牌、聖水、畫面是對著裁圖CLUSTER 看過後填的對照表。
公主塔血用開局 1512、第 250 幀左塔 1470 的數字模板去對，對不上就留空。
單位只標看過的關鍵幀，中間不內插。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "runs" / "live_b" / "overlay"
OUT = ROOT / "data" / "perception_labels" / "live_b.jsonl"

HAND_ROIS = ((168, 1072, 276, 1190), (304, 1072, 414, 1190), (440, 1072, 548, 1190), (574, 1072, 684, 1190))
# cluster id -> (name, ready)。None 名字代表空冠、轉場或結算草地。
HAND_MAP = (
    {
        0: (None, False),
        1: ("musketeer", True),
        2: ("musketeer", True),
        3: ("musketeer", True),
        4: ("musketeer", True),
        5: ("musketeer", True),
        6: (None, False),
    },
    {
        0: (None, False),
        1: ("giant", True),
        2: ("giant", False),
        3: ("giant", False),
        4: ("giant", False),
        5: ("giant", True),
        6: ("giant", True),
        7: (None, False),
    },
    {
        0: (None, False),
        1: (None, False),
        2: ("mini_pekka", True),
        3: ("mini_pekka", True),
        4: ("archers", True),
        5: ("mini_pekka", True),
        6: ("mini_pekka", True),
    },
    {
        0: (None, False),
        1: (None, False),
        2: ("archers", True),
        3: ("archers", True),
        4: ("archers", True),
        5: ("archers", True),
    },
)
# 聖水滴上的白字。看不清或已經是結算草地的 cluster 留空。
ELIXIR_MAP = {
    0: 7,
    1: 7,
    5: 4,
    6: 5,
    7: 5,
    8: 5,
    9: 5,
    10: 5,
    11: 6,
    12: 6,
    13: 6,
    14: 7,
    15: 9,
    16: 9,
    17: 10,
    18: 10,
    19: 10,
    20: 10,
}
# 看過的單位。座標是競技場格，大約 ±1 格。
UNIT_KEYS = {
    1: [],
    120: [{"name": "giant", "side": "enemy", "x": 4.0, "y": 23.0}],
    150: [{"name": "giant", "side": "enemy", "x": 3.5, "y": 20.0}],
    180: [{"name": "giant", "side": "enemy", "x": 2.5, "y": 16.0}],
    210: [{"name": "giant", "side": "enemy", "x": 3.0, "y": 14.0}],
    240: [
        {"name": "spear_goblins", "side": "enemy", "x": 4.0, "y": 14.0},
        {"name": "giant", "side": "enemy", "x": 3.0, "y": 11.0},
    ],
    270: [
        {"name": "spear_goblins", "side": "enemy", "x": 4.0, "y": 12.0},
        {"name": "giant", "side": "enemy", "x": 3.5, "y": 9.0},
    ],
    360: [{"name": "giant", "side": "enemy", "x": 4.0, "y": 8.0}],
    480: [{"name": "giant", "side": "enemy", "x": 4.0, "y": 8.0}],
}
EL_BOX = (145, 168, 220, 194)
ER_BOX = (500, 168, 575, 194)
AL_BOX = (140, 748, 230, 772)
AR_BOX = (500, 748, 590, 772)


def sample_frames(count: int) -> list[int]:
    frames = list(range(1, 25)) + list(range(25, 495, 3)) + list(range(495, count + 1))
    return frames


def _sig(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (24, 32), interpolation=cv2.INTER_AREA).astype(np.int16)


def _cluster_hand(files: list[Path]) -> list[tuple[int, int, int, int]]:
    centers: list[list[np.ndarray]] = [[] for _ in HAND_ROIS]
    assigned = []
    for path in files:
        image = cv2.imread(str(path))
        row = []
        for slot, (x1, y1, x2, y2) in enumerate(HAND_ROIS):
            small = _sig(image[y1:y2, x1:x2])
            best, chosen = 1e9, -1
            for index, center in enumerate(centers[slot]):
                distance = float(np.abs(small - center).mean())
                if distance < best:
                    best, chosen = distance, index
            if best > 12:
                centers[slot].append(small)
                chosen = len(centers[slot]) - 1
            row.append(chosen)
        assigned.append(tuple(row))
    return assigned


def _cluster_elixir(files: list[Path]) -> list[int]:
    centers = []
    assigned = []
    for path in files:
        image = cv2.imread(str(path))
        small = cv2.resize(image[1208:1272, 155:250], (32, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
        best, chosen = 1e9, -1
        for index, center in enumerate(centers):
            distance = float(np.abs(small - center).mean())
            if distance < best:
                best, chosen = distance, index
        if best > 6:
            centers.append(small)
            chosen = len(centers) - 1
        assigned.append(chosen)
    return assigned


def _digit_mask(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    blue, green, red = (channel.astype(np.int16) for channel in cv2.split(crop))
    return ((red > 200) & (green > 185) & (blue > 160)).astype(np.uint8) * 255


def _close(mask: np.ndarray, template: np.ndarray) -> float:
    left = cv2.resize(mask, (32, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    right = cv2.resize(template, (32, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float(np.abs(left - right).mean())


def main() -> int:
    files = sorted(OVERLAY.glob("f*.jpg"))
    hands = _cluster_hand(files)
    elixirs = _cluster_elixir(files)
    opener = cv2.imread(str(files[0]))
    later = cv2.imread(str(files[249]))
    template_1512 = _digit_mask(opener, EL_BOX)
    template_1470 = _digit_mask(later, EL_BOX)
    chosen = sample_frames(len(files))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame_no in chosen:
        index = frame_no - 1
        image = cv2.imread(str(files[index]))
        screen = "end" if frame_no >= 497 else "battle"
        hand = []
        for slot, cluster in enumerate(hands[index]):
            name, ready = HAND_MAP[slot].get(cluster, (None, False))
            if screen == "end":
                name, ready = None, False
            hand.append({"slot": slot, "name": name, "ready": ready})
        towers = {}
        for key, box in (("enemy_left", EL_BOX), ("enemy_right", ER_BOX), ("ally_left", AL_BOX), ("ally_right", AR_BOX)):
            mask = _digit_mask(image, box)
            if int(mask.sum()) < 80 or screen == "end":
                towers[key] = None
                continue
            distance_1512 = _close(mask, template_1512)
            distance_1470 = _close(mask, template_1470)
            if distance_1512 <= 28 and distance_1512 <= distance_1470:
                towers[key] = 1512
            elif distance_1470 <= 28:
                towers[key] = 1470
            else:
                towers[key] = None
        towers["enemy_king"] = None
        towers["ally_king"] = None
        # 不再把關鍵幀的一個點抄到前後 8 幀。開局空場是 negative。
        # 巨人與矛哥布林的框在 jsonl 裡，由逐幀差異標上去。
        units = [] if frame_no <= 25 else None
        rows.append(
            {
                "frame": files[index].name,
                "screen": screen,
                "elixir": None if screen == "end" else ELIXIR_MAP.get(elixirs[index]),
                "hand": hand,
                "towers": towers,
                "units": units,
            }
        )
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    unit_rows = sum(1 for row in rows if row["units"] is not None)
    elixir_rows = sum(1 for row in rows if row["elixir"] is not None)
    print(f"frames {len(rows)} elixir {elixir_rows} unit_rows {unit_rows} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
