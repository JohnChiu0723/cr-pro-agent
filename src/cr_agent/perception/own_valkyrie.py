"""補認我方瓦基麗。偵測模型幾乎不認得藍裙的她（分數接近 0），敵方紅裙的認得。

她是橘髮配藍裙，場上沒有別的單位長這樣，所以直接找「橘色頭髮下面緊接藍色裙子」。
只在自己的牌組有瓦基麗時使用。這裡只補場上看到的單位，不影響出牌判斷。
"""

from __future__ import annotations

from collections.abc import Iterable

from cr_agent.perception.detector import ARENA_CROP_XYXY, Detection

NAME = "valkyrie"
# 頭髮：一塊接近圓形、顏色飽和的橘色。
HAIR_AREA, HAIR_SIDE = (100, 420), (11, 30)
HAIR_FILL, HAIR_SAT = 0.42, 185
# 裙子：頭髮下方一塊寬度和身體差不多的藍色。血條寬 38 px 以上，結算畫面的皇冠超過 100 px。
DRESS_DEPTH, DRESS_HALF_WIDTH = 30, 17
DRESS_AREA, DRESS_SIDE = (85, 360), (11, 34)
# 從頭髮上緣到腳的高度與身寬，依 720×1280 實機截圖量得。
BODY_W, BODY_H = 34, 54
SAME_UNIT_PX = 32


def find_own_valkyries(rgb) -> list[Detection]:
    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    if (height, width) != (1280, 720):
        return []
    x0, y0, x1, y1 = ARENA_CROP_XYXY
    hue, sat, val = cv2.split(cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2HSV))
    hair = ((hue >= 3) & (hue <= 14) & (sat > 170) & (val > 170)).astype(np.uint8)
    dress = ((hue >= 95) & (hue <= 112) & (sat > 120) & (val > 70) & (val < 235)).astype(np.uint8)
    hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, hair_ids, stats, _ = cv2.connectedComponentsWithStats(hair, connectivity=8)
    _, dress_ids, dresses, _ = cv2.connectedComponentsWithStats(dress, connectivity=8)
    found = []
    for index in range(1, count):
        left, top, w, h, area = stats[index].tolist()
        if not (HAIR_AREA[0] <= area <= HAIR_AREA[1] and HAIR_SIDE[0] <= min(w, h) and max(w, h) <= HAIR_SIDE[1]
                and area >= HAIR_FILL * w * h):
            continue
        box = slice(top, top + h), slice(left, left + w)
        if np.median(sat[box][hair_ids[box] == index]) < HAIR_SAT:
            continue
        cx, chin = left + w // 2, top + h
        below = dress_ids[chin - 4:chin + DRESS_DEPTH, max(0, cx - DRESS_HALF_WIDTH):cx + DRESS_HALF_WIDTH]
        below = below[below > 0]
        if not below.size:
            continue
        _, _, dress_w, dress_h, blue = dresses[np.bincount(below).argmax()].tolist()
        if not (DRESS_AREA[0] <= blue <= DRESS_AREA[1] and DRESS_SIDE[0] <= min(dress_w, dress_h)
                and max(dress_w, dress_h) <= DRESS_SIDE[1]):
            continue
        px, py = x0 + cx, y0 + top
        found.append(Detection(
            name=NAME, category="unit", side="ally", confidence=min(0.9, 0.5 + blue / 1000),
            foot_x_norm=px / width, foot_y_norm=(py + BODY_H) / height,
            bbox=((px - BODY_W / 2) / width, py / height, BODY_W / width, BODY_H / height),
        ))
    return found


def add_own_valkyries(detections: list[Detection], rgb, deck: Iterable[str]) -> list[Detection]:
    """模型已經在同一處認出我方瓦基麗時不重複加。"""
    if NAME not in deck or rgb is None or getattr(rgb, "ndim", 0) != 3:
        return detections
    height, width = rgb.shape[:2]
    seen = [d for d in detections if d.name == NAME and d.side == "ally"]

    def new(found: Detection) -> bool:
        return all(abs(d.foot_x_norm - found.foot_x_norm) * width > SAME_UNIT_PX
                   or abs(d.foot_y_norm - found.foot_y_norm) * height > SAME_UNIT_PX for d in seen)

    return detections + [d for d in find_own_valkyries(rgb) if new(d)]
