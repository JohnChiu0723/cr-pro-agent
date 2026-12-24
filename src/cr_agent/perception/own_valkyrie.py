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
# 已經知道她在附近時，被血條、時鐘或自己的武器遮掉一部分也認：頭髮夠大，或下面看得到一點藍裙。
# 頭髮下面是紅裙的是敵方瓦基麗。
NEAR_PX = 60
NEAR_AREA, NEAR_SIDE, NEAR_FILL = (70, 460), (8, 34), 0.38
NEAR_SURE_AREA, NEAR_BLUE, NEAR_RED = 150, 20, 40


def _hair(area: int, w: int, h: int, areas, sides, fill: float) -> bool:
    return areas[0] <= area <= areas[1] and sides[0] <= min(w, h) and max(w, h) <= sides[1] and area >= fill * w * h


def _apart(a, b) -> float:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def find_own_valkyries(rgb, near: Iterable[tuple[float, float]] = ()) -> list[Detection]:
    """near：她應該在的位置（頭頂的像素），那附近的條件放寬。"""
    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    if (height, width) != (1280, 720):
        return []
    x0, y0, x1, y1 = ARENA_CROP_XYXY
    hue, sat, val = cv2.split(cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2HSV))
    hair = ((hue >= 3) & (hue <= 14) & (sat > 170) & (val > 170)).astype(np.uint8)
    dress = ((hue >= 95) & (hue <= 112) & (sat > 120) & (val > 70) & (val < 235)).astype(np.uint8)
    red_dress = ((hue <= 2) | (hue >= 172)) & (sat > 140) & (val > 90)
    hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, hair_ids, stats, _ = cv2.connectedComponentsWithStats(hair, connectivity=8)
    _, dress_ids, dresses, _ = cv2.connectedComponentsWithStats(dress, connectivity=8)
    spots, likely = [], []  # 頭髮中心 x、頭頂 y、裙子的藍色有幾個像素
    for index in range(1, count):
        left, top, w, h, area = stats[index].tolist()
        cx, chin = left + w // 2, top + h
        under = slice(chin - 4, chin + DRESS_DEPTH), slice(max(0, cx - DRESS_HALF_WIDTH), cx + DRESS_HALF_WIDTH)
        if _hair(area, w, h, NEAR_AREA, NEAR_SIDE, NEAR_FILL):
            blue, red = int(dress[under].sum()), int(red_dress[under].sum())
            if (area >= NEAR_SURE_AREA or blue >= NEAR_BLUE) and red <= max(NEAR_RED, blue):
                likely.append((cx, top, blue))
        if not _hair(area, w, h, HAIR_AREA, HAIR_SIDE, HAIR_FILL):
            continue
        box = slice(top, top + h), slice(left, left + w)
        if np.median(sat[box][hair_ids[box] == index]) < HAIR_SAT:
            continue
        below = dress_ids[under]
        below = below[below > 0]
        if not below.size:
            continue
        _, _, dress_w, dress_h, blue = dresses[np.bincount(below).argmax()].tolist()
        if not (DRESS_AREA[0] <= blue <= DRESS_AREA[1] and DRESS_SIDE[0] <= min(dress_w, dress_h)
                and max(dress_w, dress_h) <= DRESS_SIDE[1]):
            continue
        spots.append((cx, top, blue))
    for x, y in near:
        here = (x - x0, y - y0)
        spot = min(likely, key=lambda spot: _apart(spot, here), default=None)
        if spot is not None and _apart(spot, here) <= NEAR_PX and all(_apart(spot, s) > SAME_UNIT_PX for s in spots):
            spots.append(spot)
    found = []
    for cx, top, blue in spots:
        px, py = x0 + cx, y0 + top
        found.append(Detection(
            name=NAME, category="unit", side="ally", confidence=min(0.9, 0.5 + blue / 1000),
            foot_x_norm=px / width, foot_y_norm=(py + BODY_H) / height,
            bbox=((px - BODY_W / 2) / width, py / height, BODY_W / width, BODY_H / height),
        ))
    return found


def with_own_valkyries(detections: list[Detection], found: list[Detection]) -> list[Detection]:
    """模型已經在同一處認出我方瓦基麗時不重複加。"""
    seen = [d for d in detections if d.name == NAME and d.side == "ally"]

    def new(one: Detection) -> bool:
        return all(abs(d.foot_x_norm - one.foot_x_norm) * 720 > SAME_UNIT_PX
                   or abs(d.foot_y_norm - one.foot_y_norm) * 1280 > SAME_UNIT_PX for d in seen)

    return detections + [d for d in found if new(d)]
