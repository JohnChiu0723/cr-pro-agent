"""補認我方的硬漢哥布林（哥布林牢籠打破後跑出來的那隻）。

偵測模型沒有這個類別，只偶爾把牠認成哥布林或火箭；沒受傷時頭上又沒有等級牌，常有好幾秒完全看不到。
牠是一大塊綠皮膚配藍色吊帶，而且一定從自己的牢籠跑出來，所以只在牢籠和牠剛才的位置附近找。
"""

from __future__ import annotations

from collections.abc import Iterable

from cr_agent.perception.detector import Detection
from cr_agent.perception.own_units import OWN_BRAWLER_READ_AS
from cr_agent.perception.unit_tracker import BRAWLER, BRAWLER_READ_AS

CAGE = "goblin_cage"
# 牢籠最多站 20 秒，時間到或被打破都會跑出一隻；加上落地和一點餘裕。
CAGE_LASTS_S = 26.0
# 牢籠中央比落點高這麼多，牠就出現在那裡（像素）。
CAGE_MIDDLE = 34

# 綠皮膚的色相。草地場景的地面也是綠的，但比較不飽和：綠色蓋滿一大片時，提高飽和度再找。
SKIN_HUE = (30, 50)
SKIN_SATS = (125, 150, 175, 195)
GROUND_SHARE = 0.15
SKIN_AREA, SKIN_W, SKIN_H, SKIN_FILL = (260, 2400), (20, 74), (20, 78), 0.35
# 吊帶在身體裡面。敵方的哥布林比較小，也沒有藍色；草地上的藍色小兵則是藍色在外面。
STRAP_HUE, STRAP_MIN, STRAP_MAX_SHARE = (100, 118), 30, 0.8
# 從預期位置最多找這麼遠（像素）；牠每秒走 1.5 格，兩幀之間不到 20 像素。
NEAR_PX = 48
BODY_W, BODY_H = 46, 52
SAME_UNIT_PX = 34


def find_own_brawlers(rgb, near: Iterable[tuple[float, float]]) -> list[Detection]:
    """near：牠身體中心應該在的像素位置。"""
    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    if (height, width) != (1280, 720):
        return []
    found: list[tuple[int, int]] = []
    reach = NEAR_PX + 40
    for x, y in near:
        x0, y0 = max(0, int(x) - reach), max(0, int(y) - reach)
        x1, y1 = min(width, int(x) + reach), min(height, int(y) + reach)
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue
        hue, sat, val = cv2.split(cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2HSV))
        strap = (hue >= STRAP_HUE[0]) & (hue <= STRAP_HUE[1]) & (sat >= 90) & (val >= 60)
        red_strap = ((hue <= 6) | (hue >= 172)) & (sat >= 120) & (val >= 60)
        best = None
        for floor in SKIN_SATS:
            skin = ((hue >= SKIN_HUE[0]) & (hue <= SKIN_HUE[1]) & (sat >= floor) & (val >= 55)).astype(np.uint8)
            if float(skin.mean()) > GROUND_SHARE:
                continue
            skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            count, ids, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
            for index in range(1, count):
                left, top, w, h, area = stats[index].tolist()
                if not (SKIN_AREA[0] <= area <= SKIN_AREA[1] and SKIN_W[0] <= w <= SKIN_W[1]
                        and SKIN_H[0] <= h <= SKIN_H[1] and area >= SKIN_FILL * w * h):
                    continue
                cx, cy = x0 + left + w / 2, y0 + top + h / 2
                if max(abs(cx - x), abs(cy - y)) > NEAR_PX:
                    continue
                body = np.zeros((h, w), np.uint8)
                outline, _ = cv2.findContours(
                    (ids[top:top + h, left:left + w] == index).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.fillPoly(body, [cv2.convexHull(np.concatenate(outline))], 1)
                blue = int(strap[top:top + h, left:left + w][body > 0].sum())
                red = int(red_strap[top:top + h, left:left + w][body > 0].sum())  # 對手的是紅色吊帶
                if max(STRAP_MIN, red) <= blue <= STRAP_MAX_SHARE * area and (best is None or area > best[0]):
                    best = (area, cx, cy)
            if best is not None:
                break
        if best is not None and all(max(abs(best[1] - a), abs(best[2] - b)) > BODY_W * 0.7 for a, b in found):
            found.append((best[1], best[2]))
    return [
        Detection(
            name=BRAWLER, category="unit", side="ally", confidence=0.6,
            foot_x_norm=cx / width, foot_y_norm=(cy + BODY_H / 2) / height,
            bbox=((cx - BODY_W / 2) / width, (cy - BODY_H / 2) / height, BODY_W / width, BODY_H / height),
        )
        for cx, cy in found
    ]


def _same_place(one: Detection, other: Detection) -> bool:
    (ax, ay, aw, ah), (bx, by, bw, bh) = one.bbox, other.bbox
    return (abs(ax + aw / 2 - bx - bw / 2) * 720 <= SAME_UNIT_PX
            and abs(ay + ah / 2 - by - bh / 2) * 1280 <= SAME_UNIT_PX)


def with_own_brawlers(detections: list[Detection], found: list[Detection], cages=()) -> list[Detection]:
    """把找到的加進偵測結果；偵測模型在同一處給的哥布林或火箭就是牠，不能算成兩隻。

    牢籠還立著的地方，牠還沒出來，那裡找到的是別的東西。``cages`` 是看等級牌確定還在的牢籠。
    """
    cages = [*cages, *(d for d in detections if d.name == CAGE and d.side == "ally")]
    found = [one for one in found if not any(_same_place(one, cage) for cage in cages)]
    if not found:
        return detections
    return [
        d for d in detections
        if not ((d.name == BRAWLER_READ_AS or d.side == "ally" and d.name in OWN_BRAWLER_READ_AS)
                and any(_same_place(one, d) for one in found))
    ] + found
