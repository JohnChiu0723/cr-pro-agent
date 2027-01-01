"""單位頭上的等級牌：紅底白字是敵方、藍底白字是我方。

牌子約 15~22 像素見方，在單位框上緣往上約 40 像素到往下約 15 像素，
水平靠近框的左半或中央。血條接在牌子右邊（紅或藍），血條是細長橫條，
不該被當成牌子。公主塔/國王塔的皇冠牌是黃色，也不屬於紅或藍。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from cr_agent.perception.unit_health import unit_health

# 等級牌的顏色窗（HSV，OpenCV 0..180）。與 detector.py 的血條色一致範圍。
_RED = ((0, 12), (172, 180))
_BLUE = (95, 140)
# 色相之外的飽和度/明度下限。
_MIN_SAT = 80
_MIN_VAL = 80
# 牌子的最小/最大邊長（像素）。
_MIN_SIDE = 11
_MAX_SIDE = 28
# 白色數字的判定。
_WHITE_MIN_VAL = 200
_WHITE_MAX_SAT = 70
# 牌子區域：框上緣往上/往下多少像素。
_ABOVE_PX = 46
_BELOW_PX = 16
# 白色數字至少要有多少像素，才算有牌。
_MIN_WHITE = 12
# 接近正方形的容忍（短邊/長邊）。
_MIN_SQUARE = 0.55


# 整個場地找牌：720x1280 的畫面裡，牌固定是 17x19 像素，紅或藍底、深色外框、中間白字。
FIELD = (24, 96, 700, 1072)
_FILL = {"enemy": ((165, 0, 50), (255, 85, 135)), "ally": ((40, 135, 190), (125, 203, 255))}
_EDGE = {"enemy": ((45, 0, 0), (175, 70, 95)), "ally": ((0, 0, 75), (95, 255, 215))}
# 數字有白色和金色兩種（同一場裡兩種都會出現），金色的邊緣偏橘；
# 正中間一定有純金色，靠這點和木頭、布幕的顏色分開。
_GOLD = ((195, 95, 0), (255, 235, 75))
_PURE_GOLD = ((240, 185, 0), (255, 230, 75))
_MIN_PURE = 10
# 國王塔的藍色砲台中間有反光，長得像牌；兵不會站在塔上。
_OWN_KING = (345, 815, 415, 870)


@dataclass(frozen=True)
class Badge:
    """一塊等級牌。x、y 是牌子中心，用 720x1280 畫面的像素；health 是旁邊血條的比例，看不清楚是 None。"""

    side: str
    x: float
    y: float
    health: float | None = None


def find_badges(image_rgb) -> list[Badge]:
    """找出場上所有等級牌。敵方單位一直有牌；我方單位受傷後才有，建築一直有。"""
    import cv2
    import numpy as np

    left, top, right, bottom = FIELD
    image = np.asarray(image_rgb)
    field = np.ascontiguousarray(image[top:bottom, left:right, :3])
    red, green, blue = cv2.split(field)
    white = cv2.inRange(field, (205, 205, 205), (255, 255, 255))
    gold, pure = cv2.inRange(field, *_GOLD), cv2.inRange(field, *_PURE_GOLD)
    # 兩種數字分開找：白色數字旁邊常有橘色的頭髮或火光，混在一起會認歪。
    digits = [(mask, _share(mask)) for mask in (white, gold)]
    lettered = [cv2.inRange(share, 26, 122) for _mask, share in digits]
    found: list[Badge] = []
    tens = _find_tens(white)
    for side, warm, cold, gap in (("enemy", red, blue, 80), ("ally", blue, red, 95)):
        fill = cv2.bitwise_and(cv2.inRange(field, *_FILL[side]), cv2.inRange(cv2.subtract(warm, cold), gap, 255))
        filled = _share(fill)
        coloured = cv2.inRange(filled, 66, 255)
        framing = None
        if tens:
            edge = _edge(field, fill, side, red, green, blue)
            for x, y in tens:
                if side == "ally" and (
                    _OWN_KING[0] <= x + left <= _OWN_KING[2] and _OWN_KING[1] <= y + top <= _OWN_KING[3]
                ):
                    continue
                if filled[y, x] >= 8 and _frame_share(edge, x, y, (9, 10, 11)) >= 0.6:
                    found.append(Badge(side, float(x + left), float(y + top)))
        for (digit, share), likely in zip(digits, lettered):
            rows, columns = np.nonzero(cv2.bitwise_and(likely, coloured))
            if not len(rows):
                continue
            if framing is None:
                edge = _edge(field, fill, side, red, green, blue)
                framing = _share(edge)
            framed = framing[rows, columns].astype(np.int32)
            colour = filled[rows, columns].astype(np.int32)
            total = colour + share[rows, columns] + framed
            good = (framed >= 15) & (total >= 204)
            rows, columns = rows[good], columns[good]
            score = total[good] + np.minimum(colour[good], 127) // 2
            while len(score):
                best = int(score.argmax())
                x, y = int(columns[best]), int(rows[best])
                apart = (np.abs(columns - x) > 9) | (np.abs(rows - y) > 9)
                rows, columns, score = rows[apart], columns[apart], score[apart]
                if side == "ally" and (
                    _OWN_KING[0] <= x + left <= _OWN_KING[2] and _OWN_KING[1] <= y + top <= _OWN_KING[3]
                ):
                    continue
                if any(abs(one.x - x - left) <= 9 and abs(one.y - y - top) <= 9 for one in found):
                    continue
                if digit is gold and np.count_nonzero(
                    pure[max(0, y - 9) : y + 10, max(0, x - 8) : x + 9]) < _MIN_PURE:
                    continue
                if _is_framed_digit(digit, edge, x, y):
                    found.append(Badge(side, float(x + left), float(y + top)))
    return [replace(badge, health=unit_health(image, badge, found)) for badge in found]


def _edge(field, fill, side: str, red, green, blue):
    """牌子的深色外框。"""
    import cv2

    contrast = cv2.inRange(cv2.subtract(red, green), 40, 255) if side == "enemy" else cv2.inRange(
        cv2.subtract(blue, red), 55, 255)
    return cv2.bitwise_and(cv2.bitwise_and(cv2.inRange(field, *_EDGE[side]), contrast), cv2.bitwise_not(fill))


def _find_tens(white) -> list[tuple[int, int]]:
    """「10」兩個字把牌子填滿，底色只剩一點，用底色比例找不到，改找並排的 1 和 0。"""
    import cv2

    count, labels, stats, _centres = cv2.connectedComponentsWithStats(white, connectivity=8)
    parts = [tuple(int(v) for v in row) for row in stats[1:count] if 9 <= row[3] <= 13 and 3 <= row[2] <= 18]
    ones = [part for part in parts if part[2] <= 6]
    found = []
    for x, y, w, h, _area in parts:
        if 9 <= w <= 13:
            one = next((one for one in ones if abs(one[1] - y) <= 1 and abs(one[1] + one[3] - y - h) <= 1
                        and 0 <= x - one[0] - one[2] + 1 <= 3), None)
            if one is None:
                continue
            first, hole = one[0], white[y + h // 2 - 1 : y + h // 2 + 2, x + w // 2 - 1 : x + w // 2 + 2]
        elif 14 <= w:
            first, hole = x, white[y + h // 2 - 1 : y + h // 2 + 2, x + w - 7 : x + w - 4]
        else:
            continue
        if hole.size and not hole.all():
            found.append(((first + x + w) // 2, y + h // 2))
    return found


def _share(mask):
    """每個位置周圍 15x17 像素（牌子內側）裡，屬於這個顏色的比例，0 到 255。"""
    import cv2

    return cv2.blur(mask, (15, 17), borderType=cv2.BORDER_CONSTANT)


def _is_framed_digit(white, edge, x: int, y: int) -> bool:
    """中間是一個數字大小的白塊，四邊至少三邊有深色外框（另一邊可能接著血條）。"""
    import cv2

    height, width = edge.shape
    if not (12 <= x < width - 12 and 12 <= y < height - 12):
        return False
    framed = _frame_share(edge, x, y, (8, 9, 10))
    if framed < 0.6:
        return False
    patch = (white[y - 9 : y + 10, x - 8 : x + 9] > 0).astype("uint8")
    count, _labels, stats, _centres = cv2.connectedComponentsWithStats(patch, connectivity=8)
    if count < 2:
        return False
    digit = max(stats[1:], key=lambda row: row[4])
    # 被別的牌或血條蓋住一截時數字會變矮，外框要更完整才算。
    return (9 if framed < 0.8 else 5) <= digit[3] <= 14 and 4 <= digit[2] <= 13


def _frame_share(edge, x: int, y: int, across: tuple[int, ...]) -> float:
    """四邊裡最完整的三邊，深色外框占多少。"""
    height, width = edge.shape
    if not (12 <= x < width - 12 and 12 <= y < height - 12):
        return 0.0
    sides = (
        max(edge[y - far, x - 6 : x + 7].mean() for far in (9, 10, 11)),
        max(edge[y + far, x - 6 : x + 7].mean() for far in (9, 10, 11)),
        max(edge[y - 6 : y + 7, x - far].mean() for far in across),
        max(edge[y - 6 : y + 7, x + far].mean() for far in across),
    )
    return float(sum(sorted(sides)[1:]) / 3 / 255)


def badge_side(image_rgb, bbox_norm) -> str | None:
    """讀單位等級牌判斷敵我。證據不足回 None。

    image_rgb：HWC 的 RGB 陣列（或任何 np.asarray 可收的圖）。
    bbox_norm：歸一化 (x, y, w, h)，相對整張圖。y 是框上緣。
    """
    import cv2
    import numpy as np

    if image_rgb is None or bbox_norm is None:
        return None
    rgb = np.asarray(image_rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if height < 8 or width < 8:
        return None
    try:
        x, y, w, h = (float(v) for v in bbox_norm)
    except (TypeError, ValueError):
        return None
    left = int(x * width)
    top = int(y * height)
    box_w = int(w * width)
    if box_w < 1:
        box_w = 1

    r_left = max(0, left - 4)
    r_right = min(width, left + box_w + 20)
    r_top = max(0, top - _ABOVE_PX)
    r_bottom = min(height, top + _BELOW_PX)
    if r_right <= r_left or r_bottom <= r_top:
        return None

    sub = rgb[r_top:r_bottom, r_left:r_right]
    if sub.size == 0 or sub.shape[0] < _MIN_SIDE or sub.shape[1] < _MIN_SIDE:
        return None
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    white = (val >= _WHITE_MIN_VAL) & (sat <= _WHITE_MAX_SAT)
    best_side = None
    best_area = 0
    for side, is_colored in (("enemy", _red_mask(hue, sat, val)), ("ally", _blue_mask(hue, sat, val))):
        area = _badge_area(is_colored, white)
        if area > best_area:
            best_area = area
            best_side = side
    return best_side


def _red_mask(hue, sat, val):
    import numpy as np

    lo, hi = _RED[0]
    lo2, hi2 = _RED[1]
    return (((hue >= lo) & (hue <= hi)) | ((hue >= lo2) & (hue <= hi2))) & (sat >= _MIN_SAT) & (val >= _MIN_VAL)


def _blue_mask(hue, sat, val):
    import numpy as np

    lo, hi = _BLUE
    return (hue >= lo) & (hue <= hi) & (sat >= _MIN_SAT) & (val >= _MIN_VAL)


def _badge_area(mask, white) -> int:
    """回傳牌子候選的著色面積，不是牌子就 0。"""
    import cv2
    import numpy as np

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best = 0
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if w < _MIN_SIDE or h < _MIN_SIDE or w > _MAX_SIDE or h > _MAX_SIDE:
            continue
        if min(w, h) / max(w, h) < _MIN_SQUARE:
            continue
        pad = 3
        y0 = max(0, y - pad)
        y1 = min(white.shape[0], y + h + pad)
        x0 = max(0, x - pad)
        x1 = min(white.shape[1], x + w + pad)
        if int(white[y0:y1, x0:x1].sum()) < _MIN_WHITE:
            continue
        if area > best:
            best = area
    return best
