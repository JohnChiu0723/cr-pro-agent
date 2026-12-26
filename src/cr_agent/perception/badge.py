"""單位頭上的等級牌：紅底白字是敵方、藍底白字是我方。

牌子約 15~22 像素見方，在單位框上緣往上約 40 像素到往下約 15 像素，
水平靠近框的左半或中央。血條接在牌子右邊（紅或藍），血條是細長橫條，
不該被當成牌子。公主塔/國王塔的皇冠牌是黃色，也不屬於紅或藍。
"""

from __future__ import annotations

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
