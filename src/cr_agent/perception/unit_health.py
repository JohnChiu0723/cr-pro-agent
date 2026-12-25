"""單位的血量：讀等級牌右邊那條血條。

沒受過傷的單位只有牌、沒有血條；受過傷就一直有。血條高 6 像素、上下各有一條深色框線，
右端有一條深色直線收尾。長度只有三種：小兵、一般單位、巨人這類大型單位。
"""

from __future__ import annotations

# 牌子中心往右這麼多像素開始是血條，以及血條的三種長度。
_LEFT = 10
_LENGTHS = (18, 36, 54)
_LOOK = 64
# 血條可能比牌子中心高或低幾個像素。
_SHIFTS = range(-3, 3)
_REACH = 9


def unit_health(image_rgb, badge, badges=()) -> float | None:
    """牌子旁邊血條的比例，0.02 到 1。沒有血條是 1；被擋住、看不清楚是 None。

    badges 是同一張圖的所有牌，用來知道哪裡被別的牌擋住。
    """
    import numpy as np

    x, y = int(round(badge.x)), int(round(badge.y))
    left = x + _LEFT
    width = min(_LOOK, image_rgb.shape[1] - left)
    if width < 16 or y < _REACH or y + _REACH >= image_rgb.shape[0]:
        return None
    edge, fill, slot = _colours(image_rgb[y - _REACH : y + _REACH + 1, left : left + width], badge.side)
    known = np.ones(width, bool)
    for other in badges:
        across = int(round(other.x)) - left
        if other is badge or abs(other.y - badge.y) > 13 or not 0 <= across < width + 10:
            continue
        # 別的牌擋住一截；同一邊的牌，再過去可能是它自己的血條。
        known[max(0, across - 10) : None if other.side == badge.side else across + 11] = False
    near = int(known[:16].sum())
    if near < 7:
        return None
    # 血條的高度：前 16 欄裡，哪一個高度最像「中間是血條、上下有框線」。
    best = None
    for shift in _SHIFTS:
        middle = _REACH + shift
        inside = slice(middle - 2, middle + 3)
        lined = edge[middle - 5 : middle - 2].any(axis=0) | edge[middle + 3 : middle + 6].any(axis=0)
        full = np.count_nonzero(fill[inside], axis=0)
        empty = np.count_nonzero(slot[inside], axis=0)
        bar = (full + empty >= 4) & lined & known
        score = int((full + empty)[:16][bar[:16]].sum()) - abs(shift + 0.5) / 10
        if best is None or score > best[0]:
            best = (score, bar, full >= 3, empty >= 3, np.count_nonzero(edge[inside], axis=0) >= 3)
    _score, bar, full, empty, wall = best
    if bar[:16].sum() < 0.6 * near:
        return 1.0
    full, empty = full & known, empty & known & ~full
    # 長度：裡面都是血條、右端有深色直線、再過去不是血條。右端被擋住時分不出是哪一種長度。
    scores = []
    for length in _LENGTHS:
        inner, beyond = known[: length - 3], known[length + 3 : length + 10]
        if inner.sum() < 7:
            continue
        score = bar[: length - 3].sum() / inner.sum()
        if known[length - 6 : length + 3].sum() >= 6 and beyond.sum() >= 3:
            more = bar[length + 3 : length + 10].sum() / beyond.sum()
            closed = bool((wall & known)[length - 3 : length + 3].any())
            score += float(closed and more < 0.5) - more
        elif length <= width - 3:
            score += 0.4
        scores.append((float(score), length))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < 0.6 or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.1):
        return None
    length = scores[0][1]
    ends = [c for c in range(length - 3, min(width, length + 3)) if wall[c] and known[c]]
    end = ends[0] if ends else length - 1
    first = next((c for c in range(4) if full[c] or empty[c]), 0)
    full, empty = full[first:end], empty[first:end]
    size = end - first
    if (full | empty).sum() < 0.5 * size or not (ends or empty.any()):
        return None
    # 交界：左邊的暗底加右邊的填色最少的位置。
    cost = np.concatenate([[0], np.cumsum(empty)]) + np.concatenate([np.cumsum(full[::-1])[::-1], [0]])
    places = np.flatnonzero(cost == cost.min())
    if places[-1] - places[0] > 0.25 * size:
        return None
    return float(min(1.0, max(0.02, (places[0] + places[-1]) / 2 / size)))


def _colours(area, side: str):
    """每個像素是不是框線、血（含受傷時的白閃）、空的暗底。"""
    import numpy as np

    r, g, b = area[..., :3].transpose(2, 0, 1).astype(np.int16)
    if side == "ally":
        edge = (b - r >= 30) & (r < 45) & (g < 80) & (b < 130)
        fill = ((b > 195) & (g > 150) & (b - r > 50)) | ((r > 150) & (g > 200) & (b > 200))
        slot = (r >= 40) & (r <= 92) & (g >= 50) & (g <= 100) & (b >= 80) & (b <= 145) & (b - r >= 18)
    else:
        edge = (r - g >= 45) & (g < 32) & (b < 64) & (r > 45) & (r < 190)
        fill = ((r > 180) & (r - g > 90) & (b > 60)) | ((r > 200) & (b > 150) & (g > 110))
        slot = (r >= 55) & (r <= 140) & (g >= 15) & (g <= 75) & (b >= 40) & (b <= 105) & (r - g >= 20) & (b - g >= 8)
    return edge, fill, slot
