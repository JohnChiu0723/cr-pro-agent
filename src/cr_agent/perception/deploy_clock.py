"""對手落兵時頭上的紅色時鐘。

每次出兵或蓋建築都有，約停 1.5 秒；小屋、墓碑、女巫生出來的兵和法術沒有。
所以它能分辨「真的出了一張牌」和「場上多看到一隻兵」。我方的是藍色，不收。
圖示大小固定，用金色外圈比對，再看裡面是不是紅色。

偵測模型常認不出對手的小屋、牢籠和墓碑，只看到旁邊生出來的兵，所以另外比對時鐘後面的建築。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from cr_agent.perception.detector import ARENA_CROP_XYXY

TEMPLATE = Path(__file__).resolve().parents[3] / "assets" / "deploy_clock.png"
# 樣板裡外圈的圓心，以及外圈、鐘面的半徑（720×1280 的像素）。
CENTRE, RING, FACE = (25, 28), (17.0, 20.5), 14.0
# 外圈每個像素、每個色版的均方根色差。
# 實機上真時鐘最高 33，背景裡最像的是 41。
MAX_RMS_COARSE, MAX_RMS = 37.0, 37.0
# 鐘面只有紅、白灰和指針三種顏色。剛出現時幾乎全白，還分不出敵我，等看到紅色再算。
MIN_RED, MIN_FACE = 0.03, 0.6
SAME_CLOCK_PX = 24
BUILDINGS = TEMPLATE.parent / "enemy_buildings"
# 各樣板左上角相對圓心的位置（像素），和比對時允許的上下、左右位移。落地時會彈一下。
BUILDING_OFFSET = {"goblin_hut": (-44, -76), "goblin_cage": (-42, -66), "tombstone": (-34, -66),
                   "mini_pekka": (-22, -48)}
SLACK_UP, SLACK_DOWN, SLACK_X = 24, 8, 5
# 十場錄影裡，不是建築的最高 0.41。
MIN_BUILDING = 0.5
# 迷你皮卡不是建築，但被我方單位擋住時偵測模型常漏掉，所以一起比對。不是它的最高 0.48。
MIN_SCORE = {"mini_pekka": 0.52}


@lru_cache(maxsize=1)
def _template():
    import cv2
    import numpy as np

    full = cv2.imread(str(TEMPLATE), cv2.IMREAD_COLOR)
    if full is None:
        raise FileNotFoundError(f"找不到落兵時鐘樣板：{TEMPLATE}")
    yy, xx = np.mgrid[: full.shape[0], : full.shape[1]]
    radius = np.hypot(xx - CENTRE[0], yy - CENTRE[1])
    ring = ((radius >= RING[0]) & (radius <= RING[1])).astype(np.float32)
    half = cv2.resize(full, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    half_ring = (cv2.resize(ring, (half.shape[1], half.shape[0]), interpolation=cv2.INTER_AREA) > 0.6).astype(np.float32)
    return full.astype(np.float32), ring, half.astype(np.float32), half_ring, radius <= FACE


@lru_cache(maxsize=1)
def _buildings():
    import cv2

    found = {name: cv2.imread(str(BUILDINGS / f"{name}.png"), cv2.IMREAD_COLOR) for name in BUILDING_OFFSET}
    missing = [name for name, image in found.items() if image is None]
    if missing:
        raise FileNotFoundError(f"找不到建築樣板：{missing}（{BUILDINGS}）")
    return found


def building_behind(rgb, x: float, y: float) -> str | None:
    """時鐘後面是哪一種建築（或迷你皮卡）；都不是就回傳 None。"""
    import cv2
    import numpy as np

    best = (0.0, None)
    for name, template in _buildings().items():
        dx, dy = BUILDING_OFFSET[name]
        height, width = template.shape[:2]
        left, top = int(x) + dx - SLACK_X, int(y) + dy - SLACK_UP
        right, bottom = left + width + 2 * SLACK_X, top + height + SLACK_UP + SLACK_DOWN
        patch = np.ascontiguousarray(rgb[max(0, top):bottom, max(0, left):right, 2::-1])
        if patch.shape[0] < height or patch.shape[1] < width:
            continue
        score = float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max())
        if score >= MIN_SCORE.get(name, MIN_BUILDING):
            best = max(best, (score, name), key=lambda item: item[0])
    return best[1]


def find_enemy_clocks(rgb) -> list[tuple[float, float, str | None]]:
    """回傳每個紅色時鐘的圓心像素座標，和它後面的建築（沒有就是 None）。"""
    import cv2
    import numpy as np

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[:2] != (1280, 720):
        return []
    full, ring, half, half_ring, face = _template()
    x0, y0, x1, y1 = ARENA_CROP_XYXY
    # 靠邊的時鐘會有一小半超出競技場裁圖，左右多留一點。放在國王塔正後方的牌，時鐘頂端在第 96 列，上面也要留。
    x0, y0, x1 = x0 - 30, y0 - 30, x1 + 30
    arena = np.ascontiguousarray(rgb[y0:y1, x0:x1, 2::-1])
    small = cv2.resize(arena, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    mask = cv2.merge([half_ring] * 3)
    cost = cv2.matchTemplate(small, half, cv2.TM_SQDIFF, mask=mask)
    limit = MAX_RMS_COARSE**2 * float(mask.sum())
    found: list[tuple[float, float, str | None]] = []
    height, width = full.shape[:2]
    weight = ring[:, :, None]
    for _ in range(12):
        low, _, (hx, hy), _ = cv2.minMaxLoc(cost)
        if not low <= limit:
            break
        cost[max(0, hy - 10):hy + 11, max(0, hx - 10):hx + 11] = np.inf
        best = None
        for top in range(max(0, 2 * hy - 2), 2 * hy + 3):
            for left in range(max(0, 2 * hx - 2), 2 * hx + 3):
                patch = arena[top:top + height, left:left + width]
                if patch.shape != full.shape:
                    continue
                error = float((((patch - full) ** 2) * weight).sum() / (3.0 * ring.sum())) ** 0.5
                if best is None or error < best[0]:
                    best = (error, left, top, patch)
        if best is None or best[0] > MAX_RMS:
            continue
        inside = best[3][face].astype(np.int16)
        blue, green, red = inside[:, 0], inside[:, 1], inside[:, 2]
        is_red = (red > 170) & (red - green > 110) & (red - blue > 110)
        is_white = (np.ptp(inside, axis=1) < 45) & (inside.mean(axis=1) > 150)
        if is_red.mean() < MIN_RED or (is_red | is_white).mean() < MIN_FACE:
            continue
        x, y = x0 + best[1] + CENTRE[0], y0 + best[2] + CENTRE[1]
        if all(abs(x - fx) > SAME_CLOCK_PX or abs(y - fy) > SAME_CLOCK_PX for fx, fy, _ in found):
            found.append((float(x), float(y), building_behind(rgb, x, y)))
    return found
