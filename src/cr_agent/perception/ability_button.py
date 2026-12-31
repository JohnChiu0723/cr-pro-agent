"""我方英雄的技能按鈕：英雄在場時出現在右下角，位置固定。

聖水夠時是彩色，不夠時變灰；英雄倒下或技能用完就淡出。這裡只回報現在按不按得下去，要不要按由模型決定。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[3] / "assets" / "ability_buttons"
# 按鈕中心和比對半徑（720×1280 的像素）。半徑只含鈕面，外面的光圈會動。
CENTRE, RADIUS = (645, 967), 30
# 樣板取自第 12 批爬盃，用第 13、14 批的 8,049 張畫面檢查：沒有按鈕的最低 60 以上，
# 亮的幾乎都在 10 以下，被特效蓋到時最高約 55。
MAX_RMS = 55.0


@lru_cache(maxsize=None)
def _templates(name: str):
    import cv2
    import numpy as np

    pair = [cv2.imread(str(FOLDER / f"{name}_{look}.png"), cv2.IMREAD_COLOR) for look in ("ready", "grey")]
    if any(image is None for image in pair):
        raise FileNotFoundError(f"找不到技能按鈕樣板：{name}（{FOLDER}）")
    yy, xx = np.mgrid[:pair[0].shape[0], :pair[0].shape[1]]
    disc = np.hypot(xx - pair[0].shape[1] // 2, yy - pair[0].shape[0] // 2) <= RADIUS
    return [image.astype(np.float32)[disc] for image in pair], disc


def ability_ready(rgb, name: str) -> bool:
    """name 的技能按鈕是不是亮著。看不到、灰的、正在淡出都算不能按。"""
    import numpy as np

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[:2] != (1280, 720):
        return False
    looks, disc = _templates(name)
    half_h, half_w = disc.shape[0] // 2, disc.shape[1] // 2
    patch = rgb[CENTRE[1] - half_h:CENTRE[1] + half_h, CENTRE[0] - half_w:CENTRE[0] + half_w, 2::-1]
    face = np.asarray(patch, dtype=np.float32)[disc]
    ready, grey = (float(np.sqrt(((face - look) ** 2).mean())) for look in looks)
    return ready <= MAX_RMS and ready < grey
