"""法術從國王塔飛出去的路線：地面上走直線、等速，畫面上另外多了一段飛起來的高度。

模型要的是地面上的位置，畫面上看到的卻高了好幾格，不能直接換算。
速度和起飛時間用模擬器量；12/27 拿 63 次自己的火球核對，左右誤差中位數約 0.2 格。
"""

from __future__ import annotations

from collections.abc import Sequence
from math import hypot

import numpy as np

from cr_agent.policy import spell_view
from cr_agent.state.schemas import UnitState

KING = {"ally": (9.0, 3.0), "enemy": (9.0, 29.0)}
LAUNCH_S = 1.0  # 牌放下後多久起飛。
SPEED = {"arrows": 22.0, "fireball": 12.0, "giant_snowball": 16.0, "goblin_barrel": 8.0, "rocket": 7.0}
# 直接從落點往前滾的：(滾多遠, 速度)。放下 1.5 秒後才開始滾。
ROLLS = {"the_log": (10.0, 4.0), "barbarian_barrel": (4.5, 4.0)}
ROLL_S = 1.5
# 模擬裡隔 0.25 秒看一次，第二次看到才有速度，練的時候也是那時才給。
SECOND_LOOK_S = 0.5
# 箭雨有三波，模擬給的是最前面那一波的中心，比起飛點前面一點，落地後還會留一下。
ARROWS_LEAD, ARROWS_STAY_S = 1.9, 0.35
# 起飛時的高度（像素）和往下掉的加速度（像素／秒²）。沒量過的不列。
ARC = {"fireball": (51.0, 288.0), "goblin_barrel": (50.0, 210.0)}
# 看到的位置和算出來的路線差這麼多像素以內，才算是同一條。
FITS_PX = 20.0
NOISE_PX, TARGET_TILES = 8.0, 2.5
# 對手的法術多半打公主塔，再來是國王塔。只在看得不夠多、分不出落點時有用。
TOWERS = ((3.5, 6.5), (14.5, 6.5), (9.0, 3.0))
_STEP_S = 0.05


def own_flight(name: str, x: float, y: float, age: float, track_id: int | None = None) -> UnitState | None:
    """自己放下 age 秒的法術現在飛到哪裡。還沒看到第二眼、或已經落地就回 None。"""
    if name in ROLLS:
        reach, speed = ROLLS[name]
        since = age - ROLL_S
        if since < SECOND_LOOK_S / 2 or since * speed >= reach:
            return None
        at, velocity = (x, y + 0.2 + speed * since), (0.0, speed)
    elif name in SPEED:
        (kx, ky), speed, since = KING["ally"], SPEED[name], age - LAUNCH_S
        far = hypot(x - kx, y - ky)
        gone, stay = speed * since, 0.0
        if name == "arrows":
            gone, stay = gone + ARROWS_LEAD, ARROWS_STAY_S * speed
        if far == 0 or since < SECOND_LOOK_S or gone >= far + stay:
            return None
        way = ((x - kx) / far, (y - ky) / far)
        velocity = (0.0, 0.0) if gone >= far else (way[0] * speed, way[1] * speed)
        gone = min(gone, far)
        at = kx + way[0] * gone, ky + way[1] * gone
    else:
        return None
    return UnitState(name=name, category=spell_view.FLYING, side="ally", x=at[0], y=at[1], hp_ratio=None, air=True,
                     track_id=track_id, velocity=velocity)


class Flights:
    """對手每個可能的落點、每個飛行時刻，在畫面上會出現在哪裡；用來從畫面倒推地面位置。"""

    def __init__(self, calibration) -> None:
        self._calibration = calibration
        self._known: dict[str, tuple] = {}

    def _paths(self, name: str) -> tuple:
        if name in self._known:
            return self._known[name]
        (kx, ky), speed, (rise, fall) = KING["enemy"], SPEED[name], ARC[name]
        targets = np.array([(x + 0.5, y + 0.5) for x in range(18) for y in range(21)])
        far = np.hypot(targets[:, 0] - kx, targets[:, 1] - ky)
        lasts = far / speed
        times = np.arange(0.0, lasts.max() + _STEP_S, _STEP_S)
        velocity = (targets - (kx, ky)) / far[:, None] * speed
        ground = np.array((kx, ky)) + velocity[:, None, :] * times[None, :, None]
        flat = np.array([[self._calibration.arena_to_screen(x, y) for x, y in row] for row in ground.tolist()])
        left = lasts[:, None] - times[None, :]
        flat[..., 1] -= rise * left / lasts[:, None] + fall / 2 * times[None, :] * left
        flat[left < -_STEP_S] = np.inf
        off = np.min([np.hypot(targets[:, 0] - x, targets[:, 1] - y) for x, y in TOWERS], axis=0)
        self._known[name] = times, ground, velocity, flat, (off / TARGET_TILES) ** 2
        return self._known[name]

    def locate(self, name: str, looks: Sequence[tuple[float, float, float]]):
        """從看到的幾個 (秒, 畫面 x, 畫面 y) 找出最後一眼時的地面位置和速度。對不上任何一條路線就回 None。"""
        times, ground, velocity, flat, unlikely = self._paths(name)
        last = looks[-1][0]
        total = np.zeros(flat.shape[:2])
        for at, px, py in looks:
            back = int(round((last - at) / _STEP_S))
            if back >= len(times):
                return None
            gap = np.full(total.shape, np.inf)
            path = flat[:, : len(times) - back]
            gap[:, back:] = (path[..., 0] - px) ** 2 + (path[..., 1] - py) ** 2
            total += gap
        target, step = np.unravel_index(np.argmin(total / NOISE_PX ** 2 + unlikely[:, None]), total.shape)
        if total[target, step] > len(looks) * FITS_PX ** 2:
            return None
        return tuple(ground[target, step].tolist()), tuple(velocity[target].tolist())
