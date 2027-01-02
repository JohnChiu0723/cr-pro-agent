"""飛行、滾動中的法術和範圍法術怎麼交給模型。模擬和實戰共用，兩邊才會一致。

只有練過的版本才看得到：預設不會有這兩種單位進到模型。
對手飛行法術的落點不給，真人在它落地前也看不到標記。
"""

from __future__ import annotations

from cr_agent.policy.firstlight_v4.config import CHILD_FEATURE_NAMES, GROUP_FEATURE_NAMES

FLYING, AREA = "spell_projectile", "spell_area"
SPELLS = frozenset({FLYING, AREA})
CHILD_TYPE = {FLYING: 3, AREA: 4}  # 原模型訓練時的編號。
AREA_GROUP = 3
MAX_SPEED = 30.0  # 格／秒。最快的箭雨約 22，再高就是把兩個法術接錯。
# 範圍法術的半徑（格），16.635 版模擬器量到的值。
RADIUS = {
    "clone": 3.0, "earthquake": 3.5, "freeze": 3.0, "goblin_curse": 3.0, "graveyard": 4.0, "lightning": 3.5,
    "poison": 3.5, "rage": 3.0, "royal_delivery": 3.0, "tornado": 5.5, "vines": 2.5, "void": 2.5,
}
_CHILD = {name: CHILD_FEATURE_NAMES.index(name) for name in ("velocity_x_over_10", "velocity_y_over_10", "projectile_in_flight")}
_GROUP = {name: GROUP_FEATURE_NAMES.index(name)
          for name in ("mean_velocity_x_over_10", "mean_velocity_y_over_10", "mean_speed_over_10", "projectile_count_over_16")}


def is_spell(unit) -> bool:
    return unit.category in SPELLS


def radius(unit) -> float:
    return RADIUS.get(unit.name, 3.0) if unit.category == AREA else 0.0


def velocity(before: tuple[float, float, float], now: tuple[float, float, float]) -> tuple[float, float] | None:
    """兩次看到的 (秒, x, y) 之間的速度，格／秒。間隔不合理或快得不可能就回 None。"""
    seconds = now[0] - before[0]
    if not 0 < seconds <= 1.5:
        return None
    vx, vy = (now[1] - before[1]) / seconds, (now[2] - before[2]) / seconds
    return (vx, vy) if vx * vx + vy * vy <= MAX_SPEED ** 2 else None


def describe(unit, group: list[float], child: list[float]) -> None:
    """把法術專有的特徵寫進一列。沒有血量，所以血量欄留 0。"""
    if unit.category != FLYING:
        return
    vx, vy = unit.velocity or (0.0, 0.0)
    for row, index, values in ((child, _CHILD, (vx / 10, vy / 10, 1.0)),
                               (group, _GROUP, (vx / 10, vy / 10, (vx * vx + vy * vy) ** .5 / 10, 1 / 16))):
        for at, value in zip(index.values(), values):
            if at < len(row):
                row[at] = value
