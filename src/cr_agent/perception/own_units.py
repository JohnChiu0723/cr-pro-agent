"""已知自己的牌組時，場上我方單位只可能是這 8 張牌，或它們生出來的單位。

偵測器會把冰雪造型的塔、聖水特效、爆炸讀成我方單位。這些框裡牌組內各卡的分數幾乎都是 0，
改名沒有根據，所以直接丟掉；同一隻單位前一幀讀對的名字會由追蹤器補上。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from cr_agent.perception.unit_tracker import BRAWLER, BRAWLER_READ_AS
from cr_agent.state.schemas import UnitState

# 出牌後場上出現的單位，用偵測器的類別名稱。沒有列的卡只會出現自己。
SPAWNS: dict[str, tuple[str, ...]] = {
    "barbarian_barrel": ("barbarians",),
    "barbarian_hut": ("barbarians",),
    "battle_ram": ("barbarians",),
    "barbarian_king": ("barbarians",),
    "elixir_golem": ("elixir_golemite",),
    "furnace": ("fire_spirit",),
    "giant_skeleton": ("skeletons",),
    "goblin_barrel": ("goblins",),
    "goblin_cage": ("goblin_brawler",),
    "goblin_curse": ("goblins",),
    "goblin_demolisher": ("goblins",),
    "goblin_drill": ("goblins",),
    "goblin_gang": ("goblins", "spear_goblins"),
    "goblin_giant": ("spear_goblins", "goblins"),
    "goblin_hut": ("spear_goblins", "goblins"),
    "graveyard": ("skeletons",),
    "little_prince": ("guards", "knight"),
    "minion_horde": ("minions",),
    "minion_giant": ("minions",),
    "mother_witch": ("royal_hogs",),
    "night_witch": ("bats",),
    "ram_rider": ("hog_rider",),
    "royal_delivery": ("royal_recruits",),
    "skeleton_army": ("skeletons",),
    "skeleton_barrel": ("skeletons",),
    "skeleton_king": ("skeletons",),
    "suspicious_bush": ("goblins",),
    "three_musketeers": ("musketeer",),
    "tombstone": ("skeletons",),
    "witch": ("skeletons",),
}
SAME_UNIT_TILES = 1.75
# 同一棟建築的兩個框，中心差不到這麼多像素。
SAME_BUILDING_PX = 45
# 我方的硬漢哥布林背對鏡頭，偵測器認成火箭或哥布林。
OWN_BRAWLER_READ_AS = (BRAWLER_READ_AS, "goblins")


def allowed_names(deck: Iterable[str]) -> frozenset[str] | None:
    """牌組不完整時回傳 None，代表不要過濾。鏡像只會複製牌組內的卡。"""
    deck = {name for name in deck if name}
    if len(deck) != 8:
        return None
    return frozenset(deck.union(*(SPAWNS.get(name, ()) for name in deck)))


def with_own_buildings(detections: list, standing: list) -> list:
    """補上偵測器沒認到、但等級牌還在的自己的建築。"""

    def seen(building) -> bool:
        left, top, width, height = building.bbox
        return any(
            d.name == building.name and d.side == "ally"
            and abs(d.bbox[0] + d.bbox[2] / 2 - left - width / 2) * 720 <= SAME_BUILDING_PX
            and abs(d.bbox[1] + d.bbox[3] / 2 - top - height / 2) * 1280 <= SAME_BUILDING_PX
            for d in detections
        )

    return detections + [building for building in standing if not seen(building)]


def keep_possible(units: list[UnitState], deck: Iterable[str], tracked: Iterable[UnitState] = ()) -> list[UnitState]:
    """丟掉牌組不可能產生的我方單位。旁邊已有同名敵軍時，是敵我讀反，留給追蹤器黏回敵方。"""
    allowed = allowed_names(deck)
    if allowed is None:
        return units
    enemies = [unit for unit in tracked if unit.side == "enemy"]
    kept = []
    for unit in units:
        if unit.side == "ally" and unit.name not in allowed and not any(
            enemy.name == unit.name and (enemy.x - unit.x) ** 2 + (enemy.y - unit.y) ** 2 <= SAME_UNIT_TILES**2
            for enemy in enemies
        ):
            if BRAWLER not in allowed or unit.name not in OWN_BRAWLER_READ_AS:
                continue
            unit = replace(unit, name=BRAWLER, category="unit", air=False)
        # 偵測器常對同一隻硬漢哥布林給兩個框（哥布林和火箭，或兩個哥布林）；一個牢籠只會跑出一隻。
        if unit.side == "ally" and unit.name == BRAWLER and any(
            other.side == "ally" and other.name == BRAWLER
            and (other.x - unit.x) ** 2 + (other.y - unit.y) ** 2 <= SAME_UNIT_TILES**2
            for other in kept
        ):
            continue
        kept.append(unit)
    return kept
