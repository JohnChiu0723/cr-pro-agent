"""還沒有行為克隆權重時，用幾條開局規則先打。斬殺與落點微調交給外層的 TacticalGuard。"""

from __future__ import annotations

from cr_agent.state.schemas import ActionCommand, CardSlot, GameState, UnitState, play_action, wait_action
from cr_agent.state.tables import Catalog, resolve_card_name


# 己方國王塔中心約在 y=3.8，碰撞箱會吃掉更低的落點。沉底、防守都要落在塔前方。
MIN_DEPLOY_Y = 4.5
GOLD_DEFENSE = (9.0, 10.5)
BRIDGE_LEFT = (3.5, 15.5)
BRIDGE_RIGHT = (14.5, 15.5)
BEHIND_KING = (9.0, 4.5)
# 滿費時未知槽與非預設卡的安全過牌位。比國王塔碰撞箱再往前一點。
SAFE_CYCLE = (9.0, 5.5)
PRINCESS_REAR_LEFT = (5.0, 6.5)
PRINCESS_REAR_RIGHT = (13.0, 6.5)
# 河道對岸 y <= 17.5 的遠程單位（公主、連弩、迫擊砲、神箭）也會打到塔。
THREAT_Y = 17.5
LEAK_ELIXIR = 9.6

BUILDINGS = (
    "cannon",
    "tesla",
    "inferno_tower",
    "bomb_tower",
    "mortar",
    "tombstone",
    "furnace",
    "goblin_cage",
    "goblin_hut",
    "barbarian_hut",
    "elixir_collector",
    "x_bow",
    "goblin_drill",
)
KITE = ("ice_spirit", "skeletons", "ice_golem")
RANGED = (
    "musketeer",
    "archers",
    "dart_goblin",
    "firecracker",
    "wizard",
    "ice_wizard",
    "electro_wizard",
    "magic_archer",
    "princess",
)
ATTACK = (
    "hog_rider",
    "royal_giant",
    "ram_rider",
    "battle_ram",
    "royal_hogs",
    "balloon",
    "giant",
    "goblin_giant",
    "golem",
    "lava_hound",
    "electro_giant",
    "pekka",
    "mega_knight",
    "elite_barbarians",
    "wall_breakers",
    "miner",
    "graveyard",
    "goblin_barrel",
)
CYCLE = (
    "ice_spirit",
    "skeletons",
    "ice_golem",
    "electro_spirit",
    "fire_spirit",
    "heal_spirit",
    "bats",
    "spear_goblins",
    "goblins",
)


class RulePolicy:
    def __init__(self, catalog: Catalog | None = None) -> None:
        self.catalog = catalog

    def choose(self, state: GameState) -> ActionCommand:
        threat = _deepest_threat(state)
        if threat is not None:
            defended = self._defend(state, threat)
            if defended is not None:
                return defended
        if state.own_elixir >= LEAK_ELIXIR and threat is None:
            spent = self._spend(state)
            if spent is not None:
                return spent
        return wait_action()

    def _defend(self, state: GameState, threat: UnitState) -> ActionCommand | None:
        slot = _first_ready(state, BUILDINGS) or _first_ready(state, KITE)
        if slot is not None:
            return _place(slot.index, GOLD_DEFENSE[0], GOLD_DEFENSE[1], "defend")
        slot = _first_ready(state, RANGED)
        if slot is not None:
            point = PRINCESS_REAR_LEFT if threat.x < 9.0 else PRINCESS_REAR_RIGHT
            return _place(slot.index, point[0], point[1], "defend_ranged")
        # 沒有對得上的解牌時，仍然把已經亮起的 unknown 槽下在防守位，避免乾等。
        unknown = _ready_unknown(state)
        if unknown is not None:
            return _place(unknown.index, GOLD_DEFENSE[0], GOLD_DEFENSE[1], "defend")
        return None

    def _spend(self, state: GameState) -> ActionCommand | None:
        slot = _first_ready(state, ATTACK)
        if slot is not None:
            point = _bridge(state)
            return _place(slot.index, point[0], point[1], "attack")
        slot = _first_ready(state, CYCLE)
        if slot is not None:
            return _place(slot.index, BEHIND_KING[0], BEHIND_KING[1], "cycle")
        troop, other = self._off_list_cards(state)
        if troop is not None:
            return _place(troop.index, BRIDGE_LEFT[0], BRIDGE_LEFT[1], "attack")
        if other is not None:
            return _place(other.index, SAFE_CYCLE[0], SAFE_CYCLE[1], "cycle")
        unknown = _ready_unknown(state)
        if unknown is not None:
            return _place(unknown.index, SAFE_CYCLE[0], SAFE_CYCLE[1], "cycle")
        slot = _cheapest(state)
        if slot is None:
            return None
        return _place(slot.index, SAFE_CYCLE[0], SAFE_CYCLE[1], "cycle")

    def _off_list_cards(self, state: GameState) -> tuple[CardSlot | None, CardSlot | None]:
        """進攻／過牌清單以外，仍然亮著的已知卡。確認是部隊的優先，其餘卡另計。"""
        troop = None
        other = None
        for slot in state.hand:
            if not _can_drop(state, slot) or _is_unknown(slot):
                continue
            name = resolve_card_name(slot.name or "")
            if name in ATTACK or name in CYCLE:
                continue
            if troop is None and self._is_confirmed_troop(slot):
                troop = slot
                continue
            if other is None:
                other = slot
        return troop, other

    def _is_confirmed_troop(self, slot: CardSlot) -> bool:
        if self.catalog is None or not slot.name or _is_unknown(slot):
            return False
        card = self.catalog.get(slot.name)
        return card is not None and card.kind == "troop"


def _place(slot: int, x: float, y: float, reason: str) -> ActionCommand:
    """預設落點的 tile_y 至少 4.5，避免壓在己方國王塔上。"""
    return play_action(slot, float(x), max(float(y), MIN_DEPLOY_Y), reason=reason)


def _deepest_threat(state: GameState) -> UnitState | None:
    threat = None
    for unit in state.units:
        if unit.side != "enemy" or unit.category not in ("unit", "evolution", "building"):
            continue
        if unit.y > THREAT_Y:
            continue
        if threat is None or unit.y < threat.y:
            threat = unit
    return threat


def _bridge(state: GameState) -> tuple[float, float]:
    enemies = [unit for unit in state.units if unit.side == "enemy"]
    if not enemies:
        return BRIDGE_LEFT
    average_x = sum(unit.x for unit in enemies) / len(enemies)
    return BRIDGE_RIGHT if average_x < 9.0 else BRIDGE_LEFT


def _first_ready(state: GameState, names: tuple[str, ...]) -> CardSlot | None:
    wanted = set(names)
    for slot in state.hand:
        if not _playable(state, slot):
            continue
        if slot.name in wanted or resolve_card_name(slot.name or "") in wanted:
            return slot
    return None


def _cheapest(state: GameState) -> CardSlot | None:
    best = None
    for slot in state.hand:
        if not _playable(state, slot):
            continue
        if best is None or slot.cost < best.cost:
            best = slot
    return best


def _is_unknown(slot: CardSlot) -> bool:
    """辨識失敗的槽位。畫面上的 unknown 進到手牌時會變成 None，兩種都算。"""
    return (slot.name or "").strip().lower() in ("", "unknown")


def _ready_unknown(state: GameState) -> CardSlot | None:
    for slot in state.hand:
        if slot.ready and _is_unknown(slot):
            return slot
    return None


def _can_drop(state: GameState, slot: CardSlot) -> bool:
    """亮著就能下。unknown 或費用沒填上時不拿費用門檻把它濾掉。"""
    if not slot.ready:
        return False
    if _is_unknown(slot):
        return True
    if not slot.name:
        return False
    if slot.cost <= 0:
        return True
    return slot.cost <= state.own_elixir + 1e-6


def _playable(state: GameState, slot: CardSlot) -> bool:
    return bool(slot.ready and slot.name and slot.cost > 0 and slot.cost <= state.own_elixir + 1e-6)
