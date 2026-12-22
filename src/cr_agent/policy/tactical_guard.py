"""斬殺覆寫與防守座標的小幅校準。

網路落點離標準幾何很遠時不拉過去，只在已經接近時對齊。
斬殺看手牌裡付得起的瞬間法術組合（火球加滾木這種連發也算）。
我方半場有單位時，用未來 1.5 秒他們打在我方塔上的傷害和塔的剩餘血量比，
傷害較小才接管。
"""

from __future__ import annotations

from dataclasses import dataclass

from cr_agent.policy.base import Policy
from cr_agent.policy.rule_policy import MIN_DEPLOY_Y
from cr_agent.state.schemas import (
    ActionCommand,
    GameState,
    play_action,
)
from cr_agent.state.tables import Catalog


_ENEMY_TOWERS = (
    ("enemy_left", "enemy_left_princess"),
    ("enemy_right", "enemy_right_princess"),
    ("enemy_king", "enemy_king"),
)
_ALLY_TOWER_KEYS = ("ally_left_princess", "ally_right_princess", "ally_king")
_DEFAULT_ALLY_TOWERS = ((3.5, 5.5), (14.5, 5.5), (9.0, 2.0))
SPELL_TRAVEL_S = 1.5


@dataclass
class _Option:
    slot: int
    card: str
    cost: int
    damage: int
    travel: float


@dataclass
class _Shot:
    slot: int
    card: str
    cost: int
    damage: int
    tower_key: str
    anchor_name: str
    hp: float
    combo: str


class TacticalGuard:
    def __init__(
        self,
        inner: Policy,
        catalog: Catalog,
        anchors: dict[str, tuple[float, float]],
        *,
        snap_radius: float = 1.25,
        spread_radius: float = 0.85,
        spread_distance: float = 1.3,
        our_half_y: float = 16.0,
        spell_travel_s: float = SPELL_TRAVEL_S,
        kite_cards: frozenset[str] | set[str] | tuple[str, ...] = (),
        building_cards: frozenset[str] | set[str] | tuple[str, ...] = (),
        levels: dict[str, int] | None = None,
        bypass_geometry_snap: bool = False,
    ) -> None:
        self.inner = inner
        self.catalog = catalog
        self.anchors = anchors
        self.snap_radius = snap_radius
        self.spread_radius = spread_radius
        self.spread_distance = spread_distance
        self.our_half_y = our_half_y
        self.spell_travel_s = spell_travel_s
        self.kite_cards = frozenset(kite_cards)
        self.building_cards = frozenset(building_cards)
        self.levels = dict(levels or {})
        # RulePolicy 仍做貼近幾何點的校準。BCPolicy 由 Engine 把這個旗標打開，落點保持模型輸出。
        self.bypass_geometry_snap = bool(bypass_geometry_snap)

    def reset_match(self) -> None:
        reset = getattr(self.inner, "reset_match", None)
        if reset is not None:
            reset()

    def choose(self, state: GameState) -> ActionCommand:
        lethal = self.lethal_command(state)
        if lethal is not None:
            return lethal
        action = self.inner.choose(state)
        if self.bypass_geometry_snap:
            # 風箏點、建築點的貼近吸點仍交給模型。沉進國王塔的落點遊戲不收，純模型也拉回塔前。
            return self._clear_of_king(state, action)
        if action.kind != "play" or action.target_x is None or action.target_y is None:
            return action
        snapped = self._snap(state, action)
        if snapped is not None:
            return self._clear_of_king(state, snapped)
        return self._clear_of_king(state, self._spread(state, action))

    def lethal_command(self, state: GameState) -> ActionCommand | None:
        if not self._safe(state):
            return None
        shot = self._best_shot(state)
        if shot is None:
            return None
        point = self.anchors.get(shot.anchor_name)
        if point is None:
            return None
        return play_action(
            shot.slot,
            point[0],
            point[1],
            reason=f"lethal:{shot.combo}:{shot.tower_key}",
        )

    def _spell_options(self, state: GameState) -> list[_Option]:
        options: list[_Option] = []
        for slot in state.hand:
            if not slot.ready or not slot.name:
                continue
            damage = self.catalog.crown_damage(slot.name, self.levels.get(slot.name, 11))
            if damage is None:
                continue
            stats = self.catalog.get(slot.name)
            travel = 0.0 if stats is None or stats.travel_time_s is None else stats.travel_time_s
            options.append(_Option(slot.index, slot.name, slot.cost, damage, travel))
        return options

    def _best_shot(self, state: GameState) -> _Shot | None:
        options = self._spell_options(state)
        if not options:
            return None
        best: _Shot | None = None
        for tower_key, anchor_name in _ENEMY_TOWERS:
            tower = state.towers.get(tower_key)
            if tower is None or tower.hp is None or tower.hp <= 0:
                continue
            best = _prefer(best, self._combo_for_tower(options, state.own_elixir, tower_key, anchor_name, tower.hp))
        return best

    def _combo_for_tower(
        self,
        options: list[_Option],
        elixir: float,
        tower_key: str,
        anchor_name: str,
        hp: float,
    ) -> _Shot | None:
        best: _Shot | None = None
        count = len(options)
        for mask in range(1, 1 << count):
            chosen = [options[index] for index in range(count) if mask & (1 << index)]
            cost = sum(item.cost for item in chosen)
            if cost > elixir + 1e-6:
                continue
            damage = sum(item.damage for item in chosen)
            if damage < hp:
                continue
            # 飛得比較久的先放，後面的快法術才有機會同時落到塔上。
            play = max(chosen, key=lambda item: (item.travel, -item.slot))
            names = "+".join(item.card for item in sorted(chosen, key=lambda item: item.card))
            candidate = _Shot(play.slot, play.card, cost, damage, tower_key, anchor_name, hp, names)
            best = _prefer(best, candidate)
        return best

    def _safe(self, state: GameState) -> bool:
        """只計算 1.5 秒內真的能打到我方塔的單位，時間扣掉走過去的那段。"""
        incoming = 0.0
        unknown = False
        towers = self._ally_tower_points()
        for unit in state.units:
            if unit.side != "enemy" or unit.category not in ("unit", "evolution", "building"):
                continue
            stats = self.catalog.get(unit.name)
            move_speed = 1.5 if stats is None or stats.move_speed is None else stats.move_speed
            attack_range = 1.0 if stats is None or stats.attack_range is None else stats.attack_range
            dist = _nearest_distance(unit.x, unit.y, towers)
            window = attack_window(dist, move_speed, attack_range, self.spell_travel_s)
            if window <= 0:
                continue
            per_hit = self.catalog.hit_damage(unit.name, self.levels.get(unit.name, 11))
            if per_hit is None or stats is None or not stats.hit_speed:
                unknown = True
                continue
            incoming += per_hit * (window / stats.hit_speed)
        if incoming <= 0 and not unknown:
            return True
        ours = [
            tower.hp
            for key in ("ally_left", "ally_right", "ally_king")
            if (tower := state.towers.get(key)) is not None and tower.hp is not None and tower.hp > 0
        ]
        if not ours:
            return False
        return incoming < min(ours) and not unknown

    def _ally_tower_points(self) -> tuple[tuple[float, float], ...]:
        points = []
        for key, default in zip(_ALLY_TOWER_KEYS, _DEFAULT_ALLY_TOWERS):
            points.append(self.anchors.get(key, default))
        return tuple(points)

    def _snap(self, state: GameState, action: ActionCommand) -> ActionCommand | None:
        name = state.hand[action.card_slot].name if action.card_slot is not None else None
        if not name or action.target_x is None or action.target_y is None:
            return None
        anchor_name = None
        if name in self.kite_cards:
            anchor_name = self._pressure_anchor(state, "kite_left", "kite_right")
        elif name in self.building_cards:
            anchor_name = self._pressure_anchor(state, "building_left", "building_right")
        if anchor_name is None:
            return None
        point = self.anchors.get(anchor_name)
        if point is None:
            return None
        if _distance(action.target_x, action.target_y, point[0], point[1]) > self.snap_radius:
            return None
        return play_action(
            action.card_slot,
            point[0],
            point[1],
            drag=action.is_drag,
            reason=f"snap:{anchor_name}",
        )

    def _pressure_anchor(self, state: GameState, left: str, right: str) -> str | None:
        threat = None
        for unit in state.units:
            if unit.side != "enemy" or unit.category not in ("unit", "evolution"):
                continue
            if unit.y >= 18.0:
                continue
            if threat is None or unit.y < threat.y:
                threat = unit
        if threat is None:
            return None
        return left if threat.x < 9.0 else right

    def _spread(self, state: GameState, action: ActionCommand) -> ActionCommand:
        name = state.hand[action.card_slot].name if action.card_slot is not None else None
        stats = self.catalog.get(name) if name else None
        if stats is None or stats.kind != "troop" or action.target_x is None or action.target_y is None:
            return action
        nearest = None
        nearest_d = self.spread_radius
        for unit in state.units:
            if unit.side != "ally" or unit.category not in ("unit", "evolution", "building"):
                continue
            distance = _distance(unit.x, unit.y, action.target_x, action.target_y)
            if distance < nearest_d:
                nearest_d = distance
                nearest = unit
        if nearest is None:
            return action
        vx = action.target_x - nearest.x
        vy = action.target_y - nearest.y
        norm = (vx * vx + vy * vy) ** 0.5
        if norm < 1e-6:
            vx, vy, norm = 1.0, 0.0, 1.0
        return play_action(
            action.card_slot,
            action.target_x + vx / norm * self.spread_distance,
            action.target_y + vy / norm * self.spread_distance,
            drag=action.is_drag,
            reason="spread",
        )

    def _clear_of_king(self, state: GameState, action: ActionCommand) -> ActionCommand:
        """散開推算可以把沉底點推進國王塔。兵和建築的 tile_y 拉回 4.5，法術仍可指塔。"""
        if action.kind != "play" or action.target_y is None or action.target_y >= MIN_DEPLOY_Y:
            return action
        if self._is_spell(state, action):
            return action
        return play_action(
            action.card_slot,
            action.target_x,
            MIN_DEPLOY_Y,
            drag=action.is_drag,
            reason=action.reason,
        )

    def _is_spell(self, state: GameState, action: ActionCommand) -> bool:
        if action.card_slot is None or not 0 <= action.card_slot < len(state.hand):
            return False
        name = state.hand[action.card_slot].name
        stats = self.catalog.get(name) if name else None
        return stats is not None and stats.kind == "spell"


def _prefer(current: _Shot | None, candidate: _Shot | None) -> _Shot | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    if candidate.hp != current.hp:
        return candidate if candidate.hp < current.hp else current
    if candidate.cost != current.cost:
        return candidate if candidate.cost < current.cost else current
    if candidate.damage != current.damage:
        return candidate if candidate.damage > current.damage else current
    return current


def attack_window(dist: float, move_speed: float, attack_range: float, horizon: float) -> float:
    """走不到攻擊距離就回 0；已經在範圍內則整段 horizon 都算在輸出。"""
    if move_speed <= 0:
        return horizon if dist <= attack_range else 0.0
    travel = max(0.0, (dist - attack_range) / move_speed)
    if travel >= horizon:
        return 0.0
    return horizon - travel


def _nearest_distance(x: float, y: float, points: tuple[tuple[float, float], ...]) -> float:
    return min(_distance(x, y, px, py) for px, py in points)


def _distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
