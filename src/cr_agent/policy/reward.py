"""對戰中的密集獎勵。

塔血每少 1% 記 1 分（國王塔再乘上 king_scale）。敵方掉血是正的，我方掉血是負的。
塔被打掉、國王塔倒下，另外結算破塔與勝敗。滿 10 費還停在上面的時間算漏費。
我方半場的敵方單位被清掉、而且我方單位還活著往前推，算成功防守後的反打。
傷害型法術打出去之後 2 秒、落點 3 格內完全沒有敵方單位或防禦塔受傷，記一筆空放。
"""

from __future__ import annotations

from dataclasses import dataclass

from cr_agent.estimator.clock import elixir_per_second
from cr_agent.state.schemas import TOWER_ORDER, GameState, UnitState
from cr_agent.state.tables import resolve_card_name


_DEAD = 0.01
_FULL_ELIXIR = 9.95
_OUR_HALF_Y = 16.0
_ADVANCE_Y = 0.25
# 1 倍速對局的塔血差、破塔、勝負與漏費維持這組刻度，不跟空放罰分混在一起。
_SPELL_RADIUS = 3.0
_SPELL_WINDOW_S = 2.0
DAMAGE_SPELLS = frozenset({"arrows", "fireball", "the_log", "zap", "poison", "rocket", "lightning"})
# 敵方塔中心。公主塔是防禦塔；國王塔打中也不是空放。
ENEMY_TOWER_TILES = {
    "enemy_left": (3.5, 25.5),
    "enemy_right": (14.5, 25.5),
    "enemy_king": (9.0, 29.5),
}


@dataclass(frozen=True)
class RewardWeights:
    per_percent: float = 1.0
    king_scale: float = 1.5
    princess_destroy: float = 8.0
    king_destroy: float = 15.0
    win_bonus: float = 20.0
    loss_penalty: float = 20.0
    leak_penalty: float = 0.5
    counter_reward: float = 2.0
    spell_whiff: float = -0.35


@dataclass(frozen=True)
class StepReward:
    tower: float
    destroy: float
    terminal: float
    leak: float
    counter: float
    leaked_elixir: float
    spell: float = 0.0

    @property
    def total(self) -> float:
        return self.tower + self.destroy + self.terminal + self.leak + self.counter + self.spell


def step_reward(
    previous: GameState,
    current: GameState,
    *,
    weights: RewardWeights | None = None,
    leaked_elixir: float | None = None,
    spell_penalty: float = 0.0,
) -> StepReward:
    """上一幀到這一幀的獎勵。leaked_elixir 有傳入時，不再用滿費時間自己估算。

    spell_penalty 是已經結算的法術空放。2 秒窗口還沒走完時傳 0。
    """
    scale = weights or RewardWeights()
    tower, destroy, terminal = _towers(previous, current, scale)
    if leaked_elixir is None:
        leaked = own_leaked_elixir(previous, current)
    else:
        leaked = max(0.0, float(leaked_elixir))
    counter = scale.counter_reward * counter_clears(previous, current)
    return StepReward(
        tower=tower,
        destroy=destroy,
        terminal=terminal,
        leak=-scale.leak_penalty * leaked,
        counter=counter,
        leaked_elixir=leaked,
        spell=float(spell_penalty),
    )


def own_leaked_elixir(previous: GameState, current: GameState) -> float:
    """兩幀都滿 10 費時，這段時間本來該回的聖水就是漏掉的。"""
    if previous.own_elixir < _FULL_ELIXIR or current.own_elixir < _FULL_ELIXIR:
        return 0.0
    dt = float(current.elapsed_s) - float(previous.elapsed_s)
    if dt <= 0.0:
        return 0.0
    return dt * elixir_per_second(int(current.phase))


def counter_clears(previous: GameState, current: GameState) -> float:
    """清掉我方半場的敵方單位，而且我方還有人活著往前或已經過中線。"""
    before = [unit for unit in _living(previous.units, "enemy") if unit.y < _OUR_HALF_Y]
    after = [unit for unit in _living(current.units, "enemy") if unit.y < _OUR_HALF_Y]
    cleared = len(before) - len(after)
    if cleared <= 0:
        return 0.0
    allies = _living(current.units, "ally")
    if not allies:
        return 0.0
    prev_front = max((unit.y for unit in _living(previous.units, "ally")), default=0.0)
    curr_front = max(unit.y for unit in allies)
    crossed = any(unit.y >= _OUR_HALF_Y for unit in allies)
    if curr_front <= prev_front + _ADVANCE_Y and not crossed:
        return 0.0
    return float(cleared)


def played_card_name(state: GameState, action) -> str | None:
    if getattr(action, "kind", "") != "play":
        return None
    slot = getattr(action, "card_slot", None)
    if slot is None or not 0 <= int(slot) < len(state.hand):
        return None
    name = state.hand[int(slot)].name
    if not name:
        return None
    return resolve_card_name(str(name))


def damage_spell_whiff(
    state: GameState,
    action,
    follow,
    *,
    weights: RewardWeights | None = None,
    radius: float = _SPELL_RADIUS,
    window_s: float = _SPELL_WINDOW_S,
) -> float:
    """傷害型法術在窗口結束時仍完全打空，回傳負分。窗口還沒蓋滿就回 0。"""

    scale = weights or RewardWeights()
    name = played_card_name(state, action)
    if name not in DAMAGE_SPELLS:
        return 0.0
    if action.target_x is None or action.target_y is None:
        return 0.0
    target = (float(action.target_x), float(action.target_y))
    end = float(state.elapsed_s) + float(window_s)
    previous = state
    closed = False
    for frame in follow:
        if spell_hit(target, state, frame, radius) or spell_hit(target, previous, frame, radius):
            return 0.0
        previous = frame
        if float(frame.elapsed_s) + 1e-6 >= end:
            closed = True
            break
    if not closed:
        return 0.0
    return float(scale.spell_whiff)


def spell_hit(target: tuple[float, float], before: GameState, after: GameState, radius: float = _SPELL_RADIUS) -> bool:
    """落點半徑內的敵方單位扣血、陣亡，或敵方塔扣血。"""

    if _tower_hit(target, before, after, radius):
        return True
    return _unit_hit(target, before, after, radius)


class SpellLedger:
    """線上對戰用。出牌當下先掛帳，之後每幀看窗口，結算時把罰分記回那一步。"""

    def __init__(
        self,
        *,
        weights: RewardWeights | None = None,
        radius: float = _SPELL_RADIUS,
        window_s: float = _SPELL_WINDOW_S,
    ) -> None:
        scale = weights or RewardWeights()
        self.penalty = float(scale.spell_whiff)
        self.radius = float(radius)
        self.window_s = float(window_s)
        self._open: list[dict] = []

    def reset(self) -> None:
        self._open.clear()

    def open_from(self, state: GameState, action, step_index: int) -> None:
        name = played_card_name(state, action)
        if name not in DAMAGE_SPELLS or action.target_x is None or action.target_y is None:
            return
        self._open.append(
            {
                "index": int(step_index),
                "cast": state,
                "previous": state,
                "x": float(action.target_x),
                "y": float(action.target_y),
            }
        )

    def advance(self, state: GameState) -> list[tuple[int, float]]:
        settled: list[tuple[int, float]] = []
        still: list[dict] = []
        for item in self._open:
            target = (item["x"], item["y"])
            hit = spell_hit(target, item["cast"], state, self.radius) or spell_hit(
                target, item["previous"], state, self.radius
            )
            item["previous"] = state
            if hit:
                continue
            if float(state.elapsed_s) + 1e-6 >= float(item["cast"].elapsed_s) + self.window_s:
                settled.append((int(item["index"]), self.penalty))
                continue
            still.append(item)
        self._open = still
        return settled


def _tower_hit(target: tuple[float, float], before: GameState, after: GameState, radius: float) -> bool:
    x, y = target
    for key, (tile_x, tile_y) in ENEMY_TOWER_TILES.items():
        if (tile_x - x) ** 2 + (tile_y - y) ** 2 > radius ** 2 + 1e-6:
            continue
        previous = _ratio(before, key)
        current = _ratio(after, key)
        if previous is None or current is None:
            continue
        if current < previous - 1e-4:
            return True
    return False


def _unit_hit(target: tuple[float, float], before: GameState, after: GameState, radius: float) -> bool:
    x, y = target
    for unit, later in _pair_units(_enemies(before), _enemies(after)):
        if later is None:
            if _near(unit, x, y, radius) and not _dead_hp(unit):
                return True
            continue
        damaged = _hp_dropped(unit, later) or (_dead_hp(later) and not _dead_hp(unit))
        if damaged and (_near(unit, x, y, radius) or _near(later, x, y, radius)):
            return True
    return False


def _enemies(state: GameState) -> list[UnitState]:
    return [unit for unit in state.units if unit.side == "enemy"]


def _pair_units(before: list[UnitState], after: list[UnitState]) -> list[tuple[UnitState, UnitState | None]]:
    used: set[int] = set()
    pairs: list[tuple[UnitState, UnitState | None]] = []
    for unit in before:
        best = None
        best_distance = None
        for index, other in enumerate(after):
            if index in used:
                continue
            if unit.track_id is not None and other.track_id is not None:
                if unit.track_id != other.track_id:
                    continue
                distance = 0.0
            else:
                if resolve_card_name(unit.name) != resolve_card_name(other.name):
                    continue
                distance = (float(unit.x) - float(other.x)) ** 2 + (float(unit.y) - float(other.y)) ** 2
                if distance > 16.0:
                    continue
            if best is None or distance < best_distance:
                best = index
                best_distance = distance
        if best is None:
            pairs.append((unit, None))
            continue
        used.add(best)
        pairs.append((unit, after[best]))
    return pairs


def _near(unit: UnitState, x: float, y: float, radius: float) -> bool:
    return (float(unit.x) - x) ** 2 + (float(unit.y) - y) ** 2 <= radius ** 2 + 1e-6


def _hp_dropped(before: UnitState, after: UnitState) -> bool:
    if before.hp_ratio is None or after.hp_ratio is None:
        return False
    return float(after.hp_ratio) < float(before.hp_ratio) - 1e-3


def _dead_hp(unit: UnitState) -> bool:
    return unit.hp_ratio is not None and float(unit.hp_ratio) <= 0.05


def _towers(previous: GameState, current: GameState, weights: RewardWeights) -> tuple[float, float, float]:
    tower = 0.0
    destroy = 0.0
    terminal = 0.0
    for key in TOWER_ORDER:
        before = _ratio(previous, key)
        after = _ratio(current, key)
        if before is None or after is None:
            continue
        dealt = max(0.0, before - after) * 100.0
        scale = weights.king_scale if key.endswith("king") else 1.0
        signed = dealt * weights.per_percent * scale
        enemy = key.startswith("enemy_")
        tower += signed if enemy else -signed
        if before <= _DEAD or after > _DEAD:
            continue
        bonus = weights.king_destroy if key.endswith("king") else weights.princess_destroy
        if enemy:
            destroy += bonus
            if key == "enemy_king":
                terminal += weights.win_bonus
        else:
            destroy -= bonus
            if key == "ally_king":
                terminal -= weights.loss_penalty
    return tower, destroy, terminal


def _ratio(state: GameState, key: str) -> float | None:
    tower = state.towers.get(key)
    if tower is None or tower.hp_ratio is None:
        return None
    return max(0.0, min(1.0, float(tower.hp_ratio)))


def _alive(unit: UnitState) -> bool:
    if unit.hp_ratio is None:
        return True
    return float(unit.hp_ratio) > 0.05


def _living(units, side: str) -> list[UnitState]:
    return [unit for unit in units if unit.side == side and _alive(unit)]
