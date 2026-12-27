"""場上看得見的法術：飛行、滾動中的，和落在地上的範圍法術。

只給練過的版本看（Engine.full_view），種類和速度的算法見 policy/spell_view.py。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from math import hypot

from cr_agent.perception.opponent_plays import FLYING_SPELLS
from cr_agent.perception.spell_flight import ARC, Flights
from cr_agent.policy import spell_view
from cr_agent.state.schemas import UnitState

# 滾木最慢，約 3.3 格／秒；常被認成火箭的硬漢哥布林只有 1.5，塔倒時的皇冠和特效不會動。
MIN_SPEED = 2.5
# 偵測器漏看這麼久以內，仍算同一個法術。
KEEP_S = 0.7
# 算路線時最多用最近這幾眼。
LOOKS = 6
# 範圍法術不會動。連續看到兩次、位置差不多才算，只閃一下的多半是特效。
SAME_AREA_TILES = 1.5


@dataclass
class _Spell:
    name: str
    track_id: int
    at: float
    x: float
    y: float
    velocity: tuple[float, float] | None = None
    seen: int = 1
    looks: list[tuple[float, float, float]] = field(default_factory=list)  # 秒、畫面 x、y


class FieldSpells:
    def __init__(self) -> None:
        self._spells: list[_Spell] = []
        self._next_id = -1
        self._flights: Flights | None = None

    def reset(self) -> None:
        self._spells.clear()

    def update(
        self, now: float, units: Iterable[UnitState], just_played: Callable[[str], bool] = lambda name: False,
        calibration=None,
    ) -> tuple[UnitState, ...]:
        """units 是偵測器這一幀的原始結果，x、y 是框的中心。just_played(name)：我方剛放過這張。

        偵測器給的敵我常標反。飛行的只留對手的，自己的由 JustPlayed.flying 算；範圍法術看我方有沒有剛放過。
        有給 calibration 時，量過高度的法術會換算回地面位置。
        """
        if self._flights is None and calibration is not None:
            self._flights = Flights(calibration)
        self._spells = [spell for spell in self._spells if now - spell.at <= KEEP_S]
        shown: list[UnitState] = []
        used: set[int] = set()
        for unit in units:
            flying = unit.name in FLYING_SPELLS
            if not flying and unit.name not in spell_view.RADIUS:
                continue
            spell, velocity = self._match(now, unit, flying, used)
            first = spell is None
            if first:
                spell = _Spell(unit.name, self._next_id, now, unit.x, unit.y)
                self._next_id -= 1  # 負的編號，不會和單位的撞在一起。
                self._spells.append(spell)
            else:
                spell.at, spell.x, spell.y, spell.velocity, spell.seen = now, unit.x, unit.y, velocity, spell.seen + 1
            used.add(spell.track_id)
            arcs = calibration is not None and unit.name in ARC
            if arcs:
                spell.looks = [*spell.looks[1 - LOOKS:], (now, *calibration.arena_to_screen(unit.x, unit.y))]
            if first:
                continue
            x, y, ours = unit.x, unit.y, just_played(unit.name)
            if flying:
                # 自己的在畫面上一路往上；對手的剛起飛時也會往上一點，不能只看方向。
                if velocity[1] >= 0 and (ours or not arcs):
                    continue
                if arcs:
                    found = self._flights.locate(unit.name, spell.looks)
                    if found is None:
                        continue
                    (x, y), velocity = found
                elif hypot(*velocity) < MIN_SPEED:
                    continue
                ours = False
            shown.append(UnitState(
                name=unit.name, category=spell_view.FLYING if flying else spell_view.AREA,
                side="ally" if ours else "enemy", x=x, y=y, hp_ratio=None, air=flying,
                track_id=spell.track_id, bbox=unit.bbox, velocity=velocity if flying else None,
            ))
        return tuple(shown)

    def _match(self, now: float, unit: UnitState, flying: bool, used: set[int]):
        best = None
        for spell in self._spells:
            if spell.name != unit.name or spell.track_id in used:
                continue
            gap = hypot(unit.x - spell.x, unit.y - spell.y)
            velocity = spell_view.velocity((spell.at, spell.x, spell.y), (now, unit.x, unit.y)) if flying else (0.0, 0.0)
            if velocity is None or not flying and gap > SAME_AREA_TILES:
                continue
            if best is None or gap < best[0]:
                best = gap, spell, velocity
        return (None, None) if best is None else best[1:]
