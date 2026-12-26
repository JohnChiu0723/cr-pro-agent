"""對手出了哪張牌：一個紅色落兵時鐘算一張。

以前每一條敵方單位軌都當成一次出牌，哥布林一張牌四隻兵會扣四次費，小屋免費生的兵、
被擋住後重新認到的兵也各扣一次。現在只在時鐘出現時扣費，牌名由時鐘後面的建築，或時鐘旁剛出現的單位決定。
法術沒有時鐘：會飛的看它是不是從對手那邊往下飛，其餘仍由投射物那條路記。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

from cr_agent.perception.unit_tracker import BRAWLER
from cr_agent.state.schemas import UnitState

# 從第一次看到時鐘到定案的時間：同一張牌認到夠多次就提早定案，扣費才不會晚太多。
DECIDE_AFTER_S, DECIDE_EARLY_S, EARLY_SIGHTINGS = 1.1, 0.6, 3
# 時鐘約停 1.5 秒，而且釘在原地不動。同一處隔這麼久沒再看到就是新的一個。
SAME_CLOCK_S, SAME_CLOCK_PX = 1.6, 8.0
# 單位框底部中心到時鐘圓心的距離。群體兵會散開。
NEAR_X_PX, NEAR_Y_PX = 75.0, 85.0
# 時鐘出現前這麼久以內才冒出來的單位，算是這張牌帶來的。
FRESH_S = 0.7
# 牌名至少要認到這麼多次，而且佔時鐘旁所有新單位的一半，否則寧可記成「不知道是哪張」。
MIN_SIGHTINGS, MIN_SHARE = 2, 0.5
# 沒有時鐘、但確實是一張牌的單位。
# 建築或飛桶，和它們放出來的兵。
RELEASES = {"tombstone": "skeletons", "goblin_hut": "spear_goblins", "goblin_barrel": "goblins"}
NO_CLOCK = frozenset({"miner"})
# 從國王塔飛出來的法術。偵測常把塔倒時的皇冠當火箭、聖水殘影當箭雨，那些都不會動；
# 敵我也常標反。真的由對手放的一定往我方飛，也就是 y 變小。滾木和野蠻人滾筒在地上滾，方向一樣。
# 只看名字：偵測器把飛桶、雪球和滾木的類別標成 unit。
FLYING_SPELLS = frozenset(
    {"arrows", "fireball", "rocket", "giant_snowball", "goblin_barrel", "the_log", "barbarian_barrel"}
)
MIN_FLIGHT_TILES, SAME_FLIGHT_S = 3.0, 1.5
_SKIP = frozenset({"tower_troop", "spell_projectile"})


@dataclass
class _Clock:
    x: float
    y: float
    first: float
    last: float
    decided: bool = False
    votes: Counter = field(default_factory=Counter)
    old_votes: Counter = field(default_factory=Counter)
    most: Counter = field(default_factory=Counter)
    evolved: set[str] = field(default_factory=set)
    gang_frames: int = 0
    building: str | None = None


class OpponentPlays:
    def __init__(self) -> None:
        self._clocks: list[_Clock] = []
        self._first_seen: dict[int, float] = {}
        self._owner: dict[int, _Clock] = {}
        self.has_cage = False
        self._released: set[str] = set()
        self._mini_pekka = False
        # 牌名 -> [最近看到的時間, 最高的 y, 已經算過]
        self._flights: dict[str, list] = {}

    def reset(self) -> None:
        self._clocks.clear()
        self._first_seen.clear()
        self._owner.clear()
        self._flights.clear()
        self.has_cage = False
        self._released: set[str] = set()
        self._mini_pekka = False

    def update(
        self,
        elapsed_s: float,
        clocks: Iterable[tuple[float, float, str | None]],
        units: Iterable[UnitState],
        size: tuple[int, int] = (720, 1280),
        most_elixir: float = 10.0,
    ) -> list[tuple[str | None, bool | None]]:
        """回傳這一幀定案的出牌 [(牌名, 是否覺醒)]。牌名 None 是看到時鐘但認不出是什麼。

        most_elixir 是對手此刻最多可能有幾滴。
        """
        now = float(elapsed_s)
        enemies = [u for u in units if u.side == "enemy" and u.bbox is not None and u.category not in _SKIP
                   and u.name not in FLYING_SPELLS]
        for unit in enemies:
            self.has_cage = self.has_cage or unit.name in ("goblin_cage", BRAWLER)
            self._released.add(RELEASES.get(unit.name, ""))
            if unit.track_id is not None:
                self._first_seen.setdefault(unit.track_id, now)
        for x, y, building in clocks:
            for clock in self._clocks:
                if now - clock.last <= SAME_CLOCK_S and abs(clock.x - x) <= SAME_CLOCK_PX and abs(clock.y - y) <= SAME_CLOCK_PX:
                    clock.last = now
                    break
            else:
                clock = _Clock(x, y, now, now)
                self._clocks.append(clock)
            clock.building = clock.building or building
        open_clocks = [clock for clock in self._clocks if not clock.decided]
        # 靠圖樣提早定案的時鐘仍要認領自己的單位，不然會算到隔壁的時鐘上。
        claiming = [clock for clock in self._clocks
                    if not clock.decided or clock.building and now - clock.first <= DECIDE_AFTER_S]
        # 硬漢哥布林是牢籠打破後跑出來的，不是新出的牌。
        self._vote(claiming, [unit for unit in enemies if unit.name != BRAWLER], now, size)
        plays: list[tuple[str | None, bool | None]] = []
        for clock in open_clocks:
            age = now - clock.first
            sure = age >= DECIDE_EARLY_S and max(clock.votes.values(), default=0) >= EARLY_SIGHTINGS
            if clock.building or sure or age >= DECIDE_AFTER_S:
                clock.decided = True
                name, evolved = (clock.building, None) if clock.building else _name(clock, self._released)
                self._released.add(RELEASES.get(name, ""))
                self.has_cage = self.has_cage or name == "goblin_cage"
                # 小皮卡常被認成皮卡。付不起 7 滴，或出過小皮卡的對手，就當小皮卡。
                if name == "pekka" and (self._mini_pekka or clock.votes["mini_pekka"] or most_elixir < 7.0):
                    name = "mini_pekka"
                self._mini_pekka = self._mini_pekka or name == "mini_pekka"
                plays.append((name, evolved))
        self._clocks = [clock for clock in self._clocks if not clock.decided or now - clock.last <= SAME_CLOCK_S]
        return plays

    def spells(self, elapsed_s: float, units: Iterable[UnitState]) -> list[str]:
        """這一幀確認是對手放的飛行法術。

        units 要給偵測器這一幀的原始結果：飛桶多半被標成我方，牌組過濾之後就不見了。
        """
        now, found = float(elapsed_s), []
        for unit in units:
            if unit.name not in FLYING_SPELLS:
                continue
            flight = self._flights.get(unit.name)
            if flight is None or now - flight[0] > SAME_FLIGHT_S:
                flight = self._flights[unit.name] = [now, unit.y, False]
            flight[0], flight[1] = now, max(flight[1], unit.y)
            if not flight[2] and flight[1] - unit.y >= MIN_FLIGHT_TILES:
                flight[2] = True
                self._released.add(RELEASES.get(unit.name, ""))
                found.append(unit.name)
        return found

    def _vote(self, clocks: list[_Clock], enemies: list[UnitState], now: float, size: tuple[int, int]) -> None:
        width, height = size
        seen: dict[int, Counter] = {}
        for unit in enemies:
            left, top, w, h = unit.bbox
            foot_x, foot_y = (left + w / 2) * width, (top + h) * height
            reach = [
                (((foot_x - c.x) / NEAR_X_PX) ** 2 + ((foot_y - c.y) / NEAR_Y_PX) ** 2, i)
                for i, c in enumerate(clocks)
            ]
            if not reach or min(reach)[0] > 1.0:
                continue
            index = min(reach)[1]
            clock = clocks[index]
            fresh = unit.track_id is None or self._first_seen[unit.track_id] >= clock.first - FRESH_S
            if fresh and unit.track_id is not None:
                # 已經算在別張牌上的單位，走到這裡也不是新出的。
                fresh = self._owner.setdefault(unit.track_id, clock) is clock
            (clock.votes if fresh else clock.old_votes)[unit.name] += 1
            if fresh:
                seen.setdefault(index, Counter())[unit.name] += 1
            if unit.evolved or unit.category == "evolution":
                clock.evolved.add(unit.name)
        for index, counts in seen.items():
            for name, count in counts.items():
                clocks[index].most[name] = max(clocks[index].most[name], count)
            clocks[index].gang_frames += counts["goblins"] >= 2 and counts["spear_goblins"] >= 2


def _name(clock: _Clock, released: Collection[str] = ()) -> tuple[str | None, bool | None]:
    # 剛冒出來的優先；都沒有時才看原本就在旁邊的，可能是接回舊軌的同名單位。
    votes = clock.votes or clock.old_votes
    # 建築生出來的兵也是新單位。旁邊還有別的牌時，不讓它們決定牌名。
    others = Counter({name: count for name, count in votes.items() if name not in released})
    if max(others.values(), default=0) >= MIN_SIGHTINGS:
        votes = others
    if not votes:
        return None, None
    name, sightings = votes.most_common(1)[0]
    if clock.gang_frames < 2 and (sightings < MIN_SIGHTINGS or sightings < MIN_SHARE * sum(votes.values())):
        return None, None
    most = clock.most
    if clock.gang_frames >= 2:
        name = "goblin_gang"
    elif name == "skeletons" and most[name] >= 6:
        name = "skeleton_army"
    elif name == "minions" and most[name] >= 5:
        name = "minion_horde"
    return name, True if name in clock.evolved else None
