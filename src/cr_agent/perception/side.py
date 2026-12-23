"""新軌的 side 跟出牌次數都以牌序為準。

敵我先看畫面（偵測器前綴，沒有才看等級牌），看不到才由牌序裡還沒被軌用掉的那一次出牌決定。
配對時不要求人還站在落點旁邊：巨人過河可以超過 4 秒。
軌斷開後，只要卡名、side、位置對得上同一筆已經配對的出牌，就連回那一條。
極短的軌不寫進出牌。
"""

from __future__ import annotations

from dataclasses import dataclass

from cr_agent.state.schemas import UnitState


# 競技場 y 由我方底部往敵方頂部增加。實機河面約在畫面 y=560，對到這裡約 18。
RIVER_Y = 18.0
# 出牌到第一次框到人，巨人過河可以超過 4 秒。10 秒蓋得住，再舊的不拿來配新軌。
CLAIM_WINDOW_S = 10.0
# 只用於斷軌重連：跟這筆出牌最後一次出現的位置比，不跟最初落點比。
RECONNECT_RADIUS = 4.0
# 少於這麼多幀真正框到的軌，不寫進牌序。
MIN_SEEN_FRAMES = 3
# 既有軌黏住 side；畫面連續這麼多幀都看到相反的敵我才翻。
FLIP_FRAMES = 3
_SKIP_CATEGORIES = frozenset({"tower_troop", "spell_projectile"})


def side_from_arena_y(y: float, river_y: float = RIVER_Y) -> str:
    """河上（y 較大、畫面較上方）是敵方，河下是我方。"""
    return "enemy" if float(y) >= float(river_y) else "ally"


@dataclass
class _Play:
    at: float
    side: str
    name: str
    x: float
    y: float
    last_x: float
    last_y: float
    last_at: float
    track_id: int | None = None
    seen: int = 0
    counted: bool = False
    announced: bool = False
    from_detection: bool = False
    reserved: bool = False
    evolved: bool = False
    category: str = "unit"
    side_mismatch: int = 0


@dataclass(frozen=True)
class CountedPlay:
    side: str
    name: str
    evolved: bool | None
    category: str
    from_detection: bool


class PlayClaims:
    """牌序裡的出牌。一筆出牌最多配一條軌。"""

    def __init__(
        self,
        window_s: float = CLAIM_WINDOW_S,
        radius: float = RECONNECT_RADIUS,
        min_seen: int = MIN_SEEN_FRAMES,
    ) -> None:
        self.window_s = float(window_s)
        self.radius = float(radius)
        self.min_seen = int(min_seen)
        self._plays: list[_Play] = []
        self._queue: list[_Play] = []
        self._live: set[int] = set()

    def clear(self) -> None:
        self._plays.clear()
        self._queue.clear()
        self._live.clear()

    def remember(
        self,
        elapsed_s: float,
        side: str,
        name: str,
        x: float,
        y: float,
        *,
        counted: bool = False,
    ) -> None:
        """記一筆真正的出牌。counted 表示這筆已經在牌序裡，軌配到它時不再加一筆。"""
        if side not in ("ally", "enemy") or not name:
            return
        elapsed = float(elapsed_s)
        self._plays.append(
            _Play(
                at=elapsed,
                side=side,
                name=name,
                x=float(x),
                y=float(y),
                last_x=float(x),
                last_y=float(y),
                last_at=elapsed,
                counted=bool(counted),
            )
        )

    def side_for(self, name: str, x: float, y: float, elapsed_s: float) -> str | None:
        """最近一筆還沒配對的同名出牌。落點距離不看，人可以已經走過河。"""
        del x, y
        play = self._newest_open(name, float(elapsed_s))
        return None if play is None else play.side

    def resolve_new(
        self,
        unit: UnitState,
        elapsed_s: float,
        seen_side: str | None = None,
    ) -> tuple[str, int | None]:
        """新軌的 side，以及斷軌重連時要沿用的 track id。

        seen_side 是這一幀從畫面看到的敵我（偵測器前綴，沒有才用等級牌）。
        看得到就以畫面為準，再把同一側還沒配對的出牌認領走，避免重複記一次。
        看不到才靠牌序，最後用 y 位置猜。
        """
        elapsed = float(elapsed_s)
        revived = self._revival(unit, elapsed)
        if revived is not None:
            return revived.side, revived.track_id
        known = seen_side if seen_side in ("ally", "enemy") else None
        play = self._newest_open(unit.name, elapsed, side=known)
        if play is not None:
            play.reserved = True
            self._queue.append(play)
            return play.side, None
        return known or side_from_arena_y(unit.y), None

    def side_flips(self, units: list[UnitState], seen_sides: list[str | None]) -> dict[int, str]:
        """畫面連續 FLIP_FRAMES 幀看到相反的敵我就翻過來，並同步牌序記錄。

        回傳 {track_id: new_side}，呼叫端要同步 unit_tracker 的黏住 side。
        翻轉只改既有記錄的 side，不新增出牌，所以不會多記一次。
        """
        flips: dict[int, str] = {}
        for unit, seen in zip(units, seen_sides):
            if unit.track_id is None:
                continue
            play = self._by_track(unit.track_id)
            if play is None:
                continue
            if seen not in ("ally", "enemy"):
                continue
            if seen == play.side:
                play.side_mismatch = 0
                continue
            play.side_mismatch += 1
            if play.side_mismatch >= FLIP_FRAMES:
                play.side_mismatch = 0
                play.side = seen
                flips[unit.track_id] = seen
        return flips

    def observe(self, units: list[UnitState], held: list[bool], elapsed_s: float) -> None:
        """把這一幀的軌配上牌序，並放開活不夠久的偵測軌。"""
        elapsed = float(elapsed_s)
        present: set[int] = set()
        for index, unit in enumerate(units):
            if unit.track_id is None:
                continue
            is_held = bool(held[index]) if index < len(held) else False
            play = self._by_track(unit.track_id)
            if play is None:
                play = self._pop_queue(unit.name)
                if play is None:
                    if unit.category in _SKIP_CATEGORIES:
                        present.add(unit.track_id)
                        continue
                    play = _Play(
                        at=elapsed,
                        side=unit.side if unit.side in ("ally", "enemy") else side_from_arena_y(unit.y),
                        name=unit.name,
                        x=float(unit.x),
                        y=float(unit.y),
                        last_x=float(unit.x),
                        last_y=float(unit.y),
                        last_at=elapsed,
                        track_id=unit.track_id,
                        from_detection=True,
                        category=unit.category,
                        evolved=bool(unit.evolved),
                    )
                    self._plays.append(play)
                else:
                    play.track_id = unit.track_id
                    play.reserved = False
            if not is_held:
                play.seen += 1
                play.last_x = float(unit.x)
                play.last_y = float(unit.y)
                play.last_at = elapsed
                play.evolved = bool(unit.evolved)
                play.category = unit.category
            present.add(unit.track_id)
        gone = [play for play in self._plays if play.track_id is not None and play.track_id not in present]
        for play in gone:
            if play.seen >= self.min_seen:
                continue
            if play.from_detection:
                self._plays.remove(play)
                continue
            play.track_id = None
            play.reserved = False
            play.seen = 0
            play.last_x = play.x
            play.last_y = play.y
            play.last_at = play.at
        for play in self._plays:
            if play.reserved and play.track_id is None:
                play.reserved = False
        self._queue.clear()
        self._live = present

    def ready(self) -> list[CountedPlay]:
        """這一幀才活過最短幀數、可以記進出牌的軌。每筆只回一次。"""
        found: list[CountedPlay] = []
        for play in self._plays:
            if play.announced or play.seen < self.min_seen:
                continue
            play.announced = True
            play.counted = True
            evolved: bool | None = True if play.evolved or play.category == "evolution" else None
            found.append(
                CountedPlay(
                    side=play.side,
                    name=play.name,
                    evolved=evolved,
                    category=play.category,
                    from_detection=play.from_detection,
                )
            )
        return found

    def played_recently(self, side: str, name: str, elapsed_s: float, within_s: float) -> bool:
        return any(play.side == side and play.name == name and 0.0 <= elapsed_s - play.at <= within_s
                   for play in self._plays)

    def deployments(self, name: str) -> int:
        """牌序裡這張卡的出牌筆數。活不夠久的偵測軌不算。"""
        total = 0
        for play in self._plays:
            if play.name != name:
                continue
            if play.from_detection and not play.announced:
                continue
            total += 1
        return total

    def _newest_open(self, name: str, elapsed: float, side: str | None = None) -> _Play | None:
        best: _Play | None = None
        for play in self._plays:
            if play.name != name or play.reserved or play.track_id is not None:
                continue
            if side is not None and play.side != side:
                continue
            if elapsed + 1e-6 < play.at or elapsed - play.at > self.window_s:
                continue
            if best is None or play.at >= best.at:
                best = play
        return best

    def _revival(self, unit: UnitState, elapsed: float) -> _Play | None:
        best: _Play | None = None
        best_distance = self.radius
        for play in self._plays:
            if play.name != unit.name or play.track_id is None or play.track_id in self._live:
                continue
            if play.seen < self.min_seen:
                continue
            if elapsed - play.last_at > self.window_s:
                continue
            distance = ((play.last_x - unit.x) ** 2 + (play.last_y - unit.y) ** 2) ** 0.5
            if distance <= best_distance + 1e-9:
                best = play
                best_distance = distance
        return best

    def _by_track(self, track_id: int) -> _Play | None:
        for play in self._plays:
            if play.track_id == track_id:
                return play
        return None

    def _pop_queue(self, name: str) -> _Play | None:
        for index, play in enumerate(self._queue):
            if play.name == name and play.reserved and play.track_id is None:
                return self._queue.pop(index)
        return None
