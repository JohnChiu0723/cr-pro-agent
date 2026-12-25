"""單位從畫面消失後最多再留 max_hold_frames 幀。

只看過一次、又不確定是真的單位，只多留兩幀：特效和塔的誤認多半只閃一下，留滿會被放大成好幾倍。
血量已經低於 0.25 的不留。讀不到血量的漏幀仍留，避免偵測閃一下就把同一隻拆成新軌。
同一條軌的 side 黏住：對上了就沿用，不因單幀類別前綴翻轉。只有新軌才重定 side。
有等級牌可看時，由 follow() 決定漏看的單位是死是活，不用猜要留幾幀。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from cr_agent.state.schemas import UnitState


BOARD_W = 18.0
BOARD_H = 32.0
# 牌子兩幀之間最多移動多少像素還算同一塊；只靠牌子最多撐幾幀。
BADGE_STEP_PX = 30.0
BADGE_ONLY_FRAMES = 40
# 名字看過這麼多次才算數，之後連續幾幀被認成別的才改名；同一塊牌的位置容許差幾個像素。
SURE_HITS = 3
DISPUTE_FRAMES = 3
SAME_BADGE_PX = 16.0
# 血量只會減少。忽然變多，多半是血條被擋住一下；連續幾幀都這樣，才是同一處換了一隻新的。
HEALTH_STEP = 0.05
HEALED_FRAMES = 3
# 偵測器沒有硬漢哥布林這一類，正面多半認成火箭。飛行中的火箭頭上不會有牌。
BRAWLER, BRAWLER_READ_AS = "goblin_brawler", "rocket"
# 頭上不會有等級牌的東西。
_BADGELESS = ("spell_projectile", "tower_troop")
# 我方受傷還活著才有牌，骷髏兵一碰就死，所以骷髏旁邊的藍牌一定是別人的。
_ONE_HIT = "skeletons"
# 這一場看過這麼多個敵方單位有牌，才相信「沒有牌就不是單位」。牌子換了樣式認不出來時，不能把敵人全藏起來。
BADGES_PROVED = 3
# 走了這麼多格還認得到的，一定是單位，沒看到牌只是認不出那種牌（例如覺醒的菱形牌）。塔和布景不會走。
WALKED_TILES = 1.5
# 偵測器這麼有把握時，沒看到牌只代表牌認不出來或被擋住，不能把單位刪掉。
# 13 場錄影裡，信心 0.7 以上又找不到牌的敵方單位，抽看 36 個都是真的；假的（開場字幕）都在 0.6 以下。
SURE_CONFIDENCE = 0.7


def _iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return inter / max(1e-9, area_left + area_right - inter)


def _box(
    unit: UnitState,
    given: tuple[float, float, float, float] | None,
    half: float,
) -> tuple[float, float, float, float]:
    if given is not None:
        return (float(given[0]), float(given[1]), float(given[2]), float(given[3]))
    return (unit.x - half, unit.y - half, unit.x + half, unit.y + half)


@dataclass
class _Track:
    unit: UnitState
    box: tuple[float, float, float, float]
    missing: int = 0
    confidence: float = 1.0
    seen_side: str | None = None
    hits: int = 1
    # 頭上等級牌的位置（像素）、看過幾次牌、連續幾幀只靠牌子撐著、連續幾幀被認成別的名字。
    badge: tuple[float, float] | None = None
    badged: int = 0
    followed: int = 0
    # 最後一次看清楚之後，總共幾幀找不到牌。
    lost: int = 0
    disputed: int = 0
    # 連續幾幀讀到的血量比之前多。
    healed: int = 0
    # 幾幀被看成覺醒的。
    evolved: int = 0
    # 第一次看到的位置（格）。
    start: tuple[float, float] | None = None
    # 偵測器曾經很有把握。
    sure: bool = False
    alive: bool | None = None


class UnitTracker:
    def __init__(
        self,
        *,
        max_hold_frames: int = 8,
        max_hold_unconfirmed: int = 2,
        hp_keep: float = 0.25,
        match_radius: float = 1.75,
        iou_min: float = 0.15,
        box_half: float = 0.45,
    ) -> None:
        self.max_hold_frames = int(max_hold_frames)
        self.max_hold_unconfirmed = int(max_hold_unconfirmed)
        self.hp_keep = float(hp_keep)
        self.match_radius = float(match_radius)
        self.iou_min = float(iou_min)
        self.box_half = float(box_half)
        self._next_id = 1
        self._tracks: list[_Track] = []
        self._badged_enemies: set[int] = set()
        # 對手這一場確實出現過的單位。
        self._enemy_names: set[str] = set()
        self.confidences: list[float] = []
        self.held: list[bool] = []
        # 這一幀偵測器給的敵我，還沒被黏住的 side 蓋掉。漏幀是 None。
        self.seen_sides: list[str | None] = []

    @property
    def units(self) -> list[UnitState]:
        return [track.unit for track in self._tracks]

    @property
    def gone(self) -> list[UnitState]:
        """多半已經不在場上的單位。軌還留著，好讓同一隻再出現時接得上，但不該再給模型看。

        12 場實戰裡，看過兩次以上的單位漏看 1 幀，約五成五會再出現；漏看 2 幀剩三成五。
        只看過一次的多半是認錯的特效，飛行中的法術則是已經落地，漏看 1 幀都只剩兩成。
        """
        return [track.unit for track in self._tracks if not self._shown(track)]

    @property
    def badge_owners(self) -> list[tuple[str, str, float, float]]:
        """上一幀每塊牌是誰的：(敵我, 名字, x, y)。"""
        return [(track.unit.side, track.unit.name, *track.badge) for track in self._tracks if track.badge is not None]

    @staticmethod
    def _shown(track: _Track) -> bool:
        if track.alive is not None:
            return track.alive
        return track.missing <= (1 if track.hits > 1 and track.unit.category != "spell_projectile" else 0)

    def follow(self, badges, shift, faint=(), side_of_new=None, sure=frozenset()) -> list[UnitState]:
        """用等級牌決定偵測器漏看的單位是死是活，並改掉只閃一下的錯名字。

        敵方單位一直有牌，我方受傷後才有。看得到的單位先認領自己頭上的牌，剩下的牌接給漏看的單位：
        接得到就還活著，位置跟著牌走；接不到就是死了，馬上不給模型看。
        還有牌沒人認領，代表那裡有一隻沒認到的單位，這時才採用偵測器沒把握的框；
        敵方只採用這一場確實出現過的名字，沒把握又沒出現過的多半認錯。
        ``badges`` 是這一幀的牌；``shift(unit, dx, dy)`` 把單位在畫面上移動幾個像素；
        ``faint`` 是信心不到門檻的單位，信心高的在前；``sure`` 是這一幀信心很高的框（UnitState.bbox）。
        """
        free = {index: badge for index, badge in enumerate(badges)}
        owner: dict[int, _Track] = {}
        pairs = []
        for track in self._tracks:
            track.alive = None
            if not track.missing and track.unit.bbox in sure:
                track.sure = True
            if track.missing or track.unit.bbox is None or track.unit.category in _BADGELESS:
                continue
            for index, badge in free.items():
                distance = _badge_gap(track.unit, badge)
                if distance is not None:
                    pairs.append((distance, index, track))
        taken: set[int] = set()
        for _distance, index, track in sorted(pairs, key=lambda pair: pair[0]):
            if index in free and id(track) not in taken:
                taken.add(id(track))
                owner[index] = track
                track.followed = 0
                self._note_badge(track, free.pop(index))
        for track in self._tracks:
            # 看得到單位、牌卻被擋住：不知道牌在哪，漏看時照舊用幀數判斷。
            if not track.missing and id(track) not in taken:
                track.badge = None
        self._settle_names(owner)
        pairs = []
        for track in self._tracks:
            if not track.missing or track.badge is None:
                continue
            reach = min(BADGE_STEP_PX + 10.0 * (track.missing - 1), 2 * BADGE_STEP_PX)
            for index, badge in free.items():
                distance = ((badge.x - track.badge[0]) ** 2 + (badge.y - track.badge[1]) ** 2) ** 0.5
                if badge.side == track.unit.side and distance <= reach:
                    pairs.append((distance, index, track))
            track.alive = False
        for _distance, index, track in sorted(pairs, key=lambda pair: pair[0]):
            if index not in free or track.alive or track.followed >= BADGE_ONLY_FRAMES:
                continue
            badge, before = free.pop(index), track.badge
            unit = shift(track.unit, badge.x - before[0], badge.y - before[1])
            half = self.box_half
            track.unit, track.box = unit, (unit.x - half, unit.y - half, unit.x + half, unit.y + half)
            track.alive, track.missing, track.followed = True, 1, track.followed + 1
            self._note_badge(track, badge)
        for track in self._tracks:
            if track.missing and track.badge is not None and not track.alive:
                track.lost += 1
        self._enemy_names.update(
            track.unit.name for track in self._tracks
            if track.unit.side == "enemy" and track.badged and track.hits >= SURE_HITS
        )
        for unit in faint:
            if unit.category in _BADGELESS or (unit.side == "enemy" and unit.name not in self._enemy_names):
                continue
            near = [(distance, index) for index, badge in free.items()
                    if (distance := _badge_gap(unit, badge)) is not None]
            if near:
                self._add_new(unit, _box(unit, None, self.box_half), side_of_new)
                self._note_badge(self._tracks[-1], free.pop(min(near)[1]))
        self._badged_enemies.update(
            track.unit.track_id for track in self._tracks if track.badged and track.unit.side == "enemy"
        )
        for track in self._tracks:
            # 敵方的兵和建築幾乎每一幀都有牌（94% 以上）；還沒看過牌的，多半是塔的造型或特效被認成單位。
            # 例外是這場確認過的名字又連續認到：6 場留出畫面裡的 14 隻，牌後來都出現了。
            if (
                len(self._badged_enemies) >= BADGES_PROVED
                and track.unit.side == "enemy" and not track.badged and track.unit.category not in _BADGELESS
                and not (track.hits > 1 and track.unit.name in self._enemy_names)
                and not track.sure and not (track.hits >= SURE_HITS and _walked(track))
            ):
                track.alive = False
        return self._publish()

    @staticmethod
    def _note_badge(track: _Track, badge) -> None:
        track.badge = (float(badge.x), float(badge.y))
        track.badged += 1
        if badge.health is None:
            return
        known = track.unit.hp_ratio
        track.healed = track.healed + 1 if known is not None and badge.health > known + HEALTH_STEP else 0
        if track.healed in (0, HEALED_FRAMES):
            track.unit, track.healed = replace(track.unit, hp_ratio=badge.health), 0

    def _settle_names(self, owner: dict[int, _Track]) -> None:
        """同一塊敵方的牌忽然換成這場沒出現過的名字，多半只閃一下：先沿用舊名字，連續幾幀都這樣才改。

        6 場留出畫面裡，這種時候舊名字對的有 56 次、新名字對的 8 次。
        這場出現過的名字馬上採用；中間斷過牌的也是，那多半是舊的死了、原地放下一張新的牌。
        """
        for track in list(owner.values()):
            if track.hits > 1 or track.unit.side != "enemy" or track.unit.name in self._enemy_names:
                continue
            before = [
                old for old in self._tracks
                if old.missing and old.badge is not None and not old.lost and old.unit.side == "enemy"
                and old.unit.name != track.unit.name and old.hits >= SURE_HITS and old.disputed < DISPUTE_FRAMES
                and max(abs(old.badge[0] - track.badge[0]), abs(old.badge[1] - track.badge[1])) <= SAME_BADGE_PX
            ]
            if not before:
                continue
            old = min(before, key=lambda item: abs(item.badge[0] - track.badge[0]) + abs(item.badge[1] - track.badge[1]))
            seen = track.unit
            old.unit = replace(
                old.unit, x=seen.x, y=seen.y, bbox=seen.bbox,
                hp_ratio=seen.hp_ratio if seen.hp_ratio is not None else old.unit.hp_ratio,
            )
            old.box, old.missing, old.followed = track.box, 0, 0
            old.badge, old.badged, old.disputed = track.badge, old.badged + 1, old.disputed + 1
            self._tracks = [item for item in self._tracks if item is not track]

    def _publish(self) -> list[UnitState]:
        self.confidences = [track.confidence for track in self._tracks]
        self.held = [track.missing > 0 for track in self._tracks]
        self.seen_sides = [track.seen_side for track in self._tracks]
        return [track.unit for track in self._tracks]

    def reset(self) -> None:
        self._tracks.clear()
        self._badged_enemies.clear()
        self._enemy_names.clear()
        self.confidences.clear()
        self.held.clear()
        self.seen_sides.clear()

    def update(
        self,
        units: list[UnitState],
        boxes: list[tuple[float, float, float, float]] | None = None,
        side_of_new=None,
        trust_ally: bool = False,
    ) -> list[UnitState]:
        """``trust_ally``：我方單位已經用牌組濾過，只看過一次也照留。"""
        incoming = [
            (
                unit,
                _box(unit, None if boxes is None or index >= len(boxes) else boxes[index], self.box_half),
            )
            for index, unit in enumerate(units)
        ]
        pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self._tracks):
            for unit_index, (unit, box) in enumerate(incoming):
                if track.unit.name != unit.name:
                    continue
                distance = ((track.unit.x - unit.x) ** 2 + (track.unit.y - unit.y) ** 2) ** 0.5
                overlap = _iou(track.box, box)
                if distance > self.match_radius and overlap < self.iou_min:
                    continue
                # 同一邊優先黏住。類別前綴翻轉時，距離夠近仍算同一隻。
                side_penalty = 0.0 if track.unit.side == unit.side else 0.35
                pairs.append((distance - overlap + side_penalty, track_index, unit_index))
        pairs.sort()
        used_tracks: set[int] = set()
        used_units: set[int] = set()
        matched: dict[int, int] = {}
        for _score, track_index, unit_index in pairs:
            if track_index in used_tracks or unit_index in used_units:
                continue
            used_tracks.add(track_index)
            used_units.add(unit_index)
            matched[track_index] = unit_index
        output: list[_Track] = []
        for track_index, track in enumerate(self._tracks):
            if track_index in matched:
                unit, box = incoming[matched[track_index]]
                kept = unit if unit.side == track.unit.side else replace(unit, side=track.unit.side)
                if kept.hp_ratio is None:
                    kept = replace(kept, hp_ratio=track.unit.hp_ratio)
                # 普通的單位偶爾有一兩幀被看成覺醒的：過半的畫面都這樣才算。
                evolved = track.evolved + int(unit.evolved)
                if kept.evolved != (2 * evolved > track.hits + 1):
                    kept = replace(kept, evolved=not kept.evolved)
                output.append(_Track(self._carry_id(kept, track.unit.track_id), box, 0, 1.0, _known_side(unit),
                                     track.hits + 1, badge=track.badge, badged=track.badged, healed=track.healed,
                                     evolved=evolved, start=track.start, sure=track.sure))
                continue
            # 看過牌的單位，死活由 follow() 看牌決定；血少也先留著，再出現時才不會被當成滿血的新單位。
            if not _holdable(track.unit, -1.0 if track.badged else self.hp_keep):
                continue
            missing = track.missing + 1
            if missing > (
                self.max_hold_frames if track.hits > 1 or (trust_ally and track.unit.side == "ally")
                else min(self.max_hold_unconfirmed, self.max_hold_frames)
            ):
                continue
            confidence = max(0.0, 1.0 - missing / float(self.max_hold_frames))
            output.append(_Track(track.unit, track.box, missing, confidence, hits=track.hits, badge=track.badge,
                                 badged=track.badged, followed=track.followed, lost=track.lost, disputed=track.disputed,
                                 healed=track.healed, evolved=track.evolved, start=track.start, sure=track.sure))
        self._tracks = output
        for unit_index, (unit, box) in enumerate(incoming):
            if unit_index not in used_units:
                self._add_new(unit, box, side_of_new)
        return self._publish()

    def _add_new(self, unit: UnitState, box: tuple[float, float, float, float], side_of_new) -> None:
        seen = _known_side(unit)
        if side_of_new is not None:
            resolved = side_of_new(unit)
            track_id = None
            if isinstance(resolved, tuple):
                side, track_id = resolved
            else:
                side = resolved
            if side in ("ally", "enemy") and side != unit.side:
                unit = replace(unit, side=side)
            if track_id is not None:
                unit = replace(unit, track_id=int(track_id))
        self._tracks.append(_Track(self._carry_id(unit, unit.track_id), box, 0, 1.0, seen, evolved=int(unit.evolved),
                                   start=(unit.x, unit.y)))

    def _carry_id(self, unit: UnitState, previous: int | None) -> UnitState:
        track_id = previous if previous is not None else unit.track_id
        if track_id is None:
            track_id = self._next_id
            self._next_id += 1
        elif int(track_id) >= self._next_id:
            self._next_id = int(track_id) + 1
        if unit.track_id == track_id:
            return unit
        return replace(unit, track_id=track_id)

    def forget(self, name: str, x: float, y: float) -> None:
        """我方在 (x, y) 附近的這種單位確定已經不在了，連記著的軌一起丟掉，免得又接上別人的牌。"""
        self._tracks = [
            track for track in self._tracks
            if track.unit.name != name or track.unit.side != "ally"
            or (track.unit.x - x) ** 2 + (track.unit.y - y) ** 2 > (2 * self.match_radius) ** 2
        ]

    def force_sides(self, sides: dict[int, str]) -> None:
        """敵我翻轉後，把黏住的 side 同步到下一幀。"""
        for track in self._tracks:
            tid = track.unit.track_id
            if tid in sides:
                track.unit = replace(track.unit, side=sides[tid])


def trust_badges(units, faint, badges, owners=()) -> tuple[list[UnitState], list[UnitState]]:
    """偵測器給的敵我和頭上的牌不同時，以牌為準：紅牌一定是敵方，藍牌一定是我方。

    混戰時頭上的牌可能是隔壁那隻的，所以要牌就在正上方、沒有同色的單位認領，
    而且上一幀不屬於別種單位，才改。``owners`` 是 UnitTracker.badge_owners。
    """
    both = [*units, *faint]
    pairs = []
    for index, unit in enumerate(both):
        if unit.category in _BADGELESS and unit.name != BRAWLER_READ_AS:
            continue
        for number, badge in enumerate(badges):
            same = badge.side == unit.side
            distance = _badge_gap(replace(unit, side=badge.side), badge)
            if distance is not None and (same or _right_above(unit, badge)):
                pairs.append((index >= len(units), not same, distance, index, number))
    done: set[int] = set()
    used: set[int] = set()
    for _faint, _other, _distance, index, number in sorted(pairs):
        if index in done or number in used:
            continue
        unit, badge = both[index], badges[number]
        # 偵測模型沒有硬漢哥布林這一類，走到這裡已經有名字的，是照顏色在自己的牢籠旁邊找到的。
        if badge.side != unit.side and unit.name == BRAWLER:
            continue
        if badge.side != unit.side and any(
            side == badge.side and name != unit.name and max(abs(x - badge.x), abs(y - badge.y)) <= SAME_BADGE_PX
            for side, name, x, y in owners
        ):
            continue
        done.add(index)
        used.add(number)
        if badge.side != unit.side:
            unit = replace(unit, side=badge.side)
        if unit.name == BRAWLER_READ_AS and _right_above(unit, badge):
            unit = replace(unit, name=BRAWLER, category="unit", air=False)
        both[index] = unit
    return both[: len(units)], both[len(units) :]


def _walked(track: _Track) -> bool:
    return track.start is not None and (
        max(abs(track.unit.x - track.start[0]), abs(track.unit.y - track.start[1])) >= WALKED_TILES
    )


def _right_above(unit: UnitState, badge) -> bool:
    left, top, width, _height = unit.bbox
    across, down = badge.x - (left + width / 2) * 720, badge.y - top * 1280
    return -32 <= across <= 8 and -20 <= down <= 6


def _badge_gap(unit: UnitState, badge) -> float | None:
    """這塊牌離單位頭上該有牌的地方多遠（像素）。敵我不同或太遠回 None。"""
    if unit.bbox is None or badge.side != unit.side or (unit.side == "ally" and unit.name == _ONE_HIT):
        return None
    left, top, width, height = unit.bbox
    width, height = width * 720, height * 1280
    across, down = badge.x - left * 720 - width / 2, badge.y - top * 1280
    if abs(across) > width / 2 + 18 or not -45 <= down <= height * 0.6:
        return None
    # 沒受傷時牌在正上方，受傷後血條接在右邊，整組往左移。
    return abs(across + 8) + abs(down + 8)


def _known_side(unit: UnitState) -> str | None:
    return unit.side if unit.side in ("ally", "enemy") else None


def _holdable(unit: UnitState, hp_keep: float) -> bool:
    if unit.hp_ratio is not None and float(unit.hp_ratio) <= hp_keep:
        return False
    # 線性校正會把畫面右緣放到 18 外面一點。還在場上的單位要留得住軌。
    return -2.0 <= float(unit.x) <= BOARD_W + 2.0 and -2.0 <= float(unit.y) <= BOARD_H + 2.0
