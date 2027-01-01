"""剛打出去的牌：畫面還沒跟上、偵測器還沒認到之前，先照遊戲規則算好。

模擬裡一出牌就扣聖水、清空那一格，1 秒後落地時立刻看得到兵，模型是照那樣學的。實機上：
- 聖水和手牌晚一點才變，聖水條還會閃白。照舊畫面看，模型會以為還有錢，馬上再出一張付不起的牌。
- 落地後要站著部署 1 秒，部署時鐘蓋住身體。3 秒後瓦基麗只有 2 成看得到，哥布林牢籠有一半一直沒被認出來。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import floor, hypot

from cr_agent.perception.detector import Detection
from cr_agent.perception.spell_flight import own_flight
from cr_agent.state.schemas import CardSlot, UnitState

# 牌放下後 0.3 秒內，畫面都已經扣好。超過這麼久還對不上，代表遊戲沒收這張牌，改信畫面。
SHOWS_BY_S = 0.8
# 讀數和推算差這麼少，就是畫面已經更新了。
SAME_ELIXIR = 0.5
# 牌放下 1 秒後落地，再過 1 秒才開始走。
LANDS_S, WALKS_S = 1.0, 2.0
# 單隻的牌剛開始走時偵測器常漏看一小段。64 場實戰裡，放下 2 到 3.5 秒間看不到的幾乎都還活著；
# 成群的小兵有一半是真的死了，不多留；建築另外看樣子，也不多留。
ALONE_S = 3.5
# 開始走之後，最快的單位每秒走這麼多格。
FASTEST = 2.0
# 離落點這麼近的同名單位，就是這張牌（格）。
SAME_SPOT = 2.0
# 建築不會動：記下部署時上半部的樣子，之後同一處還是那樣，就代表還在。
# 12 場實測，還在時相似度 0.7 以上，拆掉後 0.5 以下。
LOOK_BOX = (-34, -70, 34, -16)
LOOK_SLACK = 6
SAME_LOOK = 0.6
LOOK_AFTER_S = 1.3
BUILDING_GONE_S = 1.0
# 我方建築一落地頭上就有藍色等級牌，而且不會動，比外觀可靠：偵測模型認不出角落的牢籠，
# 還立著的畫面只有 15% 看得到。值是（牌離占地中心, 偵測框大小），像素，量自 134 個牢籠；
# 牌換算回格子，中位誤差 1 像素，最多 4.5。
BUILT = {"goblin_cage": ((-18.6, -70.6), (81, 96))}
FRONT_PX = 32
BADGE_FROM_S = 0.7
# 自己放下的進化單位，這段時間內在落點附近新出現的同名單位就是它；最久在場這麼多秒。
EVOLVED_BY_S, EVOLVED_LASTS_S = 4.0, 60.0
ON_GRID_PX, SAME_BADGE_PX = 5.0, 6.0
# 牌偶爾被別的牌名或特效遮住；看過這麼多次才算確定是它的牌。
BADGE_HIDDEN_S, BADGE_GONE_S, SURE_BADGES = 0.65, 1.5, 3


@dataclass
class _Placed:
    at: float
    card: CardSlot
    units: tuple[UnitState, ...]
    taken: bool = False  # 遊戲收下這張牌了
    look: object = None
    alike_at: float = 0.0
    broken: bool = False
    badge: tuple[float, float] | None = None
    badge_at: float = 0.0
    badges: int = 0


@dataclass
class _Evolved:
    at: float
    units: tuple[UnitState, ...]
    tracks: set[int]
    others: set[int]  # 出牌前就在場的單位，不是這張牌
    later: list[UnitState] = field(default_factory=list)  # 之後又放的同名牌，落點在這些地方

    def owns(self, now: float, unit: UnitState) -> bool:
        mine = self.units[0]
        if unit.side != "ally" or unit.name != mine.name:
            return False
        if unit.track_id is not None and unit.track_id in self.tracks:
            return True
        if unit.track_id is not None and unit.track_id in self.others:
            return False
        if mine.category != "building" and now - self.at > EVOLVED_BY_S:
            return False
        near = min(hypot(unit.x - spot.x, unit.y - spot.y) for spot in self.units)
        if near > SAME_SPOT or any(hypot(unit.x - spot.x, unit.y - spot.y) <= near for spot in self.later):
            return False
        if unit.track_id is not None:
            self.tracks.add(unit.track_id)
        return True


@dataclass
class _Cast:
    at: float
    card: CardSlot
    x: float
    y: float
    track_id: int
    taken: bool = False


# 最慢的火箭飛到最遠要 4.7 秒。
FLIGHT_OVER_S = 6.0


class JustPlayed:
    def __init__(self) -> None:
        self._left: float | None = None  # 推算的聖水；None 代表畫面已經可信
        self._at = 0.0
        self._slots: dict[int, tuple[str, float]] = {}
        self._placed: list[_Placed] = []
        self._buildings: list[_Placed] = []
        self._casts: list[_Cast] = []
        self._evolved: list[_Evolved] = []
        self._present: set[int] = set()  # 上一張畫面在場的單位編號
        self._next_cast = -1_000_000  # 不會和偵測到的法術撞號

    @property
    def settled(self) -> bool:
        """剛出的牌，畫面都已經扣好聖水、換好手牌。"""
        return self._left is None and not self._slots

    def clear(self) -> None:
        self._left = None
        self._slots.clear()
        self._placed.clear()
        self._buildings.clear()
        self._casts.clear()
        self._evolved.clear()
        self._present.clear()

    def note(self, now: float, card: CardSlot, elixir: float, units: tuple[UnitState, ...] = ()) -> None:
        """牌在 now 放下。elixir 是放下那一刻、還沒扣的聖水，units 是落地時會站在場上的單位。"""
        self._left, self._at = max(0.0, elixir - card.cost), now
        if card.name:
            self._slots[card.index] = (card.name, now)
        if units:
            # 又放了同名的牌：新出現的離誰的落點近就是誰的。追蹤器會把消失的編號給新的那張，
            # 所以現在看不到的編號不再算數。
            for play in self._evolved:
                if play.units[0].name == units[0].name:
                    play.tracks &= self._present
                    play.later += units
        if units and card.evolution_ready:
            units = tuple(replace(unit, evolved=True) for unit in units)
            self._evolved.append(_Evolved(now, units, set(), set(self._present)))
        if units:
            self._placed.append(_Placed(now, card, units))
            if units[0].category == "building":
                self._buildings = [play for play in self._buildings if now - play.at < 60.0] + [self._placed[-1]]

    def mark_evolved(self, now: float, units: tuple[UnitState, ...]) -> tuple[UnitState, ...]:
        """偵測器分不出普通版和進化版；自己放下的進化版在這裡標上。"""
        self._present = {unit.track_id for unit in units if unit.track_id is not None}
        self._evolved = [play for play in self._evolved if now - play.at <= EVOLVED_LASTS_S]
        if not self._evolved:
            return units
        return tuple(
            replace(unit, evolved=True) if any(play.owns(now, unit) for play in self._evolved) else unit
            for unit in units)

    def spend(self, now: float, cost: float, elixir: float) -> None:
        """在 now 按了技能。畫面扣聖水之前，先照扣過的算。"""
        self._left, self._at = max(0.0, elixir - cost), now

    def cast(self, now: float, card: CardSlot, x: float, y: float) -> None:
        """這張法術在 now 放下，打向 (x, y)。"""
        self._casts.append(_Cast(now, card, x, y, self._next_cast))
        self._next_cast -= 1

    def flying(self, now: float) -> tuple[UnitState, ...]:
        """自己還在飛、還在滾的法術。位置照遊戲規則算，不靠偵測器。"""
        found = (own_flight(c.card.name, c.x, c.y, now - c.at, c.track_id) for c in self._casts if c.taken)
        return tuple(unit for unit in found if unit is not None)

    def correct(
        self, now: float, elixir: float, hand: tuple[CardSlot, ...], regen_per_s: float
    ) -> tuple[float, tuple[CardSlot, ...]]:
        """回傳扣過的聖水和手牌。畫面跟上之後原樣回傳。"""
        caught_up = False
        if self._left is not None:
            expected = min(10.0, self._left + regen_per_s * max(0.0, now - self._at))
            caught_up = abs(elixir - expected) <= SAME_ELIXIR
            if caught_up or now > self._at + SHOWS_BY_S:
                self._left = None
        self._settle(now, hand, caught_up)
        if self._left is not None:
            elixir = expected
            hand = tuple(replace(card, ready=False) if card.ready and card.cost > elixir else card for card in hand)
        shown = []
        for card in hand:
            name, at = self._slots.get(card.index, (None, 0.0))
            if name is not None and (now > at + SHOWS_BY_S or card.name != name):
                del self._slots[card.index]
            elif name is not None:
                card = CardSlot(card.index, None, 0, False)
            shown.append(card)
        return elixir, tuple(shown)

    def _settle(self, now: float, hand: tuple[CardSlot, ...], caught_up: bool) -> None:
        """聖水扣了，或那一格換成別張牌，才算遊戲收下。沒收的牌不會有兵。"""
        self._placed = self._accepted(self._placed, now, hand, caught_up)
        self._casts = [c for c in self._accepted(self._casts, now, hand, caught_up) if now - c.at <= FLIGHT_OVER_S]

    @staticmethod
    def _accepted(plays: list, now: float, hand: tuple[CardSlot, ...], caught_up: bool) -> list:
        kept = []
        for play in plays:
            there = next((card.name for card in hand if card.index == play.card.index), None)
            play.taken = play.taken or caught_up or there not in (None, play.card.name)
            if play.taken or now <= play.at + SHOWS_BY_S:
                kept.append(play)
        return kept

    def landed(self, now: float) -> list[UnitState]:
        """已經落地、還站在落點上的單位。"""
        return [
            unit for play in self._placed if play.taken and LANDS_S <= now - play.at <= WALKS_S for unit in play.units
        ]

    def built(self, now: float, name: str, lasts_s: float) -> list[UnitState]:
        """這段時間內蓋過的這種建築，不管現在還在不在。"""
        return [
            play.units[0] for play in self._buildings
            if play.taken and play.units[0].name == name and LANDS_S <= now - play.at <= lasts_s
        ]

    def broke(self, name: str, x: float, y: float) -> None:
        """這種建築在 (x, y) 附近的那一棟已經被打破。"""
        for play in self._buildings:
            unit = play.units[0]
            if unit.name == name and hypot(unit.x - x, unit.y - y) <= SAME_SPOT:
                play.broken = True

    def check_badges(self, now: float, badges, calibration) -> None:
        """用等級牌確認自己的建築在哪裡、還在不在。落點被塔或河道擋住時，遊戲會把建築移開 1 格。"""
        free = [badge for badge in badges if badge.side == "ally"]
        for play in reversed(self._buildings):
            unit = play.units[0]
            if unit.name not in BUILT or not play.taken or play.broken or now - play.at < BADGE_FROM_S:
                continue
            (dx, dy), _ = BUILT[unit.name]
            found = []
            for badge in free:
                if play.badge is not None:
                    off = max(abs(badge.x - play.badge[0]), abs(badge.y - play.badge[1]))
                    if off <= SAME_BADGE_PX:
                        found.append((off, badge, unit))
                    continue
                x, y = calibration.screen_to_arena(badge.x - dx, badge.y - dy)
                x, y = floor(x) + 0.5, floor(y) + 0.5
                px, py = calibration.arena_to_screen(x, y)
                if (max(abs(x - unit.x), abs(y - unit.y)) <= 1.01
                        and max(abs(px + dx - badge.x), abs(py + dy - badge.y)) <= ON_GRID_PX):
                    found.append((hypot(x - unit.x, y - unit.y), badge, replace(unit, x=x, y=y)))
            if found:
                _off, badge, unit = min(found, key=lambda item: item[0])
                free.remove(badge)
                play.units, play.badge_at, play.badges = (unit,), now, play.badges + 1
                play.badge = play.badge or (badge.x, badge.y)
            elif play.badge is not None and now - play.badge_at > BADGE_GONE_S:
                play.broken = play.badges >= SURE_BADGES
                play.badge, play.badges = None, 0

    def standing(self, now: float, calibration, hidden_s: float = BADGE_HIDDEN_S) -> list[Detection]:
        """牌還在的自己的建築，寫成偵測結果。hidden_s 是牌看不到多久以內還算在。"""
        found = []
        for play in self._buildings:
            if play.badge is None or play.broken or now - play.badge_at > hidden_s:
                continue
            unit = play.units[0]
            px, py = calibration.arena_to_screen(unit.x, unit.y)
            width, height = BUILT[unit.name][1]
            foot = py + FRONT_PX
            found.append(Detection(
                name=unit.name, category="unit", side="ally", confidence=0.6, foot_x_norm=px / 720, foot_y_norm=foot / 1280,
                bbox=((px - width / 2) / 720, (foot - height) / 1280, width / 720, height / 1280),
            ))
        return found

    def unseen(self, now: float, seen: tuple[UnitState, ...], image=None, to_screen=None) -> tuple[UnitState, ...]:
        """seen 裡還沒有的自己的單位。"""
        added: list[UnitState] = []
        kept = []
        for play in self._placed:
            age = now - play.at
            if play.broken:
                continue
            building = play.units[0].category == "building"
            if play.badge is not None:
                # 看得到牌的建築由 standing() 補進偵測結果，這裡只在牌被遮住時看樣子。
                if image is not None and to_screen is not None:
                    if now == play.badge_at:
                        play.look = None
                    self._look(now, play, image, to_screen)
                standing = now - max(play.badge_at, play.alike_at) <= BADGE_HIDDEN_S
            else:
                if building and play.taken and age >= LOOK_AFTER_S and image is not None and to_screen is not None:
                    self._look(now, play, image, to_screen)
                standing = age <= (ALONE_S if len(play.units) == 1 and not building else WALKS_S) or (
                    building and play.look is not None and now - play.alike_at <= BUILDING_GONE_S)
            if not standing:
                if play.badge is not None:
                    kept.append(play)
                continue
            kept.append(play)
            if not play.taken or age < LANDS_S:
                continue
            missing = list(play.units)
            reach = SAME_SPOT + FASTEST * max(0.0, age - WALKS_S)
            for unit in seen:
                if missing and unit.side == "ally" and unit.name == missing[0].name:
                    nearest = min(missing, key=lambda other: hypot(other.x - unit.x, other.y - unit.y))
                    if hypot(nearest.x - unit.x, nearest.y - unit.y) <= reach:
                        missing.remove(nearest)
                        if len(play.units) == 1 and not building:
                            play.units = (replace(nearest, x=unit.x, y=unit.y),)
            added += missing
        self._placed = kept
        return tuple(added)

    @staticmethod
    def _look(now: float, play: _Placed, image, to_screen) -> None:
        import cv2

        px, py = (int(round(value)) for value in to_screen(play.units[0].x, play.units[0].y))
        x0, y0, x1, y1 = LOOK_BOX
        slack = LOOK_SLACK if play.look is not None else 0
        left, top = px + x0 - slack, py + y0 - slack
        patch = image[max(0, top):py + y1 + slack, max(0, left):px + x1 + slack]
        if left < 0 or top < 0 or patch.shape[:2] != (y1 - y0 + 2 * slack, x1 - x0 + 2 * slack):
            return
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        if play.look is None:
            play.look, play.alike_at = gray, now
        elif float(cv2.matchTemplate(gray, play.look, cv2.TM_CCOEFF_NORMED).max()) >= SAME_LOOK:
            play.alike_at = now
