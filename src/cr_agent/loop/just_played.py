"""剛打出去的牌：畫面還沒跟上、偵測器還沒認到之前，先照遊戲規則算好。

模擬裡一出牌就扣聖水、清空那一格，1 秒後落地時立刻看得到兵，模型是照那樣學的。實機上：
- 聖水和手牌晚一點才變，聖水條還會閃白。照舊畫面看，模型會以為還有錢，馬上再出一張付不起的牌。
- 落地後要站著部署 1 秒，部署時鐘蓋住身體。3 秒後瓦基麗只有 2 成看得到，哥布林牢籠有一半一直沒被認出來。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot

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


@dataclass
class _Placed:
    at: float
    card: CardSlot
    units: tuple[UnitState, ...]
    taken: bool = False  # 遊戲收下這張牌了
    look: object = None
    alike_at: float = 0.0


class JustPlayed:
    def __init__(self) -> None:
        self._left: float | None = None  # 推算的聖水；None 代表畫面已經可信
        self._at = 0.0
        self._slots: dict[int, tuple[str, float]] = {}
        self._placed: list[_Placed] = []

    def clear(self) -> None:
        self._left = None
        self._slots.clear()
        self._placed.clear()

    def note(self, now: float, card: CardSlot, elixir: float, units: tuple[UnitState, ...] = ()) -> None:
        """牌在 now 放下。elixir 是放下那一刻、還沒扣的聖水，units 是落地時會站在場上的單位。"""
        self._left, self._at = max(0.0, elixir - card.cost), now
        if card.name:
            self._slots[card.index] = (card.name, now)
        if units:
            self._placed.append(_Placed(now, card, units))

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
        kept = []
        for play in self._placed:
            there = next((card.name for card in hand if card.index == play.card.index), None)
            play.taken = play.taken or caught_up or there not in (None, play.card.name)
            if play.taken or now <= play.at + SHOWS_BY_S:
                kept.append(play)
        self._placed = kept

    def landed(self, now: float) -> list[UnitState]:
        """已經落地、還站在落點上的單位。"""
        return [
            unit for play in self._placed if play.taken and LANDS_S <= now - play.at <= WALKS_S for unit in play.units
        ]

    def unseen(self, now: float, seen: tuple[UnitState, ...], image=None, to_screen=None) -> tuple[UnitState, ...]:
        """seen 裡還沒有的自己的單位。"""
        added: list[UnitState] = []
        kept = []
        for play in self._placed:
            age = now - play.at
            building = play.units[0].category == "building"
            if building and play.taken and age >= LOOK_AFTER_S and image is not None and to_screen is not None:
                self._look(now, play, image, to_screen)
            standing = age <= (ALONE_S if len(play.units) == 1 and not building else WALKS_S) or (building and play.look is not None and now - play.alike_at <= BUILDING_GONE_S)
            if not standing:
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
