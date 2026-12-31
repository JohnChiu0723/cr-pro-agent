"""沒指定 --deck 時，從亮著的手牌認出這副牌的 8 張，再用同一局的實機裁片比對。

灰階（聖水不足）的卡面最容易認錯，所以只有亮著的牌能投票。每張牌第一次穩定出現時
就把裁片留作模板；湊滿 8 張後改用 LiveCardClassifier，灰階也能照模板認。

看過 8 張要等 25 到 75 秒，但模型訓練時一開局就知道自己的整副牌。所以先當作和上次同一副，
穩定看到牌組外的卡才推翻。這段時間灰的牌也照上次那副比對；通用分類器認不出灰的英雄火槍手。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from cr_agent.perception.hp_reader import as_rgb_array
from cr_agent.perception.hud_reader import CardClassifier, LiveCardClassifier, is_ready
from cr_agent.state.tables import resolve_card_name

LIVE_FOLDER = Path(__file__).resolve().parents[3] / "assets" / "live_cards"
# 22 場實機原圖：亮著的牌組內卡面 99.5% 高於 0.70；116 張牌組外卡圖最高 0.593。
SURE_SCORE = 0.65
# 約半秒的穩定讀數才算看過一張牌；零星誤讀在 16,093 格裡只有個位數。
VOTES = 8
# 停著不動的牌，兩次裁片的灰階平均差不到 1；滑動中的差十幾以上。
STILL_DIFF = 5.0
# 鎖定後，牌組外的卡要累積更多證據才推翻，避免一段誤讀就重學。
RELEARN_VOTES = 24


class AutoDeckClassifier(CardClassifier):
    def __init__(self, fallback: CardClassifier, folder: str | Path = LIVE_FOLDER,
                 last_deck: Iterable[str] = ()) -> None:
        self.fallback = fallback
        names = sorted(path.stem for path in Path(folder).glob("*.png"))
        self.known = LiveCardClassifier(names, CardClassifier(), folder)
        # 大廳和配對畫面沒有手牌，照樣學會湊出 8 張假的牌。由主迴圈在戰鬥外關掉。
        self.learning = True
        self.deck: tuple[str, ...] = tuple(sorted(last_deck))
        self._locked: LiveCardClassifier | None = None
        self._assumed = LiveCardClassifier(self.deck, CardClassifier(), folder)
        self._votes: Counter[str] = Counter()
        self._outsiders: Counter[str] = Counter()
        self._crops: dict[str, object] = {}
        self._last: dict[str, object] = {}

    def identify(self, image) -> str | None:
        if self._locked is None:
            name = self._read(image)
            if self.learning and name is not None and is_ready(image):
                self._learn(name, image)
            return name
        scores = self._locked.scores(image)
        best = max(scores, key=scores.get, default=None)
        if best is not None and scores[best] >= SURE_SCORE:
            return best
        if is_ready(image):
            name = self._read(image)
            if self.learning and name is not None and name not in self.deck:
                self._outsiders[name] += 1
                if self._outsiders[name] >= RELEARN_VOTES:
                    self._forget()
                return name
        return self._locked.identify(image)

    def shows_evolution(self, image, name: str) -> bool | None:
        return self.known.shows_evolution(image, name)

    def _read(self, image) -> str | None:
        scores = self.known.scores(image)
        best = max(scores, key=scores.get, default=None)
        if best is not None and scores[best] >= SURE_SCORE:
            return best
        # 8 張都有模板才用；看到牌組外的卡之後 deck 會清空，就回到通用分類器。
        if self._locked is None and self.deck and len(self._assumed.templates) == 8 and not is_ready(image):
            return self._assumed.identify(image)
        name = self.fallback.identify(image)
        if name in (None, "unknown", "empty"):
            return None
        return resolve_card_name(name)

    def _learn(self, name: str, image) -> None:
        # 發牌時牌還在滑進來。拿那時的裁片當模板，同一張牌停好之後整場都會認不出來。
        rgb = as_rgb_array(image)
        before, self._last[name] = self._last.get(name), LiveCardClassifier.template(rgb)
        if before is not None and not _same_spot(before, self._last[name]):
            self._votes[name] = 0
        self._votes[name] += 1
        if self._votes[name] == VOTES:
            self._crops[name] = as_rgb_array(image).copy()
            if name not in self.deck:
                self.deck = ()
        if len(self._crops) < 8:
            return
        self.deck = tuple(sorted(self._crops))
        self._locked = LiveCardClassifier((), CardClassifier())
        for card, crop in self._crops.items():
            # 有手工確認過的實機模板就優先用它。
            template = self.known.templates.get(card)
            self._locked.templates[card] = [LiveCardClassifier.template(crop)] if template is None else template

    def _forget(self) -> None:
        self.deck = ()
        self._locked = None
        self._votes.clear()
        self._outsiders.clear()
        self._crops.clear()
        self._last.clear()


def _same_spot(before, now) -> bool:
    import numpy as np

    return float(np.abs(before.astype(np.int16) - now.astype(np.int16)).mean()) <= STILL_DIFF
