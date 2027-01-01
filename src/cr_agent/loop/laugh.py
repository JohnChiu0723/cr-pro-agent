"""對戰中隨機發大笑的表情。只在不忙的時候發，出牌永遠優先。

表情要點兩下：先點左下角的對話泡泡，再點選單裡的大笑。選單開著時手牌的位置會換成文字按鈕，
所以從點開到關上：AI 先不出牌，辨識看的是點開前的畫面（聖水條和下一張牌照看現在的）。
畫面上沒找到大笑就不點第二下，避免點到別的東西。連續失敗就整場不再發，對戰照常。
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

FACE = Path(__file__).resolve().parents[3] / "assets" / "emotes" / "laugh.png"
# 對話泡泡按鈕的中心；最左邊的手牌從 x=162 開始。
BUTTON = (70, 1093)
# 大笑只會出現在手牌上方的這一塊（左、上、右、下）。
FACES = (100, 740, 715, 1045)
FACE_SCORE_MIN = 0.80
# 選單打開時，手牌這一塊會變成六個白底的文字按鈕。
WORDS = (150, 1075, 712, 1210)
# 5,103 張爬杯畫面的手牌最多 0.23，六個文字按鈕約 0.55。
WORDS_WHITE_MIN = 0.40
# 選單會蓋到的地方。左下角的下一張牌和最下面的聖水條不在裡面。
COVERED = ((0, 740, 720, 1060), (125, 1060, 720, 1216))

FIRST_S, GAP_S = (10.0, 50.0), (20.0, 60.0)
OPENS_BY_S, CLOSES_BY_S = 1.2, 1.2
MAX_FAILS = 2
# 選單關不掉時最多再按幾次按鈕。還關不掉就放 AI 出牌，不能一直等。
MAX_CLOSE_TAPS = 3
# 聖水不到這麼多、我方半場又沒有敵人時才發：30 場實戰裡，這時 1 秒內會出牌的機會約 5%，隨便挑時間是 17%。
LOW_ELIXIR = 3.0
OUR_HALF_Y = 17.0


def load_face(path: Path = FACE):
    """大笑圖案的樣板（RGB）。沒有檔案就回 None，這場不發。"""
    import cv2

    bgr = cv2.imread(str(path)) if path.is_file() else None
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def words_shown(image) -> bool:
    left, top, right, bottom = WORDS
    return float((image[top:bottom:2, left:right:2, :3].min(axis=-1) > 225).mean()) >= WORDS_WHITE_MIN


def find_face(image, face) -> tuple[float, float] | None:
    import cv2

    left, top, right, bottom = FACES
    scores = cv2.matchTemplate(np.ascontiguousarray(image[top:bottom, left:right, :3]), face, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < FACE_SCORE_MIN:
        return None
    return left + x + face.shape[1] / 2, top + y + face.shape[0] / 2


def quiet(units, own_elixir: float) -> bool:
    return own_elixir < LOW_ELIXIR and not any(unit.side == "enemy" and unit.y < OUR_HALF_Y for unit in units)


class Laugh:
    def __init__(self, face, rng: random.Random | None = None, log=lambda text: print(text, flush=True)) -> None:
        self.face = face
        self.rng = rng or random.Random()
        self.log = log
        self.reset()

    def reset(self) -> None:
        """新的一局，或離開對戰。"""
        self.sent = self.fails = 0
        self.off = False
        self._due: float | None = None
        self._stage = "idle"
        self._since = self._opened = 0.0
        self._before = None  # 最近一次點開選單前的畫面
        self._close_taps = 0

    @property
    def busy(self) -> bool:
        """選單可能開著：先不要出牌。"""
        return self._stage != "idle"

    def clear_view(self, image, now: float):
        """選單開著時，把被蓋住的地方換回點開前的畫面。"""
        if not self.busy and self._before is not None and self._close_taps < MAX_CLOSE_TAPS and words_shown(image):
            # 以為已經關了，或太晚才打開：照樣先不出牌，馬上去關。
            self._stage, self._since = "closing", now - CLOSES_BY_S
        if not self.busy or self._before is None or self._before.shape != image.shape:
            return image
        image = image.copy()
        for left, top, right, bottom in COVERED:
            image[top:bottom, left:right] = self._before[top:bottom, left:right]
        return image

    def next_tap(self, now: float, image, calm: bool) -> tuple[float, float] | None:
        """這一刻要點哪裡；不用點就回 None。image 是真正的畫面，不是 clear_view 換過的。"""
        if self._due is None:
            self._due = now + self.rng.uniform(*FIRST_S)
        if self._stage == "idle":
            if self.off or now < self._due or not calm or self._close_taps or words_shown(image):
                return None
            self._stage, self._since, self._opened, self._before = "opening", now, now, image.copy()
            return BUTTON
        waited = now - self._since
        if self._stage == "opening":
            spot = find_face(image, self.face)
            if spot is not None:
                self._stage, self._since = "closing", now
                self.sent += 1
                return spot
            if waited < OPENS_BY_S:
                return None
            self._failed("選單裡沒找到大笑" if words_shown(image) else "選單沒有打開")
            self._rest(now)
            if not words_shown(image):
                return None
            self._stage = "closing"
        elif not words_shown(image):
            self.log(f"大笑：已發 {self.sent} 次，這次選單開了 {now - self._opened:.2f} 秒")
            self._close_taps = 0
            self._rest(now)
            return None
        elif waited < CLOSES_BY_S:
            return None
        if self._close_taps < MAX_CLOSE_TAPS:
            self._since, self._close_taps = now, self._close_taps + 1
            return BUTTON
        self.off = True
        self.log("大笑：選單關不掉，這場不再發")
        self._rest(now)
        return None

    def _rest(self, now: float) -> None:
        self._due = now + self.rng.uniform(*GAP_S)
        self._stage = "idle"

    def _failed(self, why: str) -> None:
        self.fails += 1
        self.off = self.off or self.fails >= MAX_FAILS
        self.log(f"大笑：{why}，{'這場不再發' if self.off else '先跳過'}")

    def give_up(self, why: str) -> None:
        self.off = True
        self._stage = "idle"
        self.log(f"大笑：{why}，這場不再發")
