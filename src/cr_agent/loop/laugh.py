"""對戰中隨機發大笑的表情。只在不忙的時候發，出牌永遠優先。

表情要點兩下：先點左下角的對話泡泡，再點選單裡的大笑。選單開著時手牌的位置會換成文字按鈕，
所以從點開到關上：AI 先不出牌，辨識看的是點開前的畫面（聖水條和下一張牌照看現在的）。
畫面上沒找到大笑就不點第二下，避免點到別的東西。連續失敗就整場不再發，對戰照常。
訓練營和重播的同一個位置是「離開對戰」的叉叉，所以點第一下之前也要先認出對話泡泡。

還沒有大笑的樣板時改成錄影：整場只打開一次選單、存下畫面就關掉，用來做樣板。
"""

from __future__ import annotations

import random
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[3] / "assets" / "emotes"
FACE, BUBBLE = FOLDER / "laugh.png", FOLDER / "button.png"
# 對話泡泡按鈕的中心；最左邊的手牌從 x=162 開始。
BUTTON = (70, 1093)
# 樣板 button.png 的左上角在畫面上的位置。
BUTTON_LOOK_AT = (22, 1053)
# 1,321 張爬杯畫面有 99% 不到 1；訓練營的叉叉至少 117。
BUTTON_RMS_MAX = 10.0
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
# 選單關不掉時依序點這些地方：按鈕、河中間（不能放兵）、按鈕。還關不掉就放 AI 出牌，不能一直等。
CLOSE_TAPS = (BUTTON, (360, 541), BUTTON)
# 剛發完時泡泡按鈕可能還沒恢復原樣；文字按鈕消失這麼久就算關好了。
CLEAR_S = 0.25
# 錄影時選單打開後多等一下，讓它的動畫停下來。
RECORD_S = 0.4
# 聖水不到這麼多、我方半場又沒有敵人時才發：30 場實戰裡，這時 1 秒內會出牌的機會約 5%，隨便挑時間是 17%。
LOW_ELIXIR = 3.0
# 要連續平靜這麼久才算：爆炸蓋住敵人時，辨識會有一瞬間看不到牠們（g523 就在塔被打的時候發了一次）。
CALM_S = 1.0
OUR_HALF_Y = 17.0


def load_face(path: Path = FACE):
    """大笑圖案的樣板（RGB）。沒有檔案就回 None，這場不發。"""
    import cv2

    bgr = cv2.imread(str(path)) if path.is_file() else None
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@lru_cache(maxsize=1)
def _bubble():
    import cv2

    bgr = cv2.imread(str(BUBBLE))
    if bgr is None:
        raise FileNotFoundError(f"找不到對話泡泡的樣板：{BUBBLE}")
    return bgr[:, :, ::-1].astype(np.float32)


def button_shown(image) -> bool:
    look = _bubble()
    left, top = BUTTON_LOOK_AT
    patch = image[top:top + look.shape[0], left:left + look.shape[1], :3].astype(np.float32)
    return float(np.sqrt(((patch - look) ** 2).mean())) <= BUTTON_RMS_MAX


def words_shown(image) -> bool:
    left, top, right, bottom = WORDS
    return float((image[top:bottom:2, left:right:2, :3].min(axis=-1) > 225).mean()) >= WORDS_WHITE_MIN


def menu_gone(image) -> bool:
    return button_shown(image) and not words_shown(image)


def find_face(image, face) -> tuple[float, float] | None:
    import cv2

    left, top, right, bottom = FACES
    scores = cv2.matchTemplate(np.ascontiguousarray(image[top:bottom, left:right, :3]), face, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < FACE_SCORE_MIN:
        return None
    return left + x + face.shape[1] / 2, top + y + face.shape[0] / 2


def _write(folder: Path, shots) -> None:
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    for after, image in shots:
        cv2.imwrite(str(folder / f"menu_{after:06.3f}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def quiet(units, own_elixir: float) -> bool:
    return own_elixir < LOW_ELIXIR and not any(unit.side == "enemy" and unit.y < OUR_HALF_Y for unit in units)


class Laugh:
    def __init__(self, face, rng: random.Random | None = None, log=lambda text: print(text, flush=True),
                 record_to: Path | None = None) -> None:
        self.face = face  # None：只錄選單
        self.record_to = record_to
        self.rng = rng or random.Random()
        self.log = log
        self.reset()

    def reset(self) -> None:
        """新的一局，或離開對戰。"""
        self.sent = self.fails = 0
        self.off = False
        self._due: float | None = None
        self._calm_since: float | None = None
        self._stage = "idle"
        self._since = self._opened = 0.0
        self._before = None  # 最近一次點開選單前的畫面
        self._close_taps = 0
        self._clear_since: float | None = None  # 關選單時，從哪一刻起看不到文字按鈕
        self._shots: list[tuple[float, object]] = []

    @property
    def busy(self) -> bool:
        """選單可能開著：先不要出牌。"""
        return self._stage != "idle"

    def clear_view(self, image, now: float):
        """選單開著時，把被蓋住的地方換回點開前的畫面。"""
        if not self.busy and self._before is not None and self._close_taps < len(CLOSE_TAPS) and words_shown(image):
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
        if not calm:
            self._calm_since = None
        elif self._calm_since is None:
            self._calm_since = now
        if self._stage == "idle":
            if self.off or now < self._due or self._close_taps:
                return None
            if self._calm_since is None or now - self._calm_since < CALM_S or not button_shown(image):
                return None
            self._stage, self._since, self._opened, self._before = "opening", now, now, image.copy()
            return BUTTON
        waited = now - self._since
        if self.face is None:
            self._shots.append((now - self._opened, image.copy()))
        if self._stage == "opening" and self.face is None:
            if not words_shown(image):
                if waited < OPENS_BY_S:
                    return None
            elif waited < RECORD_S:
                return None
            self.off = True  # 整場只錄一次
            if menu_gone(image):
                self._save_shots()
                self._rest(now)
                return None
            self._stage = "closing"
        elif self._stage == "opening":
            spot = find_face(image, self.face)
            if spot is not None:
                self._stage, self._since = "closing", now
                self.sent += 1
                return spot
            if waited < OPENS_BY_S:
                return None
            self._failed("選單裡沒找到大笑" if words_shown(image) else "選單沒有打開")
            self._rest(now)
            if menu_gone(image):
                return None
            self._stage = "closing"
        elif self._closed(now, image):
            self.log(f"大笑：已發 {self.sent} 次，這次選單開了 {now - self._opened:.2f} 秒")
            self._close_taps = 0
            self._save_shots()
            self._rest(now)
            return None
        elif waited < CLOSES_BY_S:
            return None
        if self._close_taps < len(CLOSE_TAPS):
            self._since, self._close_taps = now, self._close_taps + 1
            return CLOSE_TAPS[self._close_taps - 1]
        self.off = True
        self._save_shots()
        self.log("大笑：選單關不掉，這場不再發")
        self._rest(now)
        return None

    def _closed(self, now: float, image) -> bool:
        if words_shown(image):
            self._clear_since = None
            return False
        if self._clear_since is None:
            self._clear_since = now
        return button_shown(image) or now - self._clear_since >= CLEAR_S

    def _save_shots(self) -> None:
        """在背景存檔，不耽誤下一次判斷。"""
        shots, self._shots = self._shots, []
        if shots and self.record_to is not None:
            self.log(f"大笑：選單畫面 {len(shots)} 張存到 {self.record_to}")
            threading.Thread(target=_write, args=(self.record_to, shots)).start()

    def _rest(self, now: float) -> None:
        self._due = now + self.rng.uniform(*GAP_S)
        self._stage = "idle"
        self._clear_since = None

    def _failed(self, why: str) -> None:
        self.fails += 1
        self.off = self.off or self.fails >= MAX_FAILS
        self.log(f"大笑：{why}，{'這場不再發' if self.off else '先跳過'}")

    def give_up(self, why: str) -> None:
        self.off = True
        self._stage = "idle"
        self.log(f"大笑：{why}，這場不再發")
