"""官方 1v1 聖水時鐘。

前 120 秒 1 倍，120 到 180 秒 2 倍，加時第 1 分鐘（對局第 4 分鐘）仍是 2 倍，
其後 3 倍。1 倍的週期是 2.8 秒 1 費，倍率直接除這個週期。
"""

from __future__ import annotations

BASE_PERIOD_S = 2.8
REGULATION_S = 180.0
DOUBLE_AT_S = 120.0
TRIPLE_AT_S = 240.0
# 含延長賽的完整時間軸。上游 NATIVE_GAMEPLAY_END_TICK = 6000（20 Hz）。
GAMEPLAY_END_S = 300.0
# 遊戲的計時和聖水在開場動畫時就開始跑，畫面看得出是對戰時已經過了約 4 秒。
# 14 場實戰：第一幀自己已有 7 滴多（開局 6 滴），畫面倒數和 2 倍聖水也都早 4 秒左右。
INTRO_S = 4.0
STARTING_ELIXIR = 6.0


class MatchClock:
    """把單調時鐘換成對局時間：本局第一個 battle 幀為 INTRO_S。

    離開 battle 超過 gap_s，或已看到勝負，之後再進 battle 才算新局；
    較短的中斷視為同一局的誤判，時間照走。
    """

    def __init__(self, gap_s: float = 5.0) -> None:
        self.gap_s = float(gap_s)
        self.origin: float | None = None
        self._left_at: float | None = None
        self._over = False

    def enter_battle(self, now: float) -> bool:
        """這一幀是 battle。回傳是否為新局的第一幀。"""
        fresh = (
            self.origin is None
            or self._over
            or (self._left_at is not None and now - self._left_at > self.gap_s)
        )
        if fresh:
            self.origin = now - INTRO_S
            self._over = False
        self._left_at = None
        return fresh

    def leave_battle(self, now: float) -> None:
        """確認不在 battle。從第一幀起算，擷取卡頓本身不算離開。"""
        if self._left_at is None:
            self._left_at = now

    def finish(self) -> None:
        self._over = True

    def elapsed(self, now: float) -> float:
        return 0.0 if self.origin is None else max(0.0, now - self.origin)


def is_overtime(elapsed_s: float) -> bool:
    return elapsed_s >= REGULATION_S


def multiplier(elapsed_s: float) -> int:
    """對局經過秒數 → 1、2 或 3。經過時間從開局算，不含倒數。"""
    if elapsed_s < 0:
        raise ValueError("經過時間不能是負的")
    if elapsed_s < DOUBLE_AT_S:
        return 1
    if elapsed_s < REGULATION_S:
        return 2
    if elapsed_s < TRIPLE_AT_S:
        return 2
    return 3


def elixir_per_second(mult: int) -> float:
    if mult not in (1, 2, 3):
        raise ValueError("倍率只能是 1、2 或 3")
    return mult / BASE_PERIOD_S


def seconds_per_elixir(mult: int) -> float:
    return BASE_PERIOD_S / mult


def elapsed_from_timer(
    time_left_s: float,
    overtime: bool,
    *,
    regulation_s: float = REGULATION_S,
    overtime_length_s: float = 120.0,
) -> float:
    """把畫面上的倒數換算成開局後的經過秒數。

    加時若從 2:00 倒數，overtime_length_s 用 120：剩 60 秒時進入 3 倍。
    若這一版客戶端的加時只顯示 60 秒，改成 60，否則 3 倍會對錯分鐘。
    """
    if time_left_s < 0:
        raise ValueError("剩餘時間不能是負的")
    if not overtime:
        return regulation_s - time_left_s
    return regulation_s + (overtime_length_s - time_left_s)
