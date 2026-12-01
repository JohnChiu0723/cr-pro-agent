"""官方 1v1 聖水時鐘。

前 120 秒 1 倍，120 到 180 秒 2 倍，加時第 1 分鐘（對局第 4 分鐘）仍是 2 倍，
其後 3 倍。1 倍的週期是 2.8 秒 1 費，倍率直接除這個週期。
"""

from __future__ import annotations

BASE_PERIOD_S = 2.8
REGULATION_S = 180.0
DOUBLE_AT_S = 120.0
TRIPLE_AT_S = 240.0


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
