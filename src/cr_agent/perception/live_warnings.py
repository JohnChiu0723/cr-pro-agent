"""Track continuous live capture and screen conditions using caller-supplied monotonic time."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _WarningStreak:
    seconds: float
    message: str
    since: float | None = None
    warned: bool = False

    def observe(self, now: float, active: bool) -> None:
        if not active:
            self.since = None
            self.warned = False
            return
        if self.since is None:
            self.since = now
        if not self.warned and now - self.since >= self.seconds:
            print(self.message, flush=True)
            self.warned = True


class LiveWarnings:
    def __init__(self, *, blank_seconds: float = 3.0, non_battle_seconds: float = 20.0):
        self._blank = _WarningStreak(
            blank_seconds, "警告：擷取畫面持續全黑或接近單色，請確認模擬器畫面是否正常。"
        )
        self._non_battle = _WarningStreak(
            non_battle_seconds, "目前沒有偵測到對戰畫面，請進入訓練營或好友對戰"
        )

    def observe_capture(
        self, now: float, image: np.ndarray | None = None, *, rejected_black: bool = False
    ) -> None:
        """Count returned nearly uniform RGB frames and rejected black frames as one streak."""
        blank = rejected_black
        if not blank and image is not None and image.size:
            _, stddev = cv2.meanStdDev(image)
            blank = stddev.max() < 2
        self._blank.observe(now, blank)

    def observe_screen(self, now: float, screen: str | None) -> None:
        """Treat a missing screen classification as a break in the non-battle streak."""
        self._non_battle.observe(now, screen == "non_battle")
