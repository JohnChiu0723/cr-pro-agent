"""Read the level printed on the crown badge beside each princess tower."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# Search windows in the 720x1280 battle picture: the badge moves a few pixels between arenas.
WINDOWS = {
    "enemy_left": (112, 145, 156, 226), "enemy_right": (489, 145, 533, 226),
    "ally_left": (112, 772, 156, 826), "ally_right": (489, 772, 533, 826),
}
FOLDER = Path(__file__).resolve().parents[3] / "assets/tower_levels"
SURE, AHEAD = .86, .06


@lru_cache(maxsize=1)
def _digits(folder: Path = FOLDER) -> dict[int, np.ndarray]:
    return {int(p.stem): cv2.imread(str(p))[:, :, ::-1].copy() for p in sorted(folder.glob("*.png"))}


def read_level(image: np.ndarray, window) -> int | None:
    """The badge's level in an RGB picture, or None when it is covered, gone or a digit without a picture."""
    x0, y0, x1, y1 = window
    area = np.ascontiguousarray(image[y0:y1, x0:x1, :3])
    scores = sorted(((float(cv2.matchTemplate(area, digit, cv2.TM_CCOEFF_NORMED).max()), level)
                     for level, digit in _digits().items()), reverse=True)
    if not scores or scores[0][0] < SURE or (len(scores) > 1 and scores[0][0] - scores[1][0] < AHEAD):
        return None
    return scores[0][1]


class TowerLevels:
    """Both sides' princess tower level in one battle. Levels do not change, so a few equal readings settle it."""

    def __init__(self, needed: int = 4):
        self.needed = needed
        self.votes = {"ally": Counter(), "enemy": Counter()}

    def update(self, image: np.ndarray) -> tuple[int | None, int | None]:
        """Own and enemy level, each None until it is settled."""
        if image.shape[:2] == (1280, 720):
            for name, window in WINDOWS.items():
                side = name.split("_")[0]
                if self._settled(side) is None and (level := read_level(image, window)) is not None:
                    self.votes[side][level] += 1
        return self._settled("ally"), self._settled("enemy")

    def _settled(self, side: str) -> int | None:
        first = self.votes[side].most_common(2)
        if not first or first[0][1] < self.needed or (len(first) > 1 and first[0][1] < 3 * first[1][1]):
            return None
        return first[0][0]
