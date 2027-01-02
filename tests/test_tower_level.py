from pathlib import Path

import cv2
import numpy as np
import pytest

from cr_agent.perception.tower_level import WINDOWS, TowerLevels, read_level

# Badges cut from four live matches; none of these pictures was used to make the digits.
SHEET = cv2.imread(str(Path(__file__).parent / "fixtures/tower_levels.png"))[:, :, ::-1].copy()  # RGB, like live frames
LEVELS = (4, 5, 2, 2)


def _screen(own, enemy):
    image = np.full((1280, 720, 3), 90, np.uint8)
    for name, (x0, y0, _, _) in WINDOWS.items():
        cell = own if name.startswith("ally") else enemy
        if cell is not None:
            image[y0:y0 + 44, x0:x0 + 44] = SHEET[:, cell * 44:cell * 44 + 44]
    return image


@pytest.mark.parametrize("cell", range(4))
def test_reads_badges_it_was_not_made_from(cell):
    assert read_level(SHEET, (cell * 44, 0, cell * 44 + 44, 44)) == LEVELS[cell]


def test_levels_settle_and_covered_badges_do_not_undo_them():
    levels = TowerLevels()
    assert levels.update(_screen(2, None)) == (None, None)
    assert levels.update(_screen(2, 1)) == (2, None)
    assert levels.update(_screen(None, 1)) == (2, 5)
    for _ in range(5):
        assert levels.update(_screen(None, None)) == (2, 5)
    assert TowerLevels().update(np.zeros((640, 360, 3), np.uint8)) == (None, None)
