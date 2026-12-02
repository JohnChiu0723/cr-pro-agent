"""座標契約：單位腳點轉棋盤座標不得被桌面視窗原點污染。

同一個 720×1280 幀、同一個腳點、同一份校正，桌面原點不同，
Engine._unit_from_detection 得到的 x、y 必須相同。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.loop.engine import Engine
from cr_agent.perception.capture import Frame
from cr_agent.perception.detector import Detection
from cr_agent.state.tables import load_arena


def _arena():
    return load_arena(str(ROOT / "configs" / "arena_calibration.yaml"))


def _engine_with_calibration(arena):
    engine = object.__new__(Engine)
    engine.calibration = arena
    return engine


def _det(foot_x_norm: float, foot_y_norm: float) -> Detection:
    return Detection(
        name="giant",
        category="unit",
        side="ally",
        confidence=0.9,
        foot_x_norm=foot_x_norm,
        foot_y_norm=foot_y_norm,
        bbox=(0.4, 0.4, 0.2, 0.2),
    )


ORIGINS = ((0, 0), (1563, 15), (1600, 0))


class CoordinateOriginTests(unittest.TestCase):
    def test_unit_position_is_invariant_to_desktop_origin(self):
        arena = _arena()
        engine = _engine_with_calibration(arena)
        det = _det(0.5, 0.5)
        positions = {}
        for origin in ORIGINS:
            frame = Frame(None, 720, 1280, 0.0, origin_x=origin[0], origin_y=origin[1])
            unit = engine._unit_from_detection(frame, det)
            positions[origin] = (round(float(unit.x), 4), round(float(unit.y), 4))
        self.assertEqual(positions[(0, 0)], positions[(1563, 15)])
        self.assertEqual(positions[(0, 0)], positions[(1600, 0)])
        # 畫面中心腳點應落在競技場中心 x≈9、y≈14.97（非桌面原點偏移後的 56.x）。
        x, y = positions[(0, 0)]
        self.assertAlmostEqual(x, 9.0, places=3)
        self.assertAlmostEqual(y, 14.9703, places=3)

    def test_off_center_foot_points_are_not_a_constant_or_clamped(self):
        arena = _arena()
        engine = _engine_with_calibration(arena)
        # 兩個不同腳點，三個桌面原點各得到一致結果，且與 frame 相對像素的線性映射吻合。
        cases = {
            (0.5, 0.5): (9.0, 14.9703),
            (0.25, 0.75): (arena.screen_to_arena(0.25 * 720, 0.75 * 1280)[0],
                           arena.screen_to_arena(0.25 * 720, 0.75 * 1280)[1]),
        }
        for (fx, fy), expected in cases.items():
            det = _det(fx, fy)
            for origin in ORIGINS:
                frame = Frame(None, 720, 1280, 0.0, origin_x=origin[0], origin_y=origin[1])
                unit = engine._unit_from_detection(frame, det)
                self.assertAlmostEqual(float(unit.x), expected[0], places=3, msg=f"foot=({fx},{fy}) origin={origin}")
                self.assertAlmostEqual(float(unit.y), expected[1], places=3, msg=f"foot=({fx},{fy}) origin={origin}")
        # 兩個不同腳點的值必須不同，防止寫成常數。
        first = engine._unit_from_detection(Frame(None, 720, 1280, 0.0), _det(0.5, 0.5))
        second = engine._unit_from_detection(Frame(None, 720, 1280, 0.0), _det(0.25, 0.75))
        self.assertNotEqual((round(float(first.x), 4), round(float(first.y), 4)),
                            (round(float(second.x), 4), round(float(second.y), 4)))


if __name__ == "__main__":
    unittest.main()
