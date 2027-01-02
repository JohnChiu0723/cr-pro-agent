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
    engine.catalog = None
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
        # 畫面中心在河的下方約 3.6 格（非桌面原點偏移後的 56.x）。
        x, y = positions[(0, 0)]
        self.assertAlmostEqual(x, 9.0, delta=0.05)
        self.assertAlmostEqual(y, 12.38, delta=0.05)

    def test_off_center_foot_points_are_not_a_constant_or_clamped(self):
        arena = _arena()
        engine = _engine_with_calibration(arena)
        # 兩個不同腳點，三個桌面原點各得到一致結果，且與 frame 相對像素的線性映射吻合。
        cases = {
            (0.5, 0.5): arena.screen_to_arena(360, 640),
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

    def test_landmarks_of_the_battle_picture_are_on_their_true_tiles(self):
        """量自 720x1280 實戰畫面：橋的上下緣是河的兩岸，塔心在格子上的已知位置。"""
        arena = _arena()
        for pixel, tile in (((172, 541), (3.5, 16.0)), ((549, 541), (14.5, 16.0)),
                            ((172, 514), (3.5, 17.0)), ((549, 568), (14.5, 15.0)),
                            ((172, 801), (3.5, 6.5)), ((549, 281), (14.5, 25.5)), ((360, 897), (9.0, 3.0))):
            for got, want in zip(arena.screen_to_arena(*pixel), tile):
                self.assertAlmostEqual(got, want, delta=0.1, msg=f"{pixel}")
            for got, want in zip(arena.arena_to_screen(*tile), pixel):
                self.assertAlmostEqual(got, want, delta=3.0, msg=f"{tile}")


if __name__ == "__main__":
    unittest.main()
