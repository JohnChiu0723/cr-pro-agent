"""badge_side 與 side 優先序/3 幀翻轉的測試。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from cr_agent.perception.badge import badge_side
from cr_agent.perception.side import PlayClaims
from cr_agent.state.schemas import UnitState

ROOT = Path(__file__).resolve().parents[1]


def _unit(name="knight", side="unknown", x=9.0, y=16.0, track_id=None, bbox=None):
    return UnitState(name, "unit", side, x, y, track_id=track_id, bbox=bbox)


class BadgeSideTests(unittest.TestCase):
    """合成小圖：紅牌、藍牌、無牌、只有塔血條、黃皇冠牌。"""

    def _image_with_badge(self, color, *, badge=True, hp_bar=None, crown=None):
        height, width = 200, 160
        image = np.full((height, width, 3), 90, dtype=np.uint8)
        # 單位框（下半部）：bbox 歸一化 (x, y, w, h)
        bx, by, bw, bh = 30, 100, 90, 60
        if badge:
            sx, sy, ss = 34, 62, 18
            image[sy : sy + ss, sx : sx + ss] = color
            # 白字數字「1」：直條＋上緣小橫
            image[sy + 3 : sy + ss - 3, sx + ss // 2 - 1 : sx + ss // 2 + 2] = (255, 255, 255)
            image[sy + 3 : sy + 6, sx + ss // 2 - 4 : sx + ss // 2 + 4] = (255, 255, 255)
        if hp_bar is not None:
            # 細長橫條（紅/藍血條），不是方塊，不可被當成牌
            image[52:58, 40:110] = hp_bar
        if crown is not None:
            # 黃色皇冠牌
            image[60:80, 100:122] = crown
        return image, (bx / width, by / height, bw / width, bh / height)

    def test_red_badge_is_enemy(self):
        image, bbox = self._image_with_badge((210, 30, 30))
        self.assertEqual(badge_side(image, bbox), "enemy")

    def test_blue_badge_is_ally(self):
        image, bbox = self._image_with_badge((30, 80, 210))
        self.assertEqual(badge_side(image, bbox), "ally")

    def test_no_badge_is_none(self):
        image, bbox = self._image_with_badge((210, 30, 30), badge=False)
        self.assertIsNone(badge_side(image, bbox))

    def test_hp_bar_alone_is_none(self):
        image, bbox = self._image_with_badge((210, 30, 30), badge=False, hp_bar=(210, 30, 30))
        self.assertIsNone(badge_side(image, bbox))
        image2, bbox2 = self._image_with_badge((30, 80, 210), badge=False, hp_bar=(30, 80, 210))
        self.assertIsNone(badge_side(image2, bbox2))

    def test_yellow_crown_is_none(self):
        image, bbox = self._image_with_badge((210, 30, 30), badge=False, crown=(210, 190, 60))
        self.assertIsNone(badge_side(image, bbox))

    def test_no_image_or_no_bbox_is_none(self):
        image, bbox = self._image_with_badge((210, 30, 30))
        self.assertIsNone(badge_side(None, bbox))
        self.assertIsNone(badge_side(image, None))

    def test_tiny_image_is_none(self):
        self.assertIsNone(badge_side(np.zeros((4, 4, 3), dtype=np.uint8), (0.2, 0.2, 0.6, 0.6)))


class PriorityTests(unittest.TestCase):
    def test_seen_enemy_does_not_consume_own_play(self):
        claims = PlayClaims()
        claims.remember(0.0, "ally", "knight", 9.0, 5.0)
        self.assertEqual(claims.resolve_new(_unit("knight", "enemy", 9.0, 20.0), 1.0, "enemy"), ("enemy", None))
        self.assertEqual(claims.side_for("knight", 9.0, 5.0, 1.1), "ally")

    def test_seen_side_claims_the_matching_play_once(self):
        claims = PlayClaims()
        claims.remember(0.0, "enemy", "knight", 9.0, 28.0, counted=True)
        unit = _unit("knight", "enemy", 9.0, 20.0, track_id=1)
        self.assertEqual(claims.resolve_new(unit, 1.0, "enemy"), ("enemy", None))
        for i in range(4):
            claims.observe([unit], [False], 1.0 + 0.1 * i)
        self.assertEqual(claims.deployments("knight"), 1)

    def test_play_order_is_used_when_nothing_is_seen(self):
        claims = PlayClaims()
        claims.remember(0.0, "ally", "knight", 9.0, 5.0)
        self.assertEqual(claims.resolve_new(_unit("knight", "unknown", 9.0, 22.0), 1.0), ("ally", None))

    def test_y_fallback_when_nothing_else(self):
        claims = PlayClaims()
        self.assertEqual(claims.resolve_new(_unit("archers", "unknown", 6.0, 11.0), 1.0), ("ally", None))
        self.assertEqual(claims.resolve_new(_unit("archers", "unknown", 6.0, 22.0), 1.0), ("enemy", None))


class FlipTests(unittest.TestCase):
    def test_flip_after_three_frames_keeps_one_play(self):
        claims = PlayClaims(min_seen=3)
        unit = _unit("knight", "ally", 9.0, 5.0, track_id=1)
        flips = {}
        for i in range(3):
            claims.observe([unit], [False], 0.1 * i)
            flips = claims.side_flips([unit], ["enemy"])
        self.assertEqual(flips, {1: "enemy"})
        ready = claims.ready()
        self.assertEqual([(p.side, p.name) for p in ready], [("enemy", "knight")])
        self.assertEqual(claims.deployments("knight"), 1)

    def test_agreement_resets_the_counter(self):
        claims = PlayClaims()
        unit = _unit("knight", "ally", 9.0, 5.0, track_id=1)
        claims.observe([unit], [False], 0.0)
        for seen in ("enemy", "enemy", "ally", "enemy", None, "enemy"):
            self.assertEqual(claims.side_flips([unit], [seen]), {})
        self.assertEqual(claims.side_flips([unit], ["enemy"]), {1: "enemy"})


class RealImageTests(unittest.TestCase):
    def test_real_image_enemy_archers_have_red_badge(self):
        import cv2

        path = ROOT / "runs" / "live_verify" / "2026-12-22_match04" / "raw" / "f000580.jpg"
        if not path.is_file():
            self.skipTest("f000580.jpg 不存在")
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        # 敵方弓箭手（被記成 ally 的那群），紅底白字牌
        self.assertEqual(badge_side(image, (0.3408, 0.5397, 0.0414, 0.0307)), "enemy")


class EngineBadgeTests(unittest.TestCase):
    """引擎整合：偵測器沒給敵我時讀等級牌。"""

    def _battle_image_with_badge(self, badge_color):
        from cr_agent.perception.hud_reader import ELIXIR_BAR_ROI, ELIXIR_ICON_ROI, PANEL_EDGE_ROI

        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        image[ELIXIR_ICON_ROI[1] : ELIXIR_ICON_ROI[3], ELIXIR_ICON_ROI[0] : ELIXIR_ICON_ROI[2]] = (230, 40, 180)
        left, top, right, bottom = PANEL_EDGE_ROI
        image[top:bottom, left:right] = (20, 90, 180)
        left, top, right, bottom = ELIXIR_BAR_ROI
        split = left + (right - left) // 3
        image[top:bottom, left:split] = (230, 40, 180)
        image[top:bottom, split:right] = (30, 80, 220)
        # 紅/藍牌畫在單位框上緣上方
        sx, sy, ss = 220, 610, 18
        image[sy : sy + ss, sx : sx + ss] = badge_color
        image[sy + 3 : sy + ss - 3, sx + ss // 2 - 1 : sx + ss // 2 + 2] = (255, 255, 255)
        image[sy + 3 : sy + 6, sx + ss // 2 - 4 : sx + ss // 2 + 4] = (255, 255, 255)
        return image

    def test_engine_reads_red_badge_when_prefix_is_missing(self):
        from cr_agent.estimator.belief_engine import BeliefEngine
        from cr_agent.loop.engine import Engine
        from cr_agent.perception.capture import Frame
        from cr_agent.perception.detector import Detection
        from cr_agent.policy.base import WaitPolicy

        image = self._battle_image_with_badge((210, 30, 30))
        bbox = (0.3, 0.5, 0.2, 0.15)

        class Det:
            def detect(self, frame):
                del frame
                return [Detection("archers", "unit", None, 0.9, 0.4, 0.5, bbox)]

        engine = Engine(BeliefEngine({}), WaitPolicy(), detector=Det())
        state = engine.tick_frame(Frame(image, 720, 1280, 0.0), 1.0).state
        self.assertEqual(len(state.units), 1)
        self.assertEqual(state.units[0].side, "enemy")

    def test_engine_reads_blue_badge_when_prefix_is_missing(self):
        from cr_agent.estimator.belief_engine import BeliefEngine
        from cr_agent.loop.engine import Engine
        from cr_agent.perception.capture import Frame
        from cr_agent.perception.detector import Detection
        from cr_agent.policy.base import WaitPolicy

        image = self._battle_image_with_badge((30, 80, 210))
        bbox = (0.3, 0.5, 0.2, 0.15)

        class Det:
            def detect(self, frame):
                del frame
                return [Detection("archers", "unit", None, 0.9, 0.4, 0.5, bbox)]

        engine = Engine(BeliefEngine({}), WaitPolicy(), detector=Det())
        state = engine.tick_frame(Frame(image, 720, 1280, 0.0), 1.0).state
        self.assertEqual(len(state.units), 1)
        self.assertEqual(state.units[0].side, "ally")

    def test_sticky_side_flips_when_detector_disagrees_for_three_frames(self):
        from cr_agent.estimator.belief_engine import BeliefEngine
        from cr_agent.loop.engine import Engine
        from cr_agent.perception.capture import Frame
        from cr_agent.perception.detector import Detection
        from cr_agent.policy.base import WaitPolicy

        image = self._battle_image_with_badge((0, 0, 0))
        sides = ["ally", "enemy", "enemy", "enemy"]

        class Det:
            def detect(self, frame):
                del frame
                return [Detection("archers", "unit", sides.pop(0), 0.9, 0.4, 0.5, (0.3, 0.5, 0.2, 0.15))]

        engine = Engine(BeliefEngine({}), WaitPolicy(), detector=Det())
        got = [engine.tick_frame(Frame(image, 720, 1280, 0.0), 1.0 + 0.1 * i).state.units[0].side for i in range(4)]
        self.assertEqual(got, ["ally", "ally", "ally", "enemy"])


if __name__ == "__main__":
    unittest.main()
