"""正式路徑整合測試：原圖 → detect_screen_state → Engine／LiveMeter。

只走正式 hud_reader（不手填 defeat 代替分類），用合成完整結算圖驅動。
涵蓋：battle 仍是 battle；完整勝/敗各只記一次；未知（遮擋）可逾時為 null；
文字橫幅不生造結果。
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine  # noqa: E402
from cr_agent.estimator.card_cycle import empty_cycle  # noqa: E402
from cr_agent.loop.engine import Engine  # noqa: E402
from cr_agent.perception.capture import Frame  # noqa: E402
from cr_agent.perception.hud_reader import (  # noqa: E402
    CROWN_BOTTOM_ROI,
    CROWN_TOP_ROI,
    detect_screen_state,
    settle_outcome,
)
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, wait_action  # noqa: E402

# 皇冠模板左上角位置（上列紅=敵、下列藍=我），左錨定三槽。
TOP_POS = [(148, 198), (313, 178), (478, 178)]
BOTTOM_POS = [(150, 573), (313, 573), (478, 573)]


def _crown_rgb():
    import cv2

    from cr_agent.perception import hud_reader as hr

    gray = hr._crown_template_gray()
    assert gray is not None, "assets/crown_template.png 缺檔"
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _settlement_image(red_crowns: int, blue_crowns: int):
    """合成完整結算（上紅下藍色帶 + 指定皇冠數）。空墊背景加金色雜訊，模擬有紋理的橫幅。"""
    img = np.zeros((1280, 720, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    base = np.array([175, 145, 55], dtype=np.float64)
    for y0, y1 in ((150, 320), (550, 640)):  # 皇冠列橫幅（不含色帶）
        noise = rng.integers(-14, 15, size=(y1 - y0, 720, 3))
        img[y0:y1, :] = np.clip(base + noise, 0, 255).astype(np.uint8)
    img[320:420, 40:680] = (230, 40, 40)   # 上段紅帶（敵）
    img[640:800, 40:680] = (40, 80, 220)   # 下段藍帶（我）
    crown = _crown_rgb()
    h, w = crown.shape[:2]
    for x, y in TOP_POS[:red_crowns]:
        img[y:y + h, x:x + w] = crown
    for x, y in BOTTOM_POS[:blue_crowns]:
        img[y:y + h, x:x + w] = crown
    return img


def _battle_image():
    from cr_agent.perception.hud_reader import ELIXIR_BAR_ROI, ELIXIR_ICON_ROI

    img = np.zeros((1280, 720, 3), dtype=np.uint8)
    img[ELIXIR_ICON_ROI[1]:ELIXIR_ICON_ROI[3], ELIXIR_ICON_ROI[0]:ELIXIR_ICON_ROI[2]] = (230, 40, 180)
    left, top, right, bottom = ELIXIR_BAR_ROI
    split = left + (right - left) // 3
    img[top:bottom, left:split] = (230, 40, 180)
    img[top:bottom, split:right] = (30, 80, 220)
    return img


class WaitPolicy:
    def choose(self, state):
        del state
        return wait_action()


def _state(screen: str) -> GameState:
    return GameState(
        elapsed_s=0.0, phase=1, own_elixir=5.0,
        hand=tuple(CardSlot(i, None, 0, False) for i in range(4)),
        opponent_elixir=ElixirInterval(4, 6, 0, 0),
        opponent_cycle=empty_cycle(), screen=screen,
    )


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t


class ReadingTests(unittest.TestCase):
    def test_battle_still_battle(self):
        self.assertEqual(detect_screen_state(_battle_image()), "battle")

    def test_full_settlement_victory_and_defeat(self):
        win = _settlement_image(red_crowns=1, blue_crowns=3)
        self.assertEqual(settle_outcome(win), "victory")
        self.assertEqual(detect_screen_state(win), "victory")
        loss = _settlement_image(red_crowns=2, blue_crowns=1)
        self.assertEqual(settle_outcome(loss), "defeat")
        self.assertEqual(detect_screen_state(loss), "defeat")

    def test_occluded_full_settlement_does_not_fabricate(self):
        img = _settlement_image(red_crowns=1, blue_crowns=3)
        img[165:319, 92:445] = (120, 70, 20)  # 遮住紅列皇冠（棕遮擋）
        self.assertIsNone(settle_outcome(img))
        self.assertEqual(detect_screen_state(img), "non_battle")

    def test_crown_roi_constants_match_positions(self):
        # 皇冠位置必須落在皇冠列 ROI 內（槽界左錨定三槽）。
        for x, y in TOP_POS:
            self.assertGreaterEqual(x, CROWN_TOP_ROI[0])
            self.assertLess(x + 54, CROWN_TOP_ROI[2])
        for x, y in BOTTOM_POS:
            self.assertGreaterEqual(x, CROWN_BOTTOM_ROI[0])
            self.assertLess(x + 54, CROWN_BOTTOM_ROI[2])


class EngineMeterIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = ROOT / "scripts" / "run_live.py"
        spec = importlib.util.spec_from_file_location("run_live", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.module = module

    def _meter(self, clock, max_matches: int = 0):
        return self.module.LiveMeter(None, None, max_matches=max_matches, clock=clock)

    def test_engine_reads_victory_from_real_frame(self):
        engine = Engine(BeliefEngine({}), WaitPolicy())
        win = _settlement_image(red_crowns=1, blue_crowns=3)
        result = engine.tick_frame(Frame(win, 720, 1280, 0.0), 0.0)
        self.assertEqual(result.state.screen, "victory")
        self.assertEqual(result.action.kind, "wait")

    def test_full_victory_recorded_exactly_once(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("battle"), wait_action())
        self.assertEqual(detect_screen_state(_settlement_image(red_crowns=1, blue_crowns=3)), "victory")
        meter.observe(_state("victory"), wait_action())
        self.assertEqual([e["kind"] for e in meter.take_events()], ["outcome"])
        self.assertEqual(meter.matches_done, 1)
        self.assertEqual(meter.summary()["outcome"], "victory")
        meter.observe(_state("victory"), wait_action())
        self.assertEqual(meter.matches_done, 1)

    def test_unclear_settlement_timeouts_to_null(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("battle"), wait_action())
        occluded = _settlement_image(red_crowns=1, blue_crowns=3)
        occluded[165:319, 92:445] = (120, 70, 20)
        self.assertEqual(detect_screen_state(occluded), "non_battle")  # 不手填 defeat
        meter.observe(_state("non_battle"), wait_action())
        self.assertEqual(meter.matches_done, 0)
        clock.t = 6.0
        meter.observe(_state("non_battle"), wait_action())
        self.assertEqual(meter.matches_done, 1)
        self.assertIsNone(meter.summary()["outcome"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
