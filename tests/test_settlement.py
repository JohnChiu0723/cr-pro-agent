"""正式路徑整合測試：原圖 → detect_screen_state → Engine／LiveMeter。

只走正式 hud_reader（不手填 defeat 代替分類），用合成完整結算圖驅動。
涵蓋：battle 仍是 battle；完整勝/敗各只記一次；未知（遮擋）可逾時為 null；
文字橫幅不生造結果。
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine  # noqa: E402
from cr_agent.estimator.card_cycle import empty_cycle  # noqa: E402
from cr_agent.loop.engine import Engine  # noqa: E402
from cr_agent.perception.capture import Frame  # noqa: E402
from cr_agent.perception.hud_reader import (  # noqa: E402
    CROWN_BOTTOM_ROI,
    CROWN_TOP_ROI,
    classify_slots,
    detect_screen_state,
    settle_outcome,
    settlement_orientation,
)
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, wait_action  # noqa: E402

# 皇冠模板左上角位置（上列紅=敵、下列藍=我），左錨定三槽。
TOP_POS = [(148, 198), (313, 178), (478, 178)]
BOTTOM_POS = [(150, 573), (313, 573), (478, 573)]
TOP_PADS = [(148, 238), (314, 228), (481, 238)]
BOTTOM_PADS = [(148, 638), (314, 628), (481, 638)]
ROW_MASKS = {"red": (165, 319, 92, 445), "blue": (550, 680, 92, 445)}
CHECKER_SIZES = (1, 3, 8, 16)


def _crown_rgb():
    import cv2

    from cr_agent.perception import hud_reader as hr

    gray = hr._crown_template_gray()
    assert gray is not None, "assets/crown_template.png 缺檔"
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _settlement_image(red_crowns: int, blue_crowns: int):
    """合成完整結算：有紋理的背景與色帶，加上各槽的皇冠或真實空墊圖樣。"""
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
    atlas = cv2.imread(str(ROOT / "assets" / "empty_pad_template.png"), cv2.IMREAD_COLOR)
    assert atlas is not None, "assets/empty_pad_template.png 缺檔"
    pads = np.hsplit(atlas, 3)
    for count, crown_positions, pad_positions in (
        (red_crowns, TOP_POS, TOP_PADS),
        (blue_crowns, BOTTOM_POS, BOTTOM_PADS),
    ):
        for x, y in crown_positions[:count]:
            img[y:y + h, x:x + w] = crown
        for (x, y), pad in zip(pad_positions[count:], pads[count:], strict=True):
            ph, pw = pad.shape[:2]
            img[y:y + ph, x:x + pw] = pad
    return img


def _battle_image():
    from cr_agent.perception.hud_reader import ELIXIR_BAR_ROI, ELIXIR_ICON_ROI, PANEL_EDGE_ROI

    img = np.zeros((1280, 720, 3), dtype=np.uint8)
    img[ELIXIR_ICON_ROI[1]:ELIXIR_ICON_ROI[3], ELIXIR_ICON_ROI[0]:ELIXIR_ICON_ROI[2]] = (230, 40, 180)
    left, top, right, bottom = PANEL_EDGE_ROI
    img[top:bottom, left:right] = (20, 90, 180)
    left, top, right, bottom = ELIXIR_BAR_ROI
    split = left + (right - left) // 3
    img[top:bottom, left:split] = (230, 40, 180)
    img[top:bottom, split:right] = (30, 80, 220)
    return img


def _textured_masks(shape, pasted_content):
    height, width = shape
    y, x = np.indices(shape)
    for size in CHECKER_SIZES:
        checker = np.where((x // size + y // size) % 2, 240, 20)
        yield f"checker-{size}", checker.astype(np.uint8)[:, :, None]
    noise = np.random.default_rng(41).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    yield "noise", noise
    yield "stripes", np.where(x // 3 % 2, 240, 20).astype(np.uint8)[:, :, None]
    gradient = np.broadcast_to(np.linspace(16, 240, width, dtype=np.uint8), shape)
    yield "gradient", gradient[:, :, None]
    yield "pasted-content", pasted_content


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

    def test_textured_occlusion_leaves_winning_row_unconfirmed(self):
        # 遮住較多皇冠的一方；若遮擋被當成空墊，勝負就會反轉。
        for row, roi, counts, truth in (
            ("red", CROWN_TOP_ROI, (2, 1), "defeat"),
            ("blue", CROWN_BOTTOM_ROI, (1, 2), "victory"),
        ):
            image = _settlement_image(*counts)
            self.assertEqual(settle_outcome(image), truth)
            y0, y1, x0, x1 = ROW_MASKS[row]
            height, width = y1 - y0, x1 - x0
            content = image[310:310 + height, 40:40 + width]
            for kind, patch in _textured_masks((height, width), content):
                with self.subTest(row=row, kind=kind):
                    masked = image.copy()
                    masked[y0:y1, x0:x1] = patch
                    self.assertEqual(settlement_orientation(masked), "top_red")
                    self.assertIsNone(settle_outcome(masked))
                    self.assertEqual(classify_slots(masked, roi), ["unclear", "unclear", "empty"])
                    self.assertEqual(detect_screen_state(masked), "non_battle")

    def test_real_two_to_one_defeat_with_textured_red_occlusion(self):
        path = ROOT / (
            "runs/stabilize/2026-12-02_2115/live/probe_02/overlay/ending/"
            "e000002_non_battle_1596.032.jpg"
        )
        if not path.is_file():
            self.skipTest(f"本機無開發圖：{path.name}")
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        self.assertEqual(settle_outcome(image), "defeat")
        y0, y1, x0, x1 = ROW_MASKS["red"]
        height, width = y1 - y0, x1 - x0
        content = image[840:840 + height, 40:40 + width]
        for kind, patch in _textured_masks((height, width), content):
            with self.subTest(kind=kind):
                masked = image.copy()
                masked[y0:y1, x0:x1] = patch
                self.assertEqual(settlement_orientation(masked), "top_red")
                self.assertIsNone(settle_outcome(masked))
                self.assertEqual(detect_screen_state(masked), "non_battle")

    def test_crown_roi_constants_match_positions(self):
        # 皇冠位置必須落在皇冠列 ROI 內（槽界左錨定三槽）。
        for x, y in TOP_POS:
            self.assertGreaterEqual(x, CROWN_TOP_ROI[0])
            self.assertLess(x + 54, CROWN_TOP_ROI[2])
        for x, y in BOTTOM_POS:
            self.assertGreaterEqual(x, CROWN_BOTTOM_ROI[0])
            self.assertLess(x + 54, CROWN_BOTTOM_ROI[2])


@pytest.mark.parametrize("broken", ["crown_template.png", "empty_pad_template.png"])
@pytest.mark.parametrize("corrupt", [False, True], ids=["missing", "corrupt"])
def test_unreadable_template_rejects_entire_row(tmp_path, broken, corrupt):
    image = _settlement_image(red_crowns=3, blue_crowns=0)
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in ("crown_template.png", "empty_pad_template.png"):
        if name == broken:
            if corrupt:
                (assets / name).write_bytes(b"not a PNG")
        elif (ROOT / "assets" / name).is_file():
            shutil.copyfile(ROOT / "assets" / name, assets / name)

    # 載入獨立模組，讓正式載入器讀取暫存資產且不污染其他測試的快取。
    spec = importlib.util.spec_from_file_location(
        "settlement_test_hud_reader", ROOT / "src/cr_agent/perception/hud_reader.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.__file__ = str(tmp_path / "src/cr_agent/perception/hud_reader.py")

    assert module.classify_slots(image, CROWN_TOP_ROI) is None
    assert module.settle_outcome(image) is None
    assert module.detect_screen_state(image) == "non_battle"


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
        clock.t = self.module.SETTLE_TIMEOUT_S + 1.0
        meter.observe(_state("non_battle"), wait_action())
        self.assertEqual(meter.matches_done, 1)
        self.assertIsNone(meter.summary()["outcome"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
