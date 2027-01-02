"""終局收局：進過 battle 才結算，勝負／逾時各記一次，且原圖先於退出保存。"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, wait_action


def _load_run_live():
    script = ROOT / "scripts" / "run_live.py"
    spec = importlib.util.spec_from_file_location("run_live", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _state(screen: str, elapsed_s: float = 0.0) -> GameState:
    return GameState(
        elapsed_s=elapsed_s,
        phase=1,
        own_elixir=5.0,
        hand=tuple(CardSlot(i, None, 0, False) for i in range(4)),
        opponent_elixir=ElixirInterval(4, 6, 0, 0),
        opponent_cycle=empty_cycle(),
        screen=screen,
    )


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t


class EndingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_run_live()

    def _meter(self, clock, max_matches: int = 0):
        return self.module.LiveMeter(None, None, max_matches=max_matches, clock=clock)

    def test_battle_then_non_battle_then_defeat_records_one_defeat(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("battle"), wait_action())
        meter.observe(_state("non_battle"), wait_action())
        self.assertEqual([e["kind"] for e in meter.take_events()], ["non_battle"])
        meter.observe(_state("defeat"), wait_action())
        events = meter.take_events()
        self.assertEqual([e["kind"] for e in events], ["outcome"])
        self.assertEqual(events[0]["outcome"], "defeat")
        self.assertEqual(meter.matches_done, 1)
        self.assertEqual(meter.summary()["outcome"], "defeat")
        self.assertFalse(meter.summary()["terminal_timeout"])
        # 已結算，同一局不再重複記。
        meter.observe(_state("defeat"), wait_action())
        self.assertEqual(meter.matches_done, 1)

    def test_battle_then_victory_records_one_victory(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("battle"), wait_action())
        meter.observe(_state("victory"), wait_action())
        events = meter.take_events()
        self.assertEqual([e["kind"] for e in events], ["outcome"])
        self.assertEqual(events[0]["outcome"], "victory")
        self.assertEqual(meter.matches_done, 1)
        self.assertEqual(meter.summary()["outcome"], "victory")
        self.assertFalse(meter.summary()["terminal_timeout"])

    def test_temporary_leave_then_return_does_not_close_a_match(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("battle"), wait_action())
        meter.observe(_state("non_battle"), wait_action())
        self.assertEqual(meter.matches_done, 0)
        clock.t = 1.0
        meter.observe(_state("battle"), wait_action())  # 回戰鬥，取消待結算
        self.assertEqual(meter.matches_done, 0)
        self.assertTrue(meter._in_battle)
        self.assertIsNone(meter._pending_since)

    def test_timeout_without_result_records_null_once(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("battle"), wait_action())
        meter.observe(_state("non_battle"), wait_action())
        self.assertEqual([e["kind"] for e in meter.take_events()], ["non_battle"])
        clock.t = self.module.SETTLE_TIMEOUT_S + 0.1
        meter.observe(_state("non_battle"), wait_action())
        events = meter.take_events()
        self.assertEqual([e["kind"] for e in events], ["timeout"])
        self.assertEqual(meter.matches_done, 1)
        self.assertIsNone(meter.summary()["outcome"])
        self.assertTrue(meter.summary()["terminal_timeout"])

    def test_timeout_window_is_not_elapsed_seconds_but_monotonic_clock(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("battle", elapsed_s=42.66), wait_action())
        meter.observe(_state("non_battle", elapsed_s=42.66), wait_action())
        # state.elapsed_s 凍結不動，單調時鐘往前走才觸發逾時。
        clock.t = self.module.SETTLE_TIMEOUT_S - 0.1
        meter.observe(_state("non_battle", elapsed_s=42.66), wait_action())
        self.assertEqual(meter.matches_done, 0)
        clock.t = self.module.SETTLE_TIMEOUT_S
        meter.observe(_state("non_battle", elapsed_s=42.66), wait_action())
        self.assertEqual(meter.matches_done, 1)
        self.assertTrue(meter.summary()["terminal_timeout"])

    def test_lobby_before_battle_does_not_fabricate_a_match(self):
        clock = FakeClock()
        meter = self._meter(clock)
        meter.observe(_state("non_battle"), wait_action())
        clock.t = 10.0
        meter.observe(_state("non_battle"), wait_action())
        self.assertEqual(meter.matches_done, 0)
        self.assertEqual(meter.take_events(), [])

    def test_max_matches_one_finishes_with_events_still_available(self):
        clock = FakeClock()
        meter = self._meter(clock, max_matches=1)
        meter.observe(_state("battle"), wait_action())
        meter.observe(_state("victory"), wait_action())
        self.assertTrue(meter.finished)
        # finished 時事件仍在（跑者先 drain 存原圖，再 return）。
        self.assertEqual([e["kind"] for e in meter.take_events()], ["outcome"])

    def test_ending_raw_frame_is_written_with_screen_and_time(self):
        import cv2
        import numpy as np

        raw = np.zeros((32, 48, 3), dtype=np.uint8)
        raw[:, :, 2] = 200
        with tempfile.TemporaryDirectory() as tmp:
            ending = Path(tmp) / "ending"
            path = self.module.save_ending_raw(ending, raw, "defeat", 12.5, 1)
            self.assertTrue(path.is_file())
            self.assertEqual(path.parent, ending)
            self.assertIn("defeat", path.name)
            self.assertIn("12.500", path.name)
            stored = cv2.imread(str(path))
            self.assertIsNotNone(stored)
            self.assertEqual(tuple(stored.shape), (32, 48, 3))


if __name__ == "__main__":
    unittest.main()
