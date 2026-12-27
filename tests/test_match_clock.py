"""對局時鐘：大廳等待不算時間、換局不外洩、誤判不重設、延長賽與剩餘時間。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cr_agent.estimator.belief_engine import BeliefEngine  # noqa: E402
from cr_agent.estimator.clock import INTRO_S, MatchClock  # noqa: E402
from cr_agent.loop import engine as engine_module  # noqa: E402
from cr_agent.loop.engine import Engine  # noqa: E402
from cr_agent.state.schemas import wait_action  # noqa: E402
from scripts import run_live  # noqa: E402


class SpyPolicy:
    def __init__(self):
        self.states = []

    def choose(self, state):
        self.states.append(state)
        return wait_action()


class MatchClockTests(unittest.TestCase):
    def setUp(self):
        self.policy = SpyPolicy()
        self.engine = Engine(
            BeliefEngine({"knight": 3}), self.policy,
            detector=SimpleNamespace(detect=lambda frame: []), bc_weights=None,
        )
        self.clock = MatchClock(run_live.SETTLE_TIMEOUT_S)
        self.screen = "non_battle"
        for target in (run_live, engine_module):
            patcher = patch.object(target, "detect_screen_state", lambda image, settlement=None: self.screen)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(engine_module, "is_settlement_screen", lambda image: False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tick(self, screen, now):
        self.screen = screen
        frame = SimpleNamespace(image=object(), grab_s=0.0, width=720, height=1280)
        return run_live.tick_match(self.engine, self.clock, frame, now).state

    def test_lobby_wait_does_not_count(self):
        for second in range(60):
            self.tick("non_battle", 100.0 + second)
        first = self.tick("battle", 160.0)
        self.assertEqual(first.elapsed_s, INTRO_S)
        self.assertAlmostEqual(first.opponent_elixir.high, 6.0 + INTRO_S / 2.8)
        self.assertEqual(first.opponent_elixir.low, first.opponent_elixir.high)
        self.assertAlmostEqual(self.tick("battle", 162.8).elapsed_s, INTRO_S + 2.8)

    def test_second_match_starts_clean(self):
        self.tick("battle", 10.0)
        self.engine.belief.observe_card(INTRO_S, "knight")
        self.tick("battle", 60.0)
        self.tick("victory", 61.0)
        fresh = self.tick("battle", 63.0)
        self.assertEqual(fresh.elapsed_s, INTRO_S)
        self.assertAlmostEqual(fresh.opponent_elixir.high, 6.0 + INTRO_S / 2.8)
        self.assertEqual(fresh.opponent_cycle, BeliefEngine({}).cycle_state())

    def test_short_misread_keeps_the_match(self):
        self.tick("battle", 0.0)
        self.tick("battle", 30.0)
        for index in range(5):
            self.assertEqual(self.tick("non_battle", 30.2 + index * 0.2).screen, "battle")
        self.assertAlmostEqual(self.tick("battle", 31.4).elapsed_s, INTRO_S + 31.4)

    def test_exit_shorter_than_settle_timeout_keeps_the_clock(self):
        self.tick("battle", 0.0)
        for index in range(25):
            self.tick("non_battle", 30.0 + index * 0.1)
        self.assertFalse(self.engine.in_battle)
        self.assertAlmostEqual(self.tick("battle", 33.0).elapsed_s, INTRO_S + 33.0)

    def test_long_exit_is_a_new_match(self):
        self.tick("battle", 0.0)
        for index in range(25):
            self.tick("non_battle", 30.0 + index * 0.1)
        self.assertEqual(self.tick("battle", 60.0).elapsed_s, INTRO_S)

    def test_double_elixir_starts_when_the_game_says_so(self):
        self.tick("battle", 0.0)
        self.assertEqual(self.tick("battle", 119.9 - INTRO_S).phase, 1)
        self.assertEqual(self.tick("battle", 120.0 - INTRO_S).phase, 2)

    def test_overtime_flag_and_elixir_phase(self):
        self.tick("battle", 0.0)
        self.assertFalse(self.tick("battle", 179.9 - INTRO_S).overtime)
        state = self.tick("battle", 180.0 - INTRO_S)
        self.assertTrue(state.overtime)
        self.assertEqual(state.phase, 2)
        self.assertEqual(self.tick("battle", 240.0 - INTRO_S).phase, 3)


class RemainingTimeTests(unittest.TestCase):
    def test_model_clock_runs_to_the_five_minute_end(self):
        from cr_agent.policy.firstlight_adapter import MATCH_SCALAR_NAMES, FirstLightAdapter
        from cr_agent.state.schemas import ElixirInterval

        adapter = SimpleNamespace(config=SimpleNamespace(
            generic_scalar_dim=len(MATCH_SCALAR_NAMES), max_children_total=48, max_action_candidates=4))
        index = MATCH_SCALAR_NAMES.index("remaining_time_over_300000ms")
        for elapsed, expected in ((0.0, 1.0), (100.0, 2 / 3), (180.0, 0.4), (300.0, 0.0)):
            state = SimpleNamespace(
                elapsed_s=elapsed, time_left_s=None, phase=1, overtime=False, own_elixir=5.0,
                opponent_elixir=ElixirInterval(0.0, 10.0), units=())
            row = FirstLightAdapter._scalars(adapter, state, [])
            self.assertAlmostEqual(float(row.reshape(-1)[index]), expected, places=5)


if __name__ == "__main__":
    unittest.main()
