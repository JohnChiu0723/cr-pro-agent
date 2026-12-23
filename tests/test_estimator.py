import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.card_cycle import CardCycle
from cr_agent.estimator.clock import (
    elapsed_from_timer,
    multiplier,
    seconds_per_elixir,
)
from cr_agent.estimator.opponent_elixir import OpponentElixir
from cr_agent.estimator.spell_reconciler import SpellReconciler
from cr_agent.loop.engine import Engine, Observation
from cr_agent.policy.base import WaitPolicy
from cr_agent.state.schemas import CardSlot, DamageEvent


def _hand():
    return tuple(CardSlot(i, None, 0, False) for i in range(4))


class ClockTests(unittest.TestCase):
    def test_phases(self):
        self.assertEqual(multiplier(0), 1)
        self.assertEqual(multiplier(119.9), 1)
        self.assertEqual(multiplier(120), 2)
        self.assertEqual(multiplier(179.9), 2)
        self.assertEqual(multiplier(180), 2)
        self.assertEqual(multiplier(239.9), 2)
        self.assertEqual(multiplier(240), 3)
        self.assertAlmostEqual(seconds_per_elixir(3), 2.8 / 3, places=6)

    def test_timer_conversion(self):
        self.assertAlmostEqual(elapsed_from_timer(180, False), 0)
        self.assertAlmostEqual(elapsed_from_timer(60, False), 120)
        self.assertAlmostEqual(elapsed_from_timer(120, True), 180)
        self.assertAlmostEqual(elapsed_from_timer(60, True), 240)


class ElixirTests(unittest.TestCase):
    def test_regen_and_cap_leak(self):
        elixir = OpponentElixir()
        elixir.advance(2.8, 1)
        self.assertAlmostEqual(elixir.low, 6)
        self.assertAlmostEqual(elixir.high, 6)
        self.assertAlmostEqual(elixir.leaked, 0)
        elixir.low = 10
        elixir.high = 10
        elixir.advance(2.8, 1)
        self.assertAlmostEqual(elixir.low, 10)
        self.assertAlmostEqual(elixir.leaked, 1)

    def test_certain_leak_uses_low_bound(self):
        elixir = OpponentElixir(9, 10)
        elixir.advance(5.6, 1)
        self.assertAlmostEqual(elixir.leaked, 1)
        self.assertAlmostEqual(elixir.low, 10)
        self.assertAlmostEqual(elixir.high, 10)

    def test_spend_and_contradiction(self):
        elixir = OpponentElixir(5, 5)
        elixir.observe_play(4)
        self.assertAlmostEqual(elixir.low, 1)
        self.assertAlmostEqual(elixir.high, 1)
        broken = OpponentElixir(1, 3)
        broken.observe_play(4)
        self.assertEqual(broken.misses, 1)
        self.assertAlmostEqual(broken.low, 0)
        self.assertAlmostEqual(broken.high, 2)

    def test_piecewise_multiplier(self):
        belief = BeliefEngine({})
        belief.elapsed = 118
        belief.advance_to(122)
        gain = 2 / 2.8 + 4 / 2.8
        self.assertAlmostEqual(belief.elixir.low, 5 + gain)
        self.assertEqual(belief.phase(), 2)


class CycleTests(unittest.TestCase):
    def test_hand_locks_after_eight_unique(self):
        cycle = CardCycle()
        names = [f"c{i}" for i in range(8)]
        for name in names:
            cycle.observe_play(name)
        state = cycle.snapshot()
        self.assertEqual(state.hand, ("c0", "c1", "c2", "c3"))
        self.assertEqual(state.unseen_count, 0)
        self.assertFalse(state.broken)
        cycle.observe_play("c0")
        rotated = cycle.snapshot()
        self.assertEqual(rotated.hand, ("c1", "c2", "c3", "c4"))

    def test_incomplete_and_duplicate_window(self):
        cycle = CardCycle()
        for name in ("a", "b", "c"):
            cycle.observe_play(name)
        self.assertIsNone(cycle.snapshot().hand)
        self.assertEqual(cycle.snapshot().hand_excluded, ("a", "b", "c"))
        self.assertFalse(cycle.snapshot().broken)
        cycle.observe_play("a")
        state = cycle.snapshot()
        self.assertTrue(state.broken)
        self.assertIsNone(state.hand)
        self.assertEqual(state.hand_excluded, ("b", "c"))

    def test_duplicate_window_heals_after_four_unique(self):
        cycle = CardCycle()
        for name in ("a", "b", "c", "a", "d", "e", "f", "g", "h"):
            cycle.observe_play(name)
        state = cycle.snapshot()
        self.assertFalse(state.broken)
        self.assertEqual(state.hand, ("a", "b", "c", "d"))
        self.assertEqual(state.hand_excluded, ("e", "f", "g", "h"))

    def test_ninth_card_does_not_stay_broken(self):
        cycle = CardCycle()
        for name in [f"c{i}" for i in range(8)]:
            cycle.observe_play(name)
        cycle.observe_play("extra")
        state = cycle.snapshot()
        self.assertFalse(state.broken)
        self.assertEqual(state.hand, ("c1", "c2", "c3", "c4"))
        self.assertIn("extra", state.known_cards)
        self.assertNotIn("c0", state.known_cards)

    def test_sync_observed_evolution_resets_charges(self):
        cycle = CardCycle({"skeletons": 2})
        cycle.observe_play("skeletons")
        cycle.observe_play("skeletons")
        self.assertIn("skeletons", cycle.snapshot().evolution_ready)
        cycle.sync_observed_evolution("skeletons")
        state = cycle.snapshot()
        self.assertEqual(state.evolution_charges["skeletons"], 0)
        self.assertNotIn("skeletons", state.evolution_ready)

    def test_evolution_cycles(self):
        one = CardCycle({"barbarians": 1})
        one.observe_play("barbarians")
        self.assertIn("barbarians", one.snapshot().evolution_ready)
        one.observe_play("barbarians")
        self.assertNotIn("barbarians", one.snapshot().evolution_ready)
        one.observe_play("barbarians")
        self.assertIn("barbarians", one.snapshot().evolution_ready)

        two = CardCycle({"skeletons": 2})
        two.observe_play("skeletons")
        self.assertNotIn("skeletons", two.snapshot().evolution_ready)
        two.observe_play("skeletons")
        self.assertEqual(two.snapshot().evolution_charges["skeletons"], 2)
        self.assertIn("skeletons", two.snapshot().evolution_ready)
        two.observe_play("skeletons")
        self.assertEqual(two.snapshot().evolution_charges["skeletons"], 0)


class SpellTests(unittest.TestCase):
    def test_unique_damage_becomes_a_play(self):
        belief = BeliefEngine(
            {"fireball": 4, "rocket": 6},
            damage_table={"fireball": 172, "rocket": 370},
        )
        name = belief.attribute_damage(0, 172)
        self.assertEqual(name, "fireball")
        self.assertEqual(belief.cycle_state().play_log, ("fireball",))
        self.assertAlmostEqual(belief.elixir.low, 1)

    def test_ambiguous_or_explained_damage_is_ignored(self):
        spells = SpellReconciler({"fireball": 100, "zap": 100})
        self.assertIsNone(spells.attribute_damage(100, False))
        self.assertIsNone(spells.attribute_damage(172, True))

    def test_projectile_same_frame_does_not_double_count(self):
        belief = BeliefEngine({"fireball": 4}, damage_table={"fireball": 172})
        engine = Engine(belief, WaitPolicy())
        obs = Observation(
            0,
            5,
            _hand(),
            projectiles=("fireball",),
            damages=(DamageEvent(172),),
        )
        engine.tick_observation(obs)
        self.assertEqual(belief.cycle_state().play_log, ("fireball",))
        engine.tick_observation(
            Observation(0.2, 5, _hand(), projectiles=("fireball",))
        )
        self.assertEqual(belief.cycle_state().play_log, ("fireball",))


class ImportBoundaryTests(unittest.TestCase):
    def test_estimator_does_not_import_runtime_stacks(self):
        root = Path(__file__).resolve().parents[1] / "src" / "cr_agent" / "estimator"
        banned = ("torch", "bettercam", "cv2", "numpy", "ctypes", "socket")
        for path in root.glob("*.py"):
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped.startswith(("import ", "from ")):
                    continue
                code = stripped.split("#", 1)[0]
                for name in banned:
                    self.assertNotIn(name, code, path.name)


if __name__ == "__main__":
    unittest.main()
