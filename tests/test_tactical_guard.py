import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.policy.base import WaitPolicy
from cr_agent.policy.tactical_guard import TacticalGuard
from cr_agent.state.schemas import (
    CardSlot,
    ElixirInterval,
    GameState,
    TowerState,
    UnitState,
    play_action,
)
from cr_agent.state.tables import CardStats, Catalog


class Scripted:
    def __init__(self, command):
        self.command = command

    def choose(self, state):
        del state
        return self.command


def _catalog():
    return Catalog(
        {
            "fireball": CardStats("fireball", 4, "spell", crown_tower_damage=200),
            "log": CardStats("log", 2, "spell", crown_tower_damage=80),
            "zap": CardStats("zap", 2, "spell", crown_tower_damage=40),
            "poison": CardStats("poison", 4, "spell", crown_tower_damage=180, instant=False),
            "ice_spirit": CardStats("ice_spirit", 1, "troop"),
            "cannon": CardStats("cannon", 3, "building"),
            "musketeer": CardStats("musketeer", 4, "troop"),
            "hog_rider": CardStats("hog_rider", 4, "troop", hit_damage_l11=100, hit_speed=1.0),
        }
    )


def _hand(name, cost, ready=True):
    slots = [CardSlot(i, None, 0, False) for i in range(4)]
    slots[0] = CardSlot(0, name, cost, ready)
    return tuple(slots)


def _state(hand, towers, units=(), elixir=6.0):
    belief = BeliefEngine({})
    return GameState(
        elapsed_s=0,
        phase=1,
        own_elixir=elixir,
        hand=hand,
        opponent_elixir=belief.elixir_interval(),
        opponent_cycle=empty_cycle(),
        units=tuple(units),
        towers=towers,
    )


ANCHORS = {
    "enemy_left_princess": (3.5, 26.5),
    "enemy_right_princess": (14.5, 26.5),
    "enemy_king": (9.0, 30.0),
    "kite_left": (5.5, 8.0),
    "kite_right": (12.5, 8.0),
    "building_left": (4.0, 11.5),
    "building_right": (14.0, 11.5),
}


def _guard(inner):
    return TacticalGuard(
        inner,
        _catalog(),
        ANCHORS,
        kite_cards={"ice_spirit"},
        building_cards={"cannon"},
    )


class LethalTests(unittest.TestCase):
    def test_spell_takes_over_when_it_kills(self):
        towers = {"enemy_left": TowerState(hp=160, hp_ratio=0.2)}
        state = _state(_hand("fireball", 4), towers)
        action = _guard(WaitPolicy()).choose(state)
        self.assertEqual(action.kind, "play")
        self.assertEqual(action.target_x, 3.5)
        self.assertEqual(action.target_y, 26.5)
        self.assertTrue(action.reason.startswith("lethal:"))

    def test_short_damage_and_threat_do_not_take_over(self):
        inner = Scripted(play_action(0, 4.25, 11.75))
        short = _state(_hand("fireball", 4), {"enemy_left": TowerState(hp=250)})
        kept = _guard(inner).choose(short)
        self.assertEqual(kept.target_x, 4.25)
        self.assertEqual(kept.target_y, 11.75)
        threatened = _state(
            _hand("fireball", 4),
            {"enemy_left": TowerState(hp=160)},
            units=(UnitState("hog_rider", "unit", "enemy", 4.0, 4.0),),
        )
        held = _guard(inner).choose(threatened)
        self.assertEqual(held.reason, "")
        self.assertEqual(held.target_x, 4.25)

    def test_two_spells_combo_and_damage_race(self):
        slots = [CardSlot(i, None, 0, False) for i in range(4)]
        slots[0] = CardSlot(0, "fireball", 4, True)
        slots[1] = CardSlot(1, "log", 2, True)
        catalog = Catalog(
            {
                "fireball": CardStats("fireball", 4, "spell", crown_tower_damage=100, travel_time_s=1.1),
                "log": CardStats("log", 2, "spell", crown_tower_damage=80, travel_time_s=1.8),
                "hog_rider": CardStats("hog_rider", 4, "troop", hit_damage_l11=100, hit_speed=1.0),
            }
        )
        guard = TacticalGuard(WaitPolicy(), catalog, ANCHORS)
        combo = guard.choose(
            _state(tuple(slots), {"enemy_left": TowerState(hp=150)}, elixir=6)
        )
        self.assertEqual(combo.card_slot, 1)
        self.assertEqual(combo.reason, "lethal:fireball+log:enemy_left")
        light = guard.choose(
            _state(
                _hand("fireball", 4),
                {
                    "enemy_left": TowerState(hp=90),
                    "ally_left": TowerState(hp=400),
                },
                units=(UnitState("hog_rider", "unit", "enemy", 4.0, 4.0),),
                elixir=6,
            )
        )
        self.assertTrue(light.reason.startswith("lethal:"))
        heavy = guard.choose(
            _state(
                _hand("fireball", 4),
                {
                    "enemy_left": TowerState(hp=90),
                    "ally_left": TowerState(hp=100),
                },
                units=(UnitState("hog_rider", "unit", "enemy", 4.0, 4.0),),
                elixir=6,
            )
        )
        self.assertEqual(heavy.kind, "wait")
        far = guard.choose(
            _state(
                _hand("fireball", 4),
                {
                    "enemy_left": TowerState(hp=90),
                    "ally_left": TowerState(hp=100),
                },
                units=(UnitState("hog_rider", "unit", "enemy", 4.0, 20.0),),
                elixir=6,
            )
        )
        self.assertTrue(far.reason.startswith("lethal:"))

    def test_slow_spell_leads_and_far_unit_is_ignored(self):
        from cr_agent.policy.tactical_guard import attack_window

        self.assertEqual(attack_window(0.4, 1.5, 1.0, 1.5), 1.5)
        self.assertAlmostEqual(attack_window(1.75, 1.5, 1.0, 1.5), 1.0)
        self.assertEqual(attack_window(4.0, 1.5, 1.0, 1.5), 0.0)
        slots = [CardSlot(i, None, 0, False) for i in range(4)]
        slots[0] = CardSlot(0, "fireball", 4, True)
        slots[1] = CardSlot(1, "log", 2, True)
        catalog = Catalog(
            {
                "fireball": CardStats("fireball", 4, "spell", crown_tower_damage=100, travel_time_s=2.0),
                "log": CardStats("log", 2, "spell", crown_tower_damage=80, travel_time_s=0.2),
                "hog_rider": CardStats(
                    "hog_rider",
                    4,
                    "troop",
                    hit_damage_l11=100,
                    hit_speed=1.0,
                    move_speed=1.5,
                    attack_range=1.0,
                ),
            }
        )
        guard = TacticalGuard(WaitPolicy(), catalog, ANCHORS)
        slow_first = guard.choose(
            _state(tuple(slots), {"enemy_left": TowerState(hp=150)}, elixir=6)
        )
        self.assertEqual(slow_first.card_slot, 0)
        self.assertEqual(slow_first.reason, "lethal:fireball+log:enemy_left")
        close = guard.choose(
            _state(
                _hand("fireball", 4),
                {"enemy_left": TowerState(hp=90), "ally_left": TowerState(hp=120)},
                units=(UnitState("hog_rider", "unit", "enemy", 3.5, 3.75),),
                elixir=6,
            )
        )
        self.assertTrue(close.reason.startswith("lethal:"))
        distant = guard.choose(
            _state(
                _hand("fireball", 4),
                {"enemy_left": TowerState(hp=90), "ally_left": TowerState(hp=30)},
                units=(UnitState("hog_rider", "unit", "enemy", 4.0, 14.0),),
                elixir=6,
            )
        )
        self.assertTrue(distant.reason.startswith("lethal:"))

    def test_poison_is_not_an_instant_execute(self):
        state = _state(_hand("poison", 4), {"enemy_left": TowerState(hp=10)})
        self.assertEqual(_guard(WaitPolicy()).choose(state).kind, "wait")

    def test_level_scales_from_level_11(self):
        damage_11 = _catalog().crown_damage("fireball", 11)
        damage_12 = _catalog().crown_damage("fireball", 12)
        self.assertEqual(damage_11, 200)
        self.assertEqual(damage_12, round(220))


class GeometryTests(unittest.TestCase):
    def test_nearby_kite_snaps_and_far_point_stays(self):
        enemy = (UnitState("hog_rider", "unit", "enemy", 4.0, 12.0),)
        near = _guard(Scripted(play_action(0, 5.7, 8.1))).choose(
            _state(_hand("ice_spirit", 1), {}, enemy, elixir=2)
        )
        self.assertEqual((near.target_x, near.target_y), (5.5, 8.0))
        far = _guard(Scripted(play_action(0, 14.0, 8.0))).choose(
            _state(_hand("ice_spirit", 1), {}, enemy, elixir=2)
        )
        self.assertEqual((far.target_x, far.target_y), (14.0, 8.0))

    def test_building_snap_and_spell_does_not_spread(self):
        enemy = (UnitState("hog_rider", "unit", "enemy", 3.0, 14.0),)
        snapped = _guard(Scripted(play_action(0, 4.2, 11.4))).choose(
            _state(_hand("cannon", 3), {}, enemy, elixir=4)
        )
        self.assertEqual((snapped.target_x, snapped.target_y), (4.0, 11.5))
        ally = (UnitState("knight", "unit", "ally", 6.0, 10.0),)
        spell = _guard(Scripted(play_action(0, 6.1, 10.0))).choose(
            _state(_hand("zap", 2), {}, ally, elixir=3)
        )
        self.assertEqual((spell.target_x, spell.target_y), (6.1, 10.0))

    def test_clumped_troop_is_pushed_on_a_float(self):
        ally = (UnitState("knight", "unit", "ally", 6.0, 10.0),)
        action = _guard(Scripted(play_action(0, 6.2, 10.0))).choose(
            _state(_hand("musketeer", 4), {}, ally, elixir=5)
        )
        self.assertEqual(action.reason, "spread")
        self.assertNotEqual(action.target_x, 6.2)
        self.assertIsInstance(action.target_x, float)

    def test_spread_cannot_place_a_troop_on_the_king(self):
        ally = (UnitState("knight", "unit", "ally", 9.2, 5.2),)
        action = _guard(Scripted(play_action(0, 9.0, 4.6, reason="cycle"))).choose(
            _state(_hand("musketeer", 4), {}, ally, elixir=5)
        )
        self.assertEqual(action.reason, "spread")
        self.assertGreaterEqual(action.target_y, 4.5)
        self.assertNotEqual((round(action.target_x, 1), round(action.target_y, 1)), (8.6, 1.8))
        spell = _guard(Scripted(play_action(0, 9.0, 3.0))).choose(_state(_hand("zap", 2), {}, elixir=3))
        self.assertEqual((spell.target_x, spell.target_y), (9.0, 3.0))


class YamlTests(unittest.TestCase):
    def test_shipped_fireball_table(self):
        try:
            from cr_agent.state.tables import load_catalog
        except Exception as exc:  # pragma: no cover
            self.skipTest(str(exc))
        root = Path(__file__).resolve().parents[1]
        try:
            catalog = load_catalog(str(root / "configs" / "cards.yaml"))
            from cr_agent.state.tables import load_arena

            arena = load_arena(str(root / "configs" / "arena_calibration.yaml"))
        except RuntimeError as exc:
            self.skipTest(str(exc))
        self.assertEqual(catalog.crown_damage("fireball", 11), 172)
        self.assertEqual(catalog.crown_damage("log", 11), 75)
        self.assertEqual(catalog.crown_damage("rocket", 11), 370)
        self.assertIsNone(catalog.crown_damage("poison", 11))
        self.assertIsNone(catalog.get("fireball").crown_tower_ratio)
        self.assertEqual(catalog.get("log").travel_time_s, 1.8)
        self.assertEqual(catalog.get("hog_rider").move_speed, 2.4)
        self.assertEqual(catalog.get("hog_rider").attack_range, 0.8)
        self.assertEqual(arena.viewport_crop, (0.0, 40.0, 720.0, 1320.0))
        self.assertEqual(catalog.evo_map()["skeletons"], 2)
        self.assertEqual(len(arena.slots), 4)
        self.assertIsInstance(arena.screen_to_arena(200, 400)[0], float)


if __name__ == "__main__":
    unittest.main()
