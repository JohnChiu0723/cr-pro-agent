import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.estimator.opponent_elixir import OpponentElixir, collapse_swarm_plays
from cr_agent.perception.detector import BAR_FOOT_OFFSET_PX, ColorBlobUnitDetector
from cr_agent.perception.hp_reader import DigitTemplateReader, estimate_tower_abs_hp
from cr_agent.policy.rule_policy import RulePolicy
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, UnitState
from cr_agent.state.tables import load_arena, load_catalog, resolve_card_name


ROOT = Path(__file__).resolve().parents[1]


def _hand(*slots):
    cards = [CardSlot(i, None, 0, False) for i in range(4)]
    for slot in slots:
        cards[slot.index] = slot
    return tuple(cards)


def _state(hand, units=(), elixir=6.0):
    return GameState(
        elapsed_s=0,
        phase=1,
        own_elixir=elixir,
        hand=hand,
        opponent_elixir=ElixirInterval(4, 6, 0, 0),
        opponent_cycle=empty_cycle(),
        units=tuple(units),
    )


def _record_dataset():
    script = ROOT / "scripts" / "record_dataset.py"
    spec = importlib.util.spec_from_file_location("record_dataset", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AliasAndCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(str(ROOT / "configs" / "cards.yaml"))
        cls.arena = load_arena(str(ROOT / "configs" / "arena_calibration.yaml"))

    def test_log_alias_and_prefixes(self):
        self.assertEqual(resolve_card_name("log"), "the_log")
        self.assertEqual(resolve_card_name("enemy_log_evo"), "the_log")
        self.assertEqual(resolve_card_name("skellies"), "skeletons")
        self.assertEqual(resolve_card_name("ally_skeletons_evo"), "skeletons")
        self.assertEqual(resolve_card_name("ice_golem"), "ice_golem")
        card = self.catalog.get("log")
        self.assertEqual(card.name, "the_log")
        self.assertEqual(card.travel_time_s, 1.8)
        self.assertEqual(self.catalog.crown_damage("log", 11), 75)
        self.assertIs(self.catalog.get("enemy_musketeer"), self.catalog.get("musketeer"))

    def test_full_catalog_keeps_combat_fields_and_swarm_counts(self):
        cards = self.catalog.cards
        self.assertGreaterEqual(len(cards), 110)
        self.assertEqual(self.catalog.get("fireball").crown_tower_damage, 172)
        self.assertFalse(self.catalog.get("poison").instant)
        self.assertEqual(self.catalog.get("hog_rider").move_speed, 2.4)
        self.assertEqual(self.catalog.get("hog_rider").attack_range, 0.8)
        self.assertEqual(self.catalog.evo_map()["skeletons"], 2)
        self.assertEqual(self.catalog.evo_map()["barbarians"], 1)
        self.assertEqual(self.catalog.get("skeleton_army").spawn_count, 15)
        self.assertEqual(self.catalog.get("goblin_gang").spawn_count, 6)
        self.assertEqual(self.catalog.get("three_musketeers").spawn_count, 3)
        self.assertEqual(self.catalog.get("skeletons").spawn_count, 3)
        self.assertEqual(self.catalog.get("knight").spawn_count, 1)
        self.assertEqual(self.catalog.get("elixir_golem").on_death_elixir, 4.0)
        self.assertEqual(self.catalog.get("elixir_golemite").on_death_elixir, 2.0)
        self.assertEqual(self.catalog.get("elixir_blob").on_death_elixir, 1.0)
        self.assertEqual(self.catalog.get("hog_rider").on_death_elixir, 0.0)
        self.assertTrue(self.catalog.get("skeleton_king").is_champion)
        self.assertFalse(self.catalog.get("knight").is_champion)
        for name in ("tower_princess", "cannoneer", "dagger_duchess"):
            troop = self.catalog.get(name)
            self.assertEqual(troop.kind, "tower_troop")
            self.assertFalse(troop.counts_as_play)
        cycles = set(self.catalog.evo_map().values())
        self.assertIn(1, cycles)
        self.assertIn(2, cycles)
        self.assertEqual(self.arena.tower_level, 11)
        self.assertEqual(self.arena.next_roi[0], 75)

    def test_mini_pekka_template_matches_shrunk_roi(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("需要 opencv")
        image = cv2.imread(str(ROOT / "assets" / "cards" / "mini_pekka.png"), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        left, top, right, bottom = (int(v) for v in self.arena.next_roi)
        self.assertEqual(image.shape[1], right - left)
        self.assertEqual(image.shape[0], bottom - top)

    def test_swarm_is_charged_once(self):
        plays = collapse_swarm_plays([("skeleton_army", None)] * 15, {"skeleton_army": 15})
        self.assertEqual(plays, [("skeleton_army", None)])
        elixir = OpponentElixir(10, 10)
        for name, _evolved in plays:
            elixir.observe_play(self.catalog.cost(name))
        self.assertAlmostEqual(elixir.low, 7)
        self.assertAlmostEqual(elixir.high, 7)


class UnknownCardTests(unittest.TestCase):
    def test_unknown_card_widens_interval_without_raising(self):
        elixir = OpponentElixir(4, 6)
        elixir.observe_unknown("brand_new_spirit")
        self.assertEqual((elixir.low, elixir.high), (0.0, 10.0))
        belief = BeliefEngine({"knight": 3})
        belief.observe_card(0, "brand_new_spirit")
        snap = belief.elixir_interval()
        self.assertEqual(snap.low, 0.0)
        self.assertEqual(snap.high, 10.0)
        self.assertEqual(belief.unknown_cards, 1)
        self.assertIn("brand_new_spirit", belief.cycle_state().play_log)


class TowerHpTests(unittest.TestCase):
    def test_absolute_hp_uses_level_curve(self):
        self.assertEqual(estimate_tower_abs_hp(1.0, "princess", 11), 3052)
        self.assertEqual(estimate_tower_abs_hp(1.0, "king", 11), 4824)
        self.assertEqual(estimate_tower_abs_hp(1.0, "ally_king", 11), 4824)
        self.assertEqual(
            estimate_tower_abs_hp(0.5, "ally_left", 12),
            round(3052 * (1.1 ** 1) * 0.5),
        )
        self.assertIsNone(DigitTemplateReader().read([[(0, 0, 0)]]))

    def test_digit_templates_read_1512(self):
        import numpy as np

        from cr_agent.perception.hp_reader import digit_band_roi

        reader = DigitTemplateReader()
        self.assertIn("1", reader.templates)
        self.assertIn("5", reader.templates)
        band = digit_band_roi((148, 187, 236, 198))
        self.assertEqual(band, (145, 168, 236, 187))
        glyphs = [reader.templates[digit][0] for digit in "1512"]
        gap = 2
        width = sum(glyph.shape[1] for glyph in glyphs) + gap * (len(glyphs) - 1) + 4
        height = max(glyph.shape[0] for glyph in glyphs) + 4
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        cursor = 2
        for glyph in glyphs:
            ink = glyph > 127
            canvas[2 : 2 + glyph.shape[0], cursor : cursor + glyph.shape[1]][ink] = (230, 220, 210)
            cursor += glyph.shape[1] + gap
        self.assertEqual(reader.read(canvas), 1512)
        frame = Path(__file__).resolve().parents[1] / "runs" / "live_b" / "overlay" / "f000001.jpg"
        if not frame.is_file():
            return
        import cv2

        image = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB)
        left, top, right, bottom = band
        self.assertEqual(reader.read(image[top:bottom, left:right]), 1512)


class ColorBlobTests(unittest.TestCase):
    def test_red_and_blue_bars_map_through_homography(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("需要 numpy")
        from cr_agent.state.tables import ArenaCalibration

        height, width = 80, 160
        image = np.full((height, width, 3), 90, dtype=np.uint8)
        image[18:22, 8:32] = (220, 40, 40)
        image[18:22, 32:40] = (18, 18, 22)
        image[40:44, 70:94] = (30, 80, 220)
        image[40:44, 94:102] = (18, 18, 22)
        image[50:54, 120:148] = (220, 40, 40)
        arena = ArenaCalibration(
            roi=(0, 0, width, height),
            slots=((0, 0), (1, 0), (2, 0), (3, 0)),
            next_slot=(0, 1),
            anchors={},
            homography=((0.1, 0, 0), (0, -0.1, 10), (0, 0, 1)),
            tower_rois={"enemy_left": (118, 48, 152, 56)},
        )
        units = ColorBlobUnitDetector(arena).detect_units(image)
        self.assertEqual(sorted(unit.side for unit in units), ["ally", "enemy"])
        enemy = next(unit for unit in units if unit.side == "enemy")
        ally = next(unit for unit in units if unit.side == "ally")
        expected = arena.screen_to_arena(24, 22 + BAR_FOOT_OFFSET_PX)
        self.assertAlmostEqual(enemy.x, expected[0], delta=0.4)
        self.assertAlmostEqual(enemy.y, expected[1], delta=0.4)
        self.assertGreater(enemy.hp_ratio, 0.6)
        self.assertLess(enemy.hp_ratio, 0.95)
        self.assertGreater(ally.hp_ratio, 0.6)
        for unit in units:
            self.assertGreaterEqual(unit.x, 0.0)
            self.assertLessEqual(unit.x, 18.0)
            self.assertGreaterEqual(unit.y, 0.0)
            self.assertLessEqual(unit.y, 32.0)

    def test_tower_level_badges_are_outside_the_unit_mask(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("需要 numpy")
        from cr_agent.perception.detector import (
            TOWER_BADGE_DOWN_PX,
            TOWER_BADGE_LEFT_PX,
            _tower_mask,
        )
        from cr_agent.state.tables import ArenaCalibration

        self.assertEqual(TOWER_BADGE_LEFT_PX, 28)
        self.assertEqual(TOWER_BADGE_DOWN_PX, 28)
        height, width = 240, 300
        rois = {
            "ally_left": (80, 30, 120, 38),
            "ally_right": (220, 30, 260, 38),
            "ally_king": (220, 110, 260, 118),
            "enemy_left": (80, 170, 120, 178),
            "enemy_right": (220, 170, 260, 178),
            "enemy_king": (140, 170, 180, 178),
        }
        arena = ArenaCalibration(
            roi=(0, 0, width, height),
            slots=((0, 0), (1, 0), (2, 0), (3, 0)),
            next_slot=(0, 1),
            anchors={},
            tower_rois=rois,
        )
        mask = _tower_mask(height, width, arena)
        self.assertEqual(len(rois), 6)
        for roi in rois.values():
            left, _top, _right, bottom = (int(v) for v in roi)
            badge_x = left - TOWER_BADGE_LEFT_PX
            badge_y = bottom + TOWER_BADGE_DOWN_PX - 1
            self.assertTrue(mask[badge_y, badge_x])
        self.assertFalse(mask[10, 10])
        image = np.full((height, width, 3), 90, dtype=np.uint8)
        image[58:62, 50:78] = (30, 80, 220)
        image[100:104, 50:78] = (30, 80, 220)
        units = ColorBlobUnitDetector(arena).detect_units(image)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0].side, "ally")
        self.assertEqual(units[0].name, "unknown")
        expected = arena.screen_to_arena(64, 104 + BAR_FOOT_OFFSET_PX)
        self.assertAlmostEqual(units[0].y, expected[1], delta=0.5)


class RulePolicyTests(unittest.TestCase):
    def test_defense_prefers_building_then_kite_then_ranged(self):
        threat = (UnitState("unknown", "unit", "enemy", 4.0, 10.0),)
        cannon = RulePolicy().choose(
            _state(_hand(CardSlot(0, "cannon", 3, True), CardSlot(1, "hog_rider", 4, True)), threat, elixir=10)
        )
        self.assertEqual(cannon.reason, "defend")
        self.assertEqual((cannon.target_x, cannon.target_y), (9.0, 10.5))
        self.assertEqual(cannon.card_slot, 0)
        spirit = RulePolicy().choose(
            _state(_hand(CardSlot(1, "ice_spirit", 1, True), CardSlot(0, "cannon", 3, True)), threat, elixir=2)
        )
        self.assertEqual(spirit.card_slot, 1)
        self.assertEqual((spirit.target_x, spirit.target_y), (9.0, 10.5))
        ranged = RulePolicy().choose(
            _state(_hand(CardSlot(2, "musketeer", 4, True)), threat, elixir=6)
        )
        self.assertEqual(ranged.reason, "defend_ranged")
        self.assertEqual((ranged.target_x, ranged.target_y), (5.0, 6.5))

    def test_high_elixir_plays_hog_or_cycles_behind_the_king(self):
        hog = RulePolicy().choose(
            _state(_hand(CardSlot(0, "hog_rider", 4, True), CardSlot(1, "skeletons", 1, True)), elixir=9.8)
        )
        self.assertEqual(hog.reason, "attack")
        self.assertEqual((hog.target_x, hog.target_y), (3.5, 15.5))
        cycle = RulePolicy().choose(_state(_hand(CardSlot(3, "skeletons", 1, True)), elixir=9.6))
        self.assertEqual(cycle.reason, "cycle")
        self.assertEqual(cycle.card_slot, 3)
        self.assertEqual((cycle.target_x, cycle.target_y), (9.0, 4.5))
        self.assertGreaterEqual(cycle.target_y, 4.5)

    def test_preset_drops_stay_in_front_of_the_king(self):
        from cr_agent.policy.rule_policy import (
            BEHIND_KING,
            BRIDGE_LEFT,
            BRIDGE_RIGHT,
            GOLD_DEFENSE,
            MIN_DEPLOY_Y,
            PRINCESS_REAR_LEFT,
            PRINCESS_REAR_RIGHT,
            SAFE_CYCLE,
        )

        points = (
            GOLD_DEFENSE,
            BRIDGE_LEFT,
            BRIDGE_RIGHT,
            BEHIND_KING,
            SAFE_CYCLE,
            PRINCESS_REAR_LEFT,
            PRINCESS_REAR_RIGHT,
        )
        self.assertEqual(MIN_DEPLOY_Y, 4.5)
        for point in points:
            self.assertGreaterEqual(point[1], MIN_DEPLOY_Y)
        self.assertNotEqual(BEHIND_KING, (9.0, 3.0))
        quiet = RulePolicy().choose(_state(_hand(CardSlot(0, "hog_rider", 4, True)), elixir=5))
        self.assertEqual(quiet.kind, "wait")
        far = RulePolicy().choose(
            _state(
                _hand(CardSlot(0, "hog_rider", 4, True)),
                (UnitState("unknown", "unit", "enemy", 14.0, 20.0),),
                elixir=9.8,
            )
        )
        self.assertEqual(far.reason, "attack")

    def test_unknown_and_off_list_cards_are_not_stuck_at_full_elixir(self):
        from cr_agent.policy.rule_policy import BRIDGE_LEFT, SAFE_CYCLE
        from cr_agent.state.tables import CardStats, Catalog

        unknown = RulePolicy().choose(_state(_hand(CardSlot(2, "unknown", 0, True)), elixir=9.6))
        self.assertEqual(unknown.kind, "play")
        self.assertEqual(unknown.card_slot, 2)
        self.assertEqual(unknown.reason, "cycle")
        self.assertEqual((unknown.target_x, unknown.target_y), SAFE_CYCLE)
        blank = RulePolicy().choose(_state(_hand(CardSlot(1, None, 0, True)), elixir=10))
        self.assertEqual(blank.card_slot, 1)
        self.assertEqual((blank.target_x, blank.target_y), SAFE_CYCLE)
        self.assertEqual(
            RulePolicy().choose(_state(_hand(CardSlot(1, "unknown", 0, False)), elixir=10)).kind,
            "wait",
        )
        self.assertEqual(
            RulePolicy().choose(_state(_hand(CardSlot(0, "unknown", 0, True)), elixir=9.5)).kind,
            "wait",
        )
        catalog = Catalog(
            {
                "knight": CardStats("knight", 3, "troop"),
                "arrows": CardStats("arrows", 3, "spell"),
            }
        )
        knight = RulePolicy(catalog).choose(_state(_hand(CardSlot(0, "knight", 3, True)), elixir=9.6))
        self.assertEqual(knight.card_slot, 0)
        self.assertEqual(knight.reason, "attack")
        self.assertEqual((knight.target_x, knight.target_y), BRIDGE_LEFT)
        spell = RulePolicy(catalog).choose(_state(_hand(CardSlot(3, "arrows", 3, True)), elixir=9.6))
        self.assertEqual(spell.kind, "play")
        self.assertEqual((spell.target_x, spell.target_y), SAFE_CYCLE)
        plain = RulePolicy().choose(_state(_hand(CardSlot(0, "knight", 3, True)), elixir=9.6))
        self.assertEqual(plain.kind, "play")
        self.assertEqual((plain.target_x, plain.target_y), SAFE_CYCLE)
        hog = RulePolicy().choose(
            _state(
                _hand(CardSlot(0, "unknown", 0, True), CardSlot(1, "hog_rider", 4, True)),
                elixir=9.6,
            )
        )
        self.assertEqual(hog.card_slot, 1)
        self.assertEqual(hog.reason, "attack")

    def test_river_threat_includes_y_17_5_and_unknown_can_defend(self):
        from cr_agent.policy.rule_policy import THREAT_Y

        self.assertEqual(THREAT_Y, 17.5)
        princess = (UnitState("princess", "unit", "enemy", 14.0, 17.5),)
        ranged = RulePolicy().choose(
            _state(
                _hand(CardSlot(0, "unknown", 0, True), CardSlot(2, "musketeer", 4, True)),
                princess,
                elixir=6,
            )
        )
        self.assertEqual(ranged.card_slot, 2)
        self.assertEqual(ranged.reason, "defend_ranged")
        self.assertEqual((ranged.target_x, ranged.target_y), (13.0, 6.5))
        edge = RulePolicy().choose(
            _state(
                _hand(CardSlot(0, "cannon", 3, True)),
                (UnitState("magic_archer", "unit", "enemy", 4.0, 15.0),),
                elixir=4,
            )
        )
        self.assertEqual(edge.reason, "defend")
        self.assertEqual((edge.target_x, edge.target_y), (9.0, 10.5))
        unknown = RulePolicy().choose(
            _state(
                _hand(CardSlot(3, "unknown", 0, True), CardSlot(1, "musketeer", 4, True)),
                (UnitState("x_bow", "building", "enemy", 3.5, 17.5),),
                elixir=2,
            )
        )
        self.assertEqual(unknown.card_slot, 3)
        self.assertEqual(unknown.reason, "defend")
        self.assertEqual((unknown.target_x, unknown.target_y), (9.0, 10.5))
        beyond = RulePolicy().choose(
            _state(
                _hand(CardSlot(0, "hog_rider", 4, True)),
                (UnitState("mortar", "building", "enemy", 3.5, 17.6),),
                elixir=9.8,
            )
        )
        self.assertEqual(beyond.reason, "attack")


class ReplayLabelTests(unittest.TestCase):
    def test_play_is_paired_one_second_later(self):
        module = _record_dataset()

        def frame(time_s, ready, elixir, allies):
            return {
                "time_s": time_s,
                "ready": [ready, False, False, False],
                "names": ["hog_rider", None, None, None],
                "costs": [4, 0, 0, 0],
                "elixir": elixir,
                "allies": allies,
            }

        hog = {"name": "hog_rider", "x": 3.5, "y": 15.5, "category": "unit"}
        labels = module.label_timeline(
            [
                frame(0.0, True, 8.0, []),
                frame(1.0, False, 4.0, []),
                frame(2.0, False, 4.3, [hog]),
            ]
        )
        self.assertEqual(labels[0].kind, "wait")
        self.assertEqual(labels[1].kind, "play")
        self.assertEqual(labels[1].card_slot, 0)
        self.assertEqual(labels[1].target_x, 3.5)
        self.assertEqual(labels[1].target_y, 15.5)
        self.assertEqual(labels[2].kind, "wait")
        early = module.label_timeline(
            [
                frame(0.0, True, 8.0, []),
                frame(1.0, False, 4.0, []),
                frame(1.3, False, 4.1, [hog]),
            ]
        )
        self.assertTrue(all(item.kind == "wait" for item in early))
        spell = {"name": "fireball", "x": 9.0, "y": 22.0, "category": "spell_projectile"}
        fired = module.label_timeline(
            [
                {
                    "time_s": 0.0,
                    "ready": [True, False, False, False],
                    "names": ["fireball", None, None, None],
                    "costs": [4, 0, 0, 0],
                    "elixir": 8.0,
                    "allies": [],
                },
                {
                    "time_s": 0.5,
                    "ready": [False, False, False, False],
                    "names": ["fireball", None, None, None],
                    "costs": [4, 0, 0, 0],
                    "elixir": 4.0,
                    "allies": [],
                },
                {
                    "time_s": 1.5,
                    "ready": [False, False, False, False],
                    "names": ["fireball", None, None, None],
                    "costs": [4, 0, 0, 0],
                    "elixir": 4.4,
                    "allies": [spell],
                },
            ]
        )
        self.assertEqual(fired[1].kind, "play")
        self.assertEqual((fired[1].target_x, fired[1].target_y), (9.0, 22.0))


if __name__ == "__main__":
    unittest.main()
