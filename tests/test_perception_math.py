import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.loop.engine import Engine
from cr_agent.perception.detector import ClassSpec, Detection, decode_yolo, mask_non_battlefield, names_read_as, specs_from_names, suppress_overlaps
from cr_agent.perception.hp_reader import hp_ratio
from cr_agent.perception.hud_reader import elixir_from_image, is_ready
from cr_agent.perception.tracks import DeploymentTracker
from cr_agent.policy.base import WaitPolicy
from cr_agent.policy.bc_policy import GLOBAL_DIM, MAX_UNITS, UNIT_DIM, featurize
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, UnitState
from cr_agent.state.tables import ArenaCalibration
from cr_agent.estimator.card_cycle import empty_cycle


def _solid(width, height, color):
    return [[color for _ in range(width)] for _ in range(height)]


def _paint_columns(width, height, filled, color, empty=(20, 20, 20)):
    return [
        [color if x < filled else empty for x in range(width)]
        for _ in range(height)
    ]


class VisionMathTests(unittest.TestCase):
    def test_elixir_quantizes_to_a_tenth(self):
        image = _paint_columns(100, 4, 33, (230, 40, 180))
        self.assertEqual(elixir_from_image(image), 3.3)
        self.assertEqual(elixir_from_image(_solid(20, 4, (20, 20, 20))), None)

    def test_elixir_bridges_a_two_column_gap(self):
        row = []
        for x in range(100):
            row.append((230, 40, 180) if x <= 20 or 23 <= x <= 50 else (20, 20, 20))
        image = [row[:] for _ in range(4)]
        self.assertEqual(elixir_from_image(image), 5.1)

    def test_hp_ratio_and_ready_saturation(self):
        self.assertAlmostEqual(hp_ratio(_paint_columns(10, 4, 7, (30, 80, 220), empty=(18, 18, 22))), 0.7)
        self.assertIsNone(hp_ratio(_solid(8, 4, (20, 20, 20))))
        self.assertIsNone(hp_ratio(_solid(12, 8, (230, 190, 40))))
        self.assertTrue(is_ready(_solid(6, 6, (220, 40, 40))))
        self.assertFalse(is_ready(_solid(6, 6, (128, 128, 128))))
        veiled = _solid(40, 48, (140, 140, 140))
        for y in range(12, 30):
            for x in range(14, 26):
                veiled[y][x] = (245, 245, 245)
        self.assertFalse(is_ready(veiled))
        self.assertFalse(is_ready(_solid(40, 48, (30, 90, 210))))
        self.assertFalse(is_ready(_solid(40, 48, (70, 170, 60))))

    def test_subtile_mapping_and_homography_roundtrip(self):
        linear = ArenaCalibration(
            roi=(0, 0, 180, 320),
            slots=((0, 0), (1, 0), (2, 0), (3, 0)),
            next_slot=(0, 1),
            anchors={},
        )
        self.assertEqual(linear.screen_to_arena(15, 297.5), (1.5, 2.25))
        back = linear.arena_to_screen(1.5, 2.25)
        self.assertAlmostEqual(back[0], 15)
        self.assertAlmostEqual(back[1], 297.5)
        mapped = ArenaCalibration(
            roi=(0, 0, 180, 320),
            slots=((0, 0), (1, 0), (2, 0), (3, 0)),
            next_slot=(0, 1),
            anchors={},
            homography=((0.1, 0, 0), (0, -0.1, 10), (0, 0, 1)),
        )
        self.assertEqual(mapped.screen_to_arena(15, 20), (1.5, 8))
        restored = mapped.arena_to_screen(1.5, 8)
        self.assertAlmostEqual(restored[0], 15, places=6)
        self.assertAlmostEqual(restored[1], 20, places=6)

    def test_yolo_foot_is_not_snapped_to_a_tile(self):
        classes = [ClassSpec("hog_rider", "unit"), ClassSpec("fireball", "spell_projectile", air=True)]
        found = decode_yolo([(0.25, 0.40, 0.10, 0.20, 0.9, 0)], classes, side="enemy")
        self.assertAlmostEqual(found[0].foot_y_norm, 0.50)
        spell = decode_yolo([(0.25, 0.40, 0.10, 0.20, 0.9, 1)], classes)
        self.assertAlmostEqual(spell[0].foot_y_norm, 0.40)
        self.assertEqual(spell[0].category, "spell_projectile")
        sided = decode_yolo(
            [(0.2, 0.2, 0.1, 0.2, 0.8, 0)],
            [ClassSpec("enemy_evo_skeletons", "evolution")],
        )
        self.assertEqual(sided[0].name, "skeletons")
        self.assertEqual(sided[0].side, "enemy")
        self.assertTrue(sided[0].evolved)

    def test_princess_card_is_kept_when_the_tower_has_its_own_class(self):
        # 實戰：公主走在場上，卻被當成公主塔丟掉，AI 收不到。
        row = (0.50, 0.40, 0.10, 0.10, 0.90)
        live = specs_from_names({0: "enemy_princess", 1: "enemy_tower_princess"})
        self.assertEqual([(d.name, d.side) for d in decode_yolo([(*row, 0), (*row, 1)], live)], [("princess", "enemy")])
        self.assertEqual(decode_yolo([(*row, 0)], specs_from_names(["princess", "hog_rider"])), [])

    def test_names_a_version_always_mixes_up_are_read_back(self):
        # 第 11 版的練習圖把吹箭哥布林標成可疑草叢，實戰同一隻的名字來回跳。
        names = {0: "enemy_suspicious_bush", 1: "enemy_dart_goblin", 2: "ally_suspicious_bush"}
        specs = specs_from_names(names_read_as(names, {"enemy_suspicious_bush": "enemy_dart_goblin"}))
        row = (0.50, 0.40, 0.10, 0.10, 0.90)
        self.assertEqual([(d.name, d.side) for d in decode_yolo([(*row, 0)], specs)], [("dart_goblin", "enemy")])
        self.assertEqual([(d.name, d.side) for d in decode_yolo([(*row, 2)], specs)], [("suspicious_bush", "ally")])
        with self.assertRaises(ValueError):
            names_read_as(names, {"enemy_bush": "enemy_dart_goblin"})

    def test_defense_towers_are_dropped_and_hud_is_masked(self):
        import numpy as np

        classes = [
            ClassSpec("enemy_tower_princess", "unit"),
            ClassSpec("ally_cannoneer", "unit"),
            ClassSpec("dagger_duchess", "tower_troop"),
            ClassSpec("ally_musketeer", "unit"),
        ]
        found = decode_yolo(
            [
                (0.50, 0.20, 0.10, 0.10, 0.99, 0),
                (0.20, 0.80, 0.10, 0.10, 0.99, 1),
                (0.80, 0.20, 0.10, 0.10, 0.99, 2),
                (0.40, 0.50, 0.10, 0.20, 0.40, 3),
                (0.40, 0.50, 0.10, 0.20, 0.80, 3),
            ],
            classes,
            threshold=0.50,
        )
        self.assertEqual([item.name for item in found], ["musketeer"])
        self.assertEqual(found[0].side, "ally")
        image = np.full((1280, 720, 3), 255, dtype=np.uint8)
        masked = mask_non_battlefield(image)
        self.assertEqual(int(image[0, 0, 0]), 255)
        self.assertEqual(int(masked[0].max()), 0)
        self.assertEqual(int(masked[65].max()), 0)
        self.assertEqual(int(masked[66].min()), 255)
        self.assertEqual(int(masked[1014].min()), 255)
        self.assertEqual(int(masked[1015].max()), 0)
        self.assertEqual(int(masked[1279].max()), 0)


class TrackTests(unittest.TestCase):
    def test_same_unit_is_one_deployment(self):
        tracker = DeploymentTracker()
        hog = UnitState("hog_rider", "unit", "enemy", 4.0, 20.0)
        _, fresh = tracker.update([hog])
        self.assertEqual(len(fresh), 1)
        _, again = tracker.update([UnitState("hog_rider", "unit", "enemy", 4.4, 19.6)])
        self.assertEqual(again, [])
        _, other = tracker.update(
            [
                UnitState("hog_rider", "unit", "enemy", 4.6, 19.2),
                UnitState("musketeer", "unit", "enemy", 8.0, 22.0),
            ]
        )
        self.assertEqual([unit.name for unit in other], ["musketeer"])

    def test_engine_counts_a_new_enemy_once(self):
        belief = BeliefEngine({"hog_rider": 4})
        engine = Engine(belief, WaitPolicy())
        hog = UnitState("hog_rider", "unit", "enemy", 4.0, 20.0)
        engine.tracker.update([])
        _, fresh = engine.tracker.update([hog])
        engine.belief.observe_card(1.0, fresh[0].name)
        _, again = engine.tracker.update([UnitState("hog_rider", "unit", "enemy", 4.3, 19.5)])
        self.assertEqual(again, [])
        self.assertEqual(belief.cycle_state().play_log, ("hog_rider",))
        self.assertLess(belief.elixir.low, 5)


class FeatureTests(unittest.TestCase):
    def test_feature_widths(self):
        state = GameState(
            elapsed_s=10,
            phase=1,
            own_elixir=5.5,
            hand=tuple(CardSlot(i, "hog_rider" if i == 0 else None, 4 if i == 0 else 0, i == 0) for i in range(4)),
            opponent_elixir=ElixirInterval(3, 7, 0.5, 0),
            opponent_cycle=empty_cycle(),
            units=(UnitState("hog_rider", "unit", "enemy", 4.5, 12.25, 0.5),),
        )
        features = featurize(state, {"hog_rider": 1})
        self.assertEqual(len(features["units"]), MAX_UNITS * UNIT_DIM)
        self.assertEqual(len(features["mask"]), MAX_UNITS)
        self.assertEqual(len(features["globals"]), GLOBAL_DIM)
        self.assertEqual(features["hand_ids"][0], 1)
        self.assertAlmostEqual(features["units"][0], 4.5 / 18)


class CalibrationImageTests(unittest.TestCase):
    def test_screenshot_resize_and_overlay_readings(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("需要 opencv 與 numpy")
        import importlib.util
        import tempfile

        from cr_agent.perception.capture import ImageOrVideoSource

        script = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_roi.py"
        spec = importlib.util.spec_from_file_location("calibrate_roi", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        image = np.zeros((800, 400, 3), dtype=np.uint8)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        with tempfile.TemporaryDirectory() as folder:
            shot = Path(folder) / "shot.png"
            out = Path(folder) / "overlay.png"
            cv2.imwrite(str(shot), bgr)
            frame = ImageOrVideoSource(str(shot)).grab()
            self.assertEqual((frame.width, frame.height), (720, 1280))
            rgb = np.asarray(frame.image)
            config = Path(__file__).resolve().parents[1] / "configs" / "arena_calibration.yaml"
            spec.loader.exec_module(module)
            arena = module.load_arena(str(config))
            left, top, right, bottom = [int(v) for v in arena.elixir_roi]
            mid = left + (right - left) // 2
            rgb[top:bottom, left:mid] = (230, 40, 180)
            h0 = [int(v) for v in arena.hand_rois[0]]
            h1 = [int(v) for v in arena.hand_rois[1]]
            rgb[h0[1]:h0[3], h0[0]:h0[2]] = (220, 40, 40)
            rgb[h1[1]:h1[3], h1[0]:h1[2]] = (128, 128, 128)
            bar = [int(v) for v in arena.tower_rois["ally_left"]]
            split = bar[0] + int((bar[2] - bar[0]) * 0.8)
            rgb[bar[1]:bar[3], bar[0]:split] = (30, 80, 220)
            rgb[bar[1]:bar[3], split:bar[2]] = (18, 18, 22)
            painted = Path(folder) / "painted.png"
            cv2.imwrite(str(painted), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            config = Path(__file__).resolve().parents[1] / "configs" / "arena_calibration.yaml"
            readings = module.calibrate(str(painted), str(config), str(out))
            self.assertTrue(out.is_file())
            self.assertEqual(readings["own_elixir"], 5.0)
            self.assertTrue(readings["hands_ready"][0])
            self.assertFalse(readings["hands_ready"][1])
            self.assertAlmostEqual(readings["towers"]["ally_left"], 0.8, delta=0.02)


class ViewportAndCardTests(unittest.TestCase):
    def test_viewport_crop_happens_before_resize(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("需要 numpy")
        from cr_agent.perception.capture import prepare_window_image

        image = np.zeros((200, 120, 3), dtype=np.uint8)
        image[:, :] = (12, 12, 12)
        image[30:170, 20:100] = (210, 20, 20)
        cropped = prepare_window_image(image, (20, 30, 100, 170))
        squashed = prepare_window_image(image, None)
        self.assertEqual(cropped.shape, (1280, 720, 3))
        self.assertGreater(int(cropped[0, 360, 0]), 150)
        self.assertLess(int(squashed[0, 360, 0]), 40)

    def test_template_classifier_matches_color_and_gray(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("需要 opencv 與 numpy")
        import tempfile

        from cr_agent.perception.hud_reader import TemplateCardClassifier

        def pattern(kind: str):
            image = np.zeros((24, 24, 3), dtype=np.uint8)
            if kind == "fireball":
                image[:, :12] = (220, 40, 40)
                image[6:18, 4:10] = (250, 210, 30)
            else:
                image[:12, :] = (30, 40, 220)
                image[2:10, 14:22] = (30, 210, 70)
            return image

        def gray(image):
            luma = (
                0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
            ).astype(np.uint8)
            return np.stack([luma, luma, luma], axis=2)

        fireball = pattern("fireball")
        hog = pattern("hog")
        with tempfile.TemporaryDirectory() as folder:
            empty = TemplateCardClassifier(folder)
            self.assertIsNone(empty.identify(fireball))
            folder_path = Path(folder)
            cv2.imwrite(str(folder_path / "fireball.png"), cv2.cvtColor(fireball, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(folder_path / "hog_rider.png"), cv2.cvtColor(hog, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(folder_path / "unlabeled_slot_0.png"), cv2.cvtColor(hog, cv2.COLOR_RGB2BGR))
            loaded = TemplateCardClassifier(folder)
            self.assertEqual(set(loaded.templates), {"fireball", "hog_rider"})
            self.assertEqual(loaded.identify(fireball), "fireball")
            self.assertEqual(loaded.identify(gray(fireball)), "fireball")
            self.assertEqual(loaded.identify(hog), "hog_rider")
            noise = np.random.default_rng(0).integers(0, 255, (24, 24, 3), dtype=np.uint8)
            self.assertEqual(loaded.identify(noise), "unknown")


class OverlapTests(unittest.TestCase):
    def test_cross_class_overlap_keeps_the_higher_score(self):
        giant = Detection("giant", "unit", "enemy", 0.8, 0.2, 0.4, (0.10, 0.30, 0.20, 0.20))
        king = Detection("skeleton_king", "unit", "enemy", 0.6, 0.2, 0.4, (0.12, 0.32, 0.20, 0.20))
        other = Detection("spear_goblins", "unit", "enemy", 0.7, 0.6, 0.5, (0.55, 0.45, 0.08, 0.06))
        kept = suppress_overlaps([king, other, giant])
        names = sorted(item.name for item in kept)
        self.assertEqual(names, ["giant", "spear_goblins"])


if __name__ == "__main__":
    unittest.main()
