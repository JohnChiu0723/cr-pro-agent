import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.loop.engine import Engine
from cr_agent.perception.detector import (
    FAINT_CONFIDENCE,
    YOLODetector,
    select_detector,
)
from cr_agent.policy.base import WaitPolicy
from cr_agent.policy.bc_policy import (
    CYCLE_LEN,
    UNIT_DIM,
    BCPolicy,
    build_net,
    coerce_unit_flat,
    collate_features,
    featurize,
)
from cr_agent.policy.rule_policy import RulePolicy
from cr_agent.policy.tactical_guard import TacticalGuard
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, UnitState, play_action
from cr_agent.state.tables import CardStats, Catalog


def _load_script(filename: str, module_name: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _blank_hand():
    return tuple(CardSlot(i, None, 0, False) for i in range(4))


def _state(units=(), elixir=6.0, elapsed=12.0):
    hand = list(_blank_hand())
    hand[0] = CardSlot(0, "hog_rider", 4, True)
    return GameState(
        elapsed_s=elapsed,
        phase=1,
        own_elixir=elixir,
        hand=tuple(hand),
        opponent_elixir=ElixirInterval(3, 7, 0.2, 0),
        opponent_cycle=empty_cycle(),
        units=tuple(units),
        screen="battle",
    )


def _catalog():
    return Catalog(
        {
            "hog_rider": CardStats("hog_rider", 4, "troop"),
            "ice_spirit": CardStats("ice_spirit", 1, "troop"),
            "musketeer": CardStats("musketeer", 4, "troop"),
            "fireball": CardStats("fireball", 4, "spell", crown_tower_damage=200),
        }
    )


class FeatureLayoutTests(unittest.TestCase):
    def test_unit_vector_carries_card_id_and_legacy_rows_still_fit(self):
        state = _state((UnitState("hog_rider", "unit", "enemy", 4.5, 12.25, 0.5, evolved=True),))
        features = featurize(state, {"hog_rider": 1})
        self.assertAlmostEqual(features["units"][0], 4.5 / 18)
        self.assertAlmostEqual(features["units"][4], 1.0)
        self.assertAlmostEqual(features["units"][5], 1.0)
        self.assertEqual(features["unit_ids"][0], 1)
        self.assertEqual(len(features["cycle_ids"]), CYCLE_LEN)
        legacy = [0.0] * (32 * 8)
        legacy[0] = 0.3
        legacy[4] = 0.7
        coerced = coerce_unit_flat(legacy)
        self.assertEqual(len(coerced), 32 * UNIT_DIM)
        self.assertAlmostEqual(coerced[0], 0.3)
        self.assertAlmostEqual(coerced[4], 0.0)
        self.assertAlmostEqual(coerced[5], 0.7)


class BCPolicyTests(unittest.TestCase):
    def test_save_load_and_forward(self):
        import torch

        index = {"hog_rider": 1}
        net = build_net(1)
        batch = collate_features([featurize(_state(), index)])
        action, slot, xy = net(batch)
        self.assertEqual(tuple(action.shape), (1, 2))
        self.assertEqual(tuple(slot.shape), (1, 4))
        self.assertEqual(tuple(xy.shape), (1, 2))
        self.assertTrue(torch.isfinite(action).all())
        policy = BCPolicy(net, index)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bc_policy.pt"
            policy.save(str(path))
            loaded = BCPolicy.load(str(path), device="cpu")
            for key, value in net.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), loaded.net.state_dict()[key].cpu()))
            first = loaded.choose(_state())
            second = loaded.choose(_state(elapsed=12.2))
            self.assertIn(first.kind, ("play", "wait"))
            self.assertIn(second.kind, ("play", "wait"))
            if second.kind == "play":
                self.assertTrue(math.isfinite(second.target_x))
                self.assertTrue(math.isfinite(second.target_y))
                self.assertGreaterEqual(second.card_slot, 0)
                self.assertLessEqual(second.card_slot, 3)


class TrainClosedLoopTests(unittest.TestCase):
    def test_one_epoch_on_synthetic_tensors(self):
        import torch

        module = _load_script("train_bc.py", "train_bc_under_test")
        index = {"hog_rider": 1, "musketeer": 2}
        samples = []
        for i in range(40):
            units = ()
            if i % 2 == 0:
                units = (UnitState("hog_rider", "unit", "enemy", 4.0 + (i % 5) * 0.1, 12.0, 0.8),)
            play = i % 5 == 0
            label = (
                {"slot": 4, "x": 0.0, "y": 0.0}
                if not play
                else {"slot": i % 4, "x": 3.2 + (i % 3), "y": 10.5, "drag": False}
            )
            samples.append({"features": featurize(_state(units, elapsed=10.0 + i), index), "label": label})
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "bc_policy.pt"
            result = module.train(
                samples,
                epochs=1,
                batch_size=8,
                lr=1e-3,
                device=device,
                out_path=out,
                card_index=index,
                cards_path=None,
            )
            self.assertEqual(len(result["train_loss"]), 1)
            self.assertTrue(math.isfinite(result["train_loss"][0]))
            self.assertTrue(math.isfinite(result["val_loss"][0]))
            self.assertTrue(out.is_file())
            self.assertLess(result["val_loss"][0], 1e6)
            if torch.cuda.is_available():
                self.assertEqual(result["device"], "cuda")
                self.assertIn("4070", torch.cuda.get_device_name(0))
            loaded = BCPolicy.load(str(out), device=device)
            action = loaded.choose(_state())
            self.assertIn(action.kind, ("play", "wait"))


class DetectorWeightTests(unittest.TestCase):
    def test_resolution_order_is_engine_then_pt_then_cuda_onnx(self):
        import cr_agent.perception.detector as detector_module

        original = detector_module.onnx_cuda_available
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for name in ("detector.pt", "detector.onnx", "detector.engine"):
                    (root / name).write_bytes(b"x")
                detector_module.onnx_cuda_available = lambda: True
                found = detector_module.resolve_detector_weights(
                    str(root / "detector.engine"), search_roots=(root,)
                )
                self.assertEqual(found.name, "detector.engine")
                (root / "detector.engine").unlink()
                found = detector_module.resolve_detector_weights(
                    str(root / "missing.engine"), search_roots=(root,)
                )
                self.assertEqual(found.name, "detector.pt")
                (root / "detector.pt").unlink()
                found = detector_module.resolve_detector_weights(None, search_roots=(root,))
                self.assertEqual(found.name, "detector.onnx")
                detector_module.onnx_cuda_available = lambda: False
                found = detector_module.resolve_detector_weights(None, search_roots=(root,))
                self.assertIsNone(found)
                (root / "detector.pt").write_bytes(b"x")
                found = detector_module.resolve_detector_weights(None, search_roots=(root,))
                self.assertEqual(found.name, "detector.pt")
        finally:
            detector_module.onnx_cuda_available = original

    def test_select_detector_loads_pt_and_runs_fp16_decode(self):
        import torch

        class Box:
            xywhn = [[0.25, 0.40, 0.10, 0.20]]
            conf = [0.91]
            cls = [0]

        class Result:
            boxes = [Box()]

        class Model:
            names = {0: "enemy_hog_rider"}

            def __init__(self):
                self.kwargs = None

            def predict(self, **kwargs):
                self.kwargs = kwargs
                return [Result()]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "detector.pt").write_bytes(b"stub-weights")
            model = Model()

            def fake_load(detector):
                detector._model = model

            original = YOLODetector.load
            YOLODetector.load = fake_load
            try:
                detector = select_detector(str(root / "detector.engine"), search_roots=(root,))
            finally:
                YOLODetector.load = original
            self.assertIsInstance(detector, YOLODetector)
            self.assertTrue(str(detector.weights_path).endswith("detector.pt"))
            import numpy as np

            image = np.full((1280, 720, 3), 255, dtype=np.uint8)
            found = detector.detect(image)
            source = model.kwargs["source"]
            self.assertEqual(tuple(source.shape[:2]), (932, 604))
            self.assertEqual(int(source.min()), 255)
            self.assertEqual(int(image[65, 0, 0]), 255)
            self.assertEqual(found[0].name, "hog_rider")
            self.assertEqual(found[0].side, "enemy")
            self.assertAlmostEqual(found[0].foot_y_norm, (100 + 0.50 * 932) / 1280)
            device, half = detector.inference_settings()
            self.assertEqual(model.kwargs["device"], device)
            self.assertEqual(model.kwargs["half"], half)
            self.assertEqual(model.kwargs["imgsz"], 640)
            # 門檻以下的框也向模型要，但只放在 faint，不算偵測結果。
            self.assertAlmostEqual(model.kwargs["conf"], FAINT_CONFIDENCE)
            self.assertAlmostEqual(detector.threshold, 0.50)
            self.assertEqual(detector.faint, [])
            Box.conf = [0.49]
            self.assertEqual(detector.detect(image), [])
            self.assertEqual([d.name for d in detector.faint], ["hog_rider"])
            if torch.cuda.is_available():
                self.assertEqual(device, "cuda:0")
                self.assertTrue(half)
                self.assertTrue(detector.half)

    def test_broken_engine_falls_through_to_pt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "detector.engine").write_bytes(b"bad-engine")
            (root / "detector.pt").write_bytes(b"good-pt")

            def fake_load(detector):
                if str(detector.weights_path).endswith(".engine"):
                    raise RuntimeError("TensorRT 環境不可用")
                detector._model = object()

            original = YOLODetector.load
            YOLODetector.load = fake_load
            try:
                detector = select_detector(str(root / "detector.engine"), search_roots=(root,))
            finally:
                YOLODetector.load = original
            self.assertIsInstance(detector, YOLODetector)
            self.assertTrue(str(detector.weights_path).endswith("detector.pt"))


class PublishWeightTests(unittest.TestCase):
    def test_tensorrt_export_failure_keeps_pt(self):
        import contextlib
        import io

        module = _load_script("train_yolo.py", "train_yolo_under_test")

        class Exporter:
            def __init__(self, path):
                self.path = Path(path)

            def export(self, format, **kwargs):
                del kwargs
                if format == "engine":
                    raise RuntimeError("TensorRT 不可用")
                out = self.path.with_suffix(".onnx")
                out.write_bytes(b"onnx")
                return str(out)

        class Boom:
            def __init__(self, path):
                del path

            def export(self, format, **kwargs):
                del kwargs
                raise RuntimeError(f"{format} down")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            best = root / "best.pt"
            best.write_bytes(b"weights")
            models = root / "models"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                target = module.publish_detector(
                    best,
                    models_dir=models,
                    imgsz=640,
                    device="0",
                    builder=Exporter,
                )
            self.assertEqual(target, models / "detector.pt")
            self.assertEqual((models / "detector.pt").read_bytes(), b"weights")
            self.assertTrue((models / "detector.onnx").is_file())
            self.assertFalse((models / "detector.engine").exists())
            self.assertIn("警告", buffer.getvalue())
            other = root / "models2"
            with contextlib.redirect_stdout(io.StringIO()):
                kept = module.publish_detector(
                    best,
                    models_dir=other,
                    imgsz=640,
                    device="0",
                    builder=Boom,
                )
            self.assertTrue(kept.is_file())
            self.assertFalse((other / "detector.engine").exists())
            self.assertFalse((other / "detector.onnx").exists())


class SynthDatasetTests(unittest.TestCase):
    def test_pasted_cards_get_yolo_boxes(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("需要 opencv 與 numpy")
        module = _load_script("generate_synth_yolo.py", "generate_synth_yolo_under_test")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cards = root / "cards"
            cards.mkdir()
            background = root / "bg.png"
            image = np.zeros((1280, 720, 3), dtype=np.uint8)
            image[:, :] = (40, 90, 50)
            cv2.imwrite(str(background), image)
            for name, color in (("hog_rider", (40, 80, 220)), ("musketeer", (220, 180, 40))):
                icon = np.zeros((48, 40, 4), dtype=np.uint8)
                icon[:, :] = (*color, 255)
                cv2.imwrite(str(cards / f"{name}.png"), icon)
            out = root / "dataset"
            yaml_path = module.generate(
                background=background,
                cards_dir=cards,
                out_dir=out,
                catalog_path=ROOT / "configs" / "cards.yaml",
                arena_path=ROOT / "configs" / "arena_calibration.yaml",
                count=4,
                val_ratio=0.25,
                seed=0,
            )
            self.assertTrue(yaml_path.is_file())
            text = yaml_path.read_text(encoding="utf-8")
            self.assertIn("ally_hog_rider", text)
            self.assertIn("enemy_musketeer", text)
            labels = list(out.rglob("*.txt"))
            self.assertGreaterEqual(len(labels), 2)
            body = "\n".join(path.read_text(encoding="utf-8") for path in labels)
            self.assertRegex(body, r"\d+ \d\.\d+ \d\.\d+ \d\.\d+ \d\.\d+")
            missing = _load_script("train_yolo.py", "train_yolo_synth_check").validate_names(
                yaml_path,
                ROOT / "configs" / "cards.yaml",
            )
            self.assertEqual(missing, [])


class GeometryBypassTests(unittest.TestCase):
    def test_bc_coordinates_are_not_pulled_to_anchors(self):
        anchors = {
            "kite_left": (5.5, 8.0),
            "kite_right": (12.5, 8.0),
            "enemy_left_princess": (3.5, 26.5),
            "enemy_right_princess": (14.5, 26.5),
            "enemy_king": (9.0, 30.0),
        }

        class Scripted:
            def choose(self, state):
                del state
                return play_action(0, 5.7, 8.1, reason="bc")

        enemy = (UnitState("hog_rider", "unit", "enemy", 4.0, 12.0),)
        hand = list(_blank_hand())
        hand[0] = CardSlot(0, "ice_spirit", 1, True)
        state = GameState(
            elapsed_s=8,
            phase=1,
            own_elixir=2,
            hand=tuple(hand),
            opponent_elixir=ElixirInterval(0, 4, 0, 0),
            opponent_cycle=empty_cycle(),
            units=enemy,
        )
        kept = TacticalGuard(
            Scripted(),
            _catalog(),
            anchors,
            kite_cards={"ice_spirit"},
            bypass_geometry_snap=True,
        ).choose(state)
        self.assertEqual((kept.target_x, kept.target_y), (5.7, 8.1))
        self.assertEqual(kept.reason, "bc")
        snapped = TacticalGuard(
            Scripted(),
            _catalog(),
            anchors,
            kite_cards={"ice_spirit"},
        ).choose(state)
        self.assertEqual((snapped.target_x, snapped.target_y), (5.5, 8.0))


class EnginePolicyTests(unittest.TestCase):
    def test_rule_policy_is_replaced_only_when_weights_exist(self):
        import torch

        net = build_net(1)
        policy = BCPolicy(net, {"hog_rider": 1})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bc_policy.pt"
            policy.save(str(path))
            replaced = Engine(
                BeliefEngine({}),
                RulePolicy(),
                detector=object(),
                bc_weights=str(path),
            )
            self.assertIsInstance(replaced.policy, BCPolicy)
            guard = TacticalGuard(RulePolicy(_catalog()), _catalog(), {})
            wrapped = Engine(
                BeliefEngine({}),
                guard,
                detector=object(),
                bc_weights=str(path),
            )
            self.assertIsInstance(wrapped.policy.inner, BCPolicy)
            self.assertTrue(wrapped.policy.bypass_geometry_snap)
            held = Engine(
                BeliefEngine({}),
                WaitPolicy(),
                detector=object(),
                bc_weights=str(path),
            )
            self.assertIsInstance(held.policy, WaitPolicy)
            missing = Engine(
                BeliefEngine({}),
                TacticalGuard(RulePolicy(), _catalog(), {}),
                detector=object(),
                bc_weights=str(Path(folder) / "missing.pt"),
            )
            self.assertIsInstance(missing.policy.inner, RulePolicy)
            self.assertFalse(missing.policy.bypass_geometry_snap)
        fresh = TacticalGuard(BCPolicy(build_net(1), {"hog_rider": 1}), _catalog(), {})
        self.assertFalse(fresh.bypass_geometry_snap)
        adopted = Engine(BeliefEngine({}), fresh, detector=object(), bc_weights=None)
        self.assertTrue(adopted.policy.bypass_geometry_snap)
        self.assertIs(adopted.policy.inner, fresh.inner)


if __name__ == "__main__":
    unittest.main()
