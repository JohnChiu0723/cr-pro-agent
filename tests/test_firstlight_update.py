"""TV 視覺樣本，以及 FirstLight 監督微調與自我博弈權重更新。"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_store import align_plays, read_vision_npz, write_vision_npz
from cr_agent.policy.firstlight_v4.config import ModelConfigV4
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState
from cr_agent.state.tables import load_catalog


WEIGHTS = ROOT / "models" / "firstlight" / "everlight.pt"
BUNDLE = ROOT / "models" / "firstlight" / "catalog_bundle.pt"


def _load_script(name: str):
    path = ROOT / "scripts" / name
    module_name = name.replace(".py", "_update_test")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _state(**changes) -> GameState:
    hand = [CardSlot(index, None, 0, False) for index in range(4)]
    hand[0] = CardSlot(0, "knight", 3, True)
    base = dict(
        elapsed_s=10.0,
        phase=1,
        own_elixir=6.0,
        hand=tuple(hand),
        opponent_elixir=ElixirInterval(2.0, 6.0),
        opponent_cycle=empty_cycle(),
        screen="battle",
    )
    base.update(changes)
    return GameState(**base)


class VisionSampleTests(unittest.TestCase):
    def test_play_on_the_spent_frame_moves_back_to_the_ready_frame(self):
        ready = {"kind": "wait", "slot": 4, "x": 0.0, "y": 0.0, "slot_legal": [True, False, False, False]}
        spent = {"kind": "play", "slot": 0, "x": 4.5, "y": 12.0, "slot_legal": [False, False, False, False]}
        aligned = align_plays([ready, spent])
        self.assertEqual(aligned[0]["kind"], "play")
        self.assertEqual((aligned[0]["x"], aligned[0]["y"]), (4.5, 12.0))
        self.assertEqual(aligned[1]["kind"], "wait")

    def test_harvest_writes_unknown_hand_elixir_and_legal_tiles(self):
        module = _load_script("auto_harvest_tv.py")
        from cr_agent.state.tables import load_catalog as cards

        catalog = cards(str(ROOT / "configs" / "cards.yaml"))
        adapter = FirstLightAdapter(ModelConfigV4(), {"knight": 4, "hog_rider": 5}, tuple(range(1, 40)), catalog)
        state = _state()
        frames = [module.records.snapshot_from_state(state, 0.0), module.records.snapshot_from_state(state, 1.0)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            written = module.commit_match(
                frames,
                root / "bc",
                {"knight": 1},
                3,
                [],
                adapter=adapter,
                vision_dir=root / "vision",
            )
            self.assertTrue(written.is_file())
            vision = root / "vision" / "tv_0003.npz"
            self.assertTrue(vision.is_file())
            rows = read_vision_npz(vision, align=False)
        self.assertGreaterEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["elixir_median"], 4.0)
        self.assertEqual(len(rows[0]["unknown_opponent_mask"]), 9)
        self.assertTrue(bool(rows[0]["unknown_opponent_mask"][-1]))
        self.assertEqual(tuple(rows[0]["legal_tile_mask"].shape), (4, 32, 18))
        self.assertTrue(bool(rows[0]["legal_tile_mask"][0].any()))
        self.assertIn("batch", rows[0])

    def test_policy_defaults_and_level_eleven_invite(self):
        train = _load_script("auto_rl_train.py")
        finetune = _load_script("finetune_firstlight_tv.py")
        self.assertEqual(train.resolve_policy_name(None, ROOT), "firstlight")
        self.assertEqual(train.resolve_policy_name("bc", ROOT), "bc")
        missing = ROOT / "models" / "firstlight" / "everlight_vision_ft.pt"
        resolved = train.resolve_firstlight_init(missing, ROOT)
        if missing.is_file():
            self.assertEqual(resolved, missing)
        else:
            self.assertEqual(resolved, WEIGHTS)
        args = finetune.build_parser().parse_args([])
        self.assertEqual(args.lr, 3e-4)
        self.assertAlmostEqual(args.kl_coef, 0.1)
        self.assertEqual(args.epochs, 1)
        flow = train.FriendlyFlow(end_s=2.0, stuck_s=60.0)
        flow.update("battle", "battle", 0.0)
        flow.update("non_battle", "non_battle", 1.0)
        self.assertEqual(flow.update("non_battle", "non_battle", 3.0).name, "ok")
        self.assertEqual(flow.update("non_battle", "non_battle", 3.1).name, "ok")
        self.assertEqual(flow.update("non_battle", "non_battle", 3.2).name, "friendly")
        self.assertEqual(flow.update("non_battle", "non_battle", 3.3).name, "tournament")
        self.assertEqual(flow.update("non_battle", "non_battle", 3.4).name, "level11")
        accepted = flow.update("non_battle", "non_battle", 3.5)
        self.assertEqual((accepted.side, accepted.name), ("guest", "accept"))


class FirstLightClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WEIGHTS.is_file() or not BUNDLE.is_file():
            raise unittest.SkipTest("需要 models/firstlight/everlight.pt")
        import torch

        from cr_agent.policy.firstlight_policy import FirstLightPolicy
        from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model

        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.bundle = load_catalog_bundle(str(BUNDLE))
        cls.catalog = load_catalog(str(ROOT / "configs" / "cards.yaml"))
        cls.student = load_firstlight_model(str(WEIGHTS), bundle=cls.bundle, device=cls.device)
        cls.teacher = load_firstlight_model(str(WEIGHTS), bundle=cls.bundle, device=cls.device)
        cls.policy = FirstLightPolicy(cls.student, cls.bundle, cls.catalog)

    def _sample(self):
        self.policy.adapter.reset()
        batch, _plan = self.policy.adapter.encode(_state())
        row = {
            "batch": batch.detach(),
            "kind": "play",
            "slot": 0,
            "x": 11.5,
            "y": 4.5,
            "time_s": 10.0,
            "elixir_median": 4.0,
            "legal_tile_mask": np.zeros((4, 32, 18), dtype=bool),
            "slot_legal": [True, False, False, False],
            "unknown_opponent_mask": np.zeros(9, dtype=bool),
        }
        with tempfile.TemporaryDirectory() as folder:
            path = write_vision_npz(Path(folder) / "tv_0001.npz", [row])
            loaded = read_vision_npz(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["kind"], "play")
        self.assertAlmostEqual(loaded[0]["elixir_median"], 4.0)
        return loaded

    def test_supervised_and_rl_updates_round_trip(self):
        import torch

        from cr_agent.policy.firstlight_update import export_firstlight, firstlight_supervised_step

        samples = self._sample()
        before = {key: value.detach().cpu().clone() for key, value in self.student.state_dict().items()}
        anchor = {key: value.detach().cpu().clone() for key, value in self.teacher.state_dict().items()}
        supervised = firstlight_supervised_step(
            self.student,
            samples,
            teacher=self.teacher,
            lr=1e-3,
            kl_coef=0.1,
            device=self.device,
        )
        self.assertTrue(torch.isfinite(torch.tensor(supervised["loss"])))
        self.assertGreaterEqual(supervised["kl"], 0.0)
        self.assertTrue(any(not torch.equal(before[key], self.student.state_dict()[key].detach().cpu()) for key in before))
        self.assertTrue(all(torch.equal(anchor[key], self.teacher.state_dict()[key].detach().cpu()) for key in anchor))
        module = _load_script("auto_rl_train.py")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.json"
            manifest.write_text((ROOT / "models" / "firstlight" / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8")
            exported = root / "everlight_vision_ft.pt"
            export_firstlight(
                self.student,
                WEIGHTS,
                exported,
                manifest,
                name="everlight_vision_ft",
                kl_coef=0.1,
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(document["models"]["everlight"]["file"], "everlight.pt")
            self.assertEqual(document["models"]["everlight_vision_ft"]["file"], "everlight_vision_ft.pt")
            self.assertAlmostEqual(document["models"]["everlight_vision_ft"]["vision_finetune"]["kl_coef"], 0.1)
            from cr_agent.policy.firstlight_v4.build import load_checkpoint

            payload = load_checkpoint(exported)
            self.assertEqual(set(payload["model_state_dict"]), set(self.student.state_dict()))
            self.student.eval()
            batch = samples[0]["batch"].to(self.device)
            played_action = samples[0]["action"].to(self.device)
            with torch.no_grad():
                output = self.student.evaluate_actions(
                    batch,
                    self.student.initial_state(1, device=self.device),
                    played_action,
                    validate=False,
                )
            action = output.actions.detach().to_storage("cpu", float_dtype=None)
            old = float(output.log_prob.detach().float().reshape(-1)[0].cpu())
            self.assertTrue(torch.isfinite(torch.tensor(old)))
            played = {
                "batch": samples[0]["batch"],
                "action": action,
                "old_log_prob": old,
                "reward": 5.0,
                "done": True,
            }
            avoided = dict(played)
            avoided["reward"] = -5.0
            avoided["done"] = True
            mid = {key: value.detach().cpu().clone() for key, value in self.student.state_dict().items()}
            session = module.UpdateSession(
                self.policy,
                exported,
                update_every=1,
                checkpoint_every=1,
                device=self.device,
                lr=1e-3,
                kind="firstlight",
                teacher=self.teacher,
                kl_coef=0.05,
                anchor_path=WEIGHTS,
                checkpoint_root=root / "checkpoints",
            )
            result = session.add_match([[played, avoided]])
            self.assertTrue(torch.isfinite(torch.tensor(result["loss"])))
            self.assertGreaterEqual(result["kl"], 0.0)
            self.assertEqual(result["steps"], 2)
            checkpoint = root / "checkpoints" / "firstlight_ep1.pt"
            self.assertEqual(result["checkpoint"], str(checkpoint))
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(exported.is_file())
            self.assertTrue(any(not torch.equal(mid[key], self.student.state_dict()[key].detach().cpu()) for key in mid))
            self.assertTrue(all(torch.equal(anchor[key], self.teacher.state_dict()[key].detach().cpu()) for key in anchor))
