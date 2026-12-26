"""FirstLight V4 轉接、權重推論、戰術護欄與 Parquet 匯入。"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.exec.humanizer import Humanizer
from cr_agent.loop.engine import Engine, Observation
from cr_agent.policy.firstlight_adapter import (
    cell_to_cr_tile,
    cr_tile_to_firstlight,
    firstlight_to_cr_tile,
    opponent_elixir_point,
)
from cr_agent.policy.firstlight_policy import FirstLightPolicy
from cr_agent.policy.tactical_guard import TacticalGuard
from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState, TowerState, UnitState, play_action
from cr_agent.state.tables import ArenaCalibration, CardStats, Catalog, load_catalog


WEIGHTS = ROOT / "models" / "firstlight"
ANCHORS = {
    "enemy_left_princess": (3.5, 26.5),
    "enemy_right_princess": (14.5, 26.5),
    "enemy_king": (9.0, 30.0),
    "ally_left_princess": (3.5, 5.5),
    "ally_right_princess": (14.5, 5.5),
    "ally_king": (9.0, 2.0),
    "kite_left": (5.5, 8.0),
    "kite_right": (12.5, 8.0),
    "building_left": (4.0, 11.5),
    "building_right": (14.0, 11.5),
}


def _hand(name=None, cost=0, ready=False):
    slots = [CardSlot(index, None, 0, False) for index in range(4)]
    if name is not None:
        slots[0] = CardSlot(0, name, cost, ready)
    return tuple(slots)


def _state(**changes) -> GameState:
    base = dict(
        elapsed_s=10.0,
        phase=1,
        own_elixir=6.0,
        hand=_hand("knight", 3, True),
        opponent_elixir=ElixirInterval(2.0, 6.0),
        opponent_cycle=empty_cycle(),
        screen="battle",
    )
    base.update(changes)
    return GameState(**base)


def _guard_catalog() -> Catalog:
    return Catalog(
        {
            "fireball": CardStats("fireball", 4, "spell", crown_tower_damage=572),
            "ice_spirit": CardStats("ice_spirit", 1, "troop"),
            "knight": CardStats("knight", 3, "troop"),
            "plasma_ray": CardStats("plasma_ray", 2, "spell"),
            "new_bruiser": CardStats("new_bruiser", 3, "troop"),
        }
    )


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CoordinateTests(unittest.TestCase):
    def test_boundaries_keep_our_side_at_the_bottom(self):
        self.assertEqual(cr_tile_to_firstlight(0.0, 0.0), (0.0, 0.0))
        self.assertEqual(firstlight_to_cr_tile(0.0, 0.0), (0.0, 0.0))
        fx, fy = cr_tile_to_firstlight(18.0, 32.0)
        self.assertLess(fx, 18.0)
        self.assertLess(fy, 32.0)
        self.assertAlmostEqual(fx, 18.0 - 1e-4)
        self.assertAlmostEqual(fy, 32.0 - 1e-4)
        back_x, back_y = firstlight_to_cr_tile(fx, fy)
        self.assertAlmostEqual(back_x, fx)
        self.assertAlmostEqual(back_y, fy)
        self.assertEqual(cr_tile_to_firstlight(9.0, 1.0), (9.0, 1.0))
        self.assertEqual(firstlight_to_cr_tile(*cr_tile_to_firstlight(4.0, 30.0)), (4.0, 30.0))
        near = cell_to_cr_tile(0)
        far = cell_to_cr_tile(17 + 31 * 18)
        self.assertEqual(near, (0.5, 0.5))
        self.assertEqual(far, (17.5, 31.5))
        self.assertLess(near[1], far[1])


class PolicyTests(unittest.TestCase):
    hog: FirstLightPolicy
    ever: FirstLightPolicy

    @classmethod
    def setUpClass(cls):
        if not (WEIGHTS / "hog26.pt").is_file() or not (WEIGHTS / "everlight.pt").is_file():
            raise unittest.SkipTest("需要 models/firstlight 權重")
        if not (WEIGHTS / "catalog_bundle.pt").is_file():
            raise unittest.SkipTest("需要 models/firstlight/catalog_bundle.pt")
        catalog = load_catalog(str(ROOT / "configs" / "cards.yaml"))
        cls.hog = FirstLightPolicy.load(str(WEIGHTS / "hog26.pt"), catalog=catalog)
        cls.ever = FirstLightPolicy.load(str(WEIGHTS / "everlight.pt"), catalog=catalog)

    def setUp(self):
        self._choose = self.hog.choose
        self._catalog = self.hog.adapter.catalog

    def tearDown(self):
        self.hog.choose = self._choose
        self.hog.adapter.catalog = self._catalog
        self.hog.catalog = self._catalog

    def test_both_checkpoints_step_and_reset_hidden_state(self):
        for policy in (self.hog, self.ever):
            first = policy.choose(_state(elapsed_s=4.0))
            second = policy.choose(_state(elapsed_s=4.5, own_elixir=7.0))
            self.assertIn(first.kind, ("play", "wait"))
            self.assertIn(second.kind, ("play", "wait"))
            if first.kind == "play":
                self.assertGreaterEqual(first.target_x, 0.0)
                self.assertLessEqual(first.target_x, 18.0)
                self.assertGreaterEqual(first.target_y, 0.0)
                self.assertLessEqual(first.target_y, 32.0)
        before = self.hog.adapter.resets
        self.hog.choose(_state(screen="non_battle", elapsed_s=8.0))
        self.assertGreater(self.hog.adapter.resets, before)
        self.assertEqual(self.hog.hidden_abs_sum(), 0.0)
        marked = self.hog.adapter.resets
        self.hog.choose(_state(elapsed_s=30.0))
        self.hog.choose(_state(elapsed_s=1.0))
        self.assertGreater(self.hog.adapter.resets, marked)
        self.assertTrue(self.ever.has_20_tick_delay)
        self.assertFalse(self.hog.has_20_tick_delay)

    def test_unknown_cards_interval_and_prototype_do_not_throw(self):
        self.assertEqual(opponent_elixir_point(_state()), 4.0)
        self.assertEqual(self.hog.adapter.vocab_of("plasma_ray"), self.hog.adapter.names["knight"])
        custom = _guard_catalog()
        self.hog.adapter.catalog = custom
        self.assertEqual(self.hog.adapter.vocab_of("plasma_ray"), self.hog.adapter.names["the_log"])
        self.assertEqual(self.hog.adapter.vocab_of("new_bruiser"), self.hog.adapter.names["knight"])
        cycle = CycleState(
            known_cards=("hog_rider",),
            play_log=("hog_rider",),
            hand=("hog_rider", "", "knight"),
            hand_excluded=(),
            unseen_count=5,
            evolution_charges={},
            evolution_ready=(),
            ready_in_hand=(),
        )
        state = _state(
            hand=_hand("plasma_ray", 2, True),
            own_elixir=5.0,
            opponent_elixir=ElixirInterval(1.5, 8.5),
            opponent_cycle=cycle,
            units=(
                UnitState("new_bruiser", "unit", "enemy", 8.0, 20.0, hp_ratio=0.4),
                UnitState("ally_hog_rider_evo", "evolution", "ally", 4.0, 12.0, evolved=True),
            ),
        )
        action = self.hog.choose(state)
        self.assertIn(action.kind, ("play", "wait"))
        self.assertIsNotNone(self.hog.adapter.vocab_of("hog_rider"))

    def test_tactical_guard_keeps_snap_and_lethal(self):
        catalog = _guard_catalog()
        guard = TacticalGuard(
            self.hog,
            catalog,
            ANCHORS,
            kite_cards={"ice_spirit"},
            bypass_geometry_snap=True,
        )
        engine = Engine(BeliefEngine({}), guard, detector=object(), bc_weights=None)
        self.assertFalse(engine.policy.bypass_geometry_snap)
        lethal = _state(
            hand=_hand("fireball", 4, True),
            towers={"enemy_left": TowerState(hp=100.0, hp_ratio=0.05)},
        )
        killed = TacticalGuard(self.hog, catalog, ANCHORS, bypass_geometry_snap=False).choose(lethal)
        self.assertTrue(killed.reason.startswith("lethal:"))
        self.hog.choose = lambda state: play_action(0, 5.6, 8.1, reason="firstlight")
        snapped = TacticalGuard(
            self.hog,
            catalog,
            ANCHORS,
            kite_cards={"ice_spirit"},
            bypass_geometry_snap=False,
        ).choose(
            _state(
                hand=_hand("ice_spirit", 1, True),
                units=(UnitState("knight", "unit", "enemy", 4.0, 10.0, hp_ratio=0.8),),
            )
        )
        self.assertTrue(snapped.reason.startswith("snap:"))
        arena = ArenaCalibration(
            roi=(0.0, 0.0, 720.0, 1280.0),
            slots=((80.0, 1000.0), (180.0, 1000.0), (280.0, 1000.0), (380.0, 1000.0)),
            next_slot=(480.0, 1000.0),
            anchors=ANCHORS,
        )
        self.hog.choose = lambda state: play_action(0, 9.0, 12.0, reason="firstlight")
        live = Engine(
            BeliefEngine({}),
            TacticalGuard(self.hog, catalog, ANCHORS, bypass_geometry_snap=False),
            catalog,
            arena,
            detector=object(),
            humanizer=Humanizer(),
            execute=False,
            bc_weights=None,
        )
        result = live.tick_observation(
            Observation(elapsed_s=6.0, own_elixir=6.0, hand=_hand("knight", 3, True), screen="battle")
        )
        self.assertEqual(result.action.kind, "play")
        self.assertIsNotNone(result.gesture)
        self.assertFalse(live.policy.bypass_geometry_snap)

    def test_cuda_forward_stays_inside_the_frame_budget(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("沒有 CUDA")
        for index in range(3):
            self.hog.choose(_state(elapsed_s=11.0 + index * 0.25))
        steps = self.hog.policy_steps
        samples = []
        for index in range(8):
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            started.record()
            self.hog.choose(_state(elapsed_s=12.0 + index * 0.25))
            finished.record()
            torch.cuda.synchronize()
            samples.append(started.elapsed_time(finished))
        self.assertEqual(self.hog.policy_steps, steps + len(samples))
        samples.sort()
        median = samples[len(samples) // 2]
        # Eager V4 is ~40 ms. The captured CUDA graph plus host packing lands
        # around 6 ms on this 4070, which still leaves the 11.5+7.7+5.45 ms
        # perception stack inside a 30 FPS frame. 8 ms fails a graph miss.
        self.assertLess(median, 8.0, f"FirstLight 前向中位數 {median:.2f} ms")


class GateTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not all((WEIGHTS / name).is_file() for name in ("hog26.pt", "catalog_bundle.pt")):
            raise unittest.SkipTest("需要 models/firstlight 權重")
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        cls.policy = FirstLightPolicy.load(str(WEIGHTS / "hog26.pt"), device="cpu")

    def test_eager_trace_uses_same_forward_and_masked_gate_softmax(self):
        import torch

        policy = self.policy
        net = policy.net
        for state, expected_gate_play_prob in (
            (_state(), 0.75),
            (_state(hand=_hand()), 0.0),
        ):
            with self.subTest(play_probability=expected_gate_play_prob):
                policy._reset_memory()
                policy.trace_enabled = False
                policy.last_trace = {}
                with patch.object(net.gate_head, "forward", return_value=torch.tensor([[0.0, math.log(3)]])):
                    with patch.object(net, "forward", wraps=net.forward) as forward:
                        untraced = policy.choose(state)
                        self.assertEqual(forward.call_count, 1)
                        self.assertEqual(policy.last_trace, {})
                        policy._reset_memory()
                        policy.trace_enabled = True
                        self.addCleanup(setattr, policy, "trace_enabled", False)
                        traced = policy.choose(state)
                        self.assertEqual(forward.call_count, 2)
                self.assertEqual(traced, untraced)
                self.assertEqual(policy.last_trace["backend"], "cpu")
                self.assertAlmostEqual(policy.last_trace["gate_play_prob"], expected_gate_play_prob, delta=1e-7)
                self.assertIsNone(policy.last_trace["gate_play_prob_reason"])
                self.assertEqual(policy.choose(_state(elapsed_s=state.elapsed_s + 0.01)).reason, "policy_clock")
                self.assertFalse(policy.last_trace["inferred"])
                self.assertNotIn("gate_play_prob", policy.last_trace)

    def test_sampled_gate_trace_uses_the_sampling_temperature(self):
        import torch

        policy = self.policy
        policy._reset_memory()
        policy.trace_enabled = True
        policy.temperature = 0.5
        self.addCleanup(setattr, policy, "temperature", 0.0)
        self.addCleanup(setattr, policy, "trace_enabled", False)
        with torch.random.fork_rng(devices=[]), patch.object(
            policy.net.gate_head, "forward", return_value=torch.tensor([[math.log(3), 0.0]])
        ):
            policy.choose(_state())
        self.assertAlmostEqual(policy.last_trace["gate_play_prob"], 0.1)

    def test_graph_without_gate_play_probability_reports_null_and_reason(self):
        import torch

        policy = self.policy
        policy._reset_memory()
        with torch.inference_mode():
            batch, plan = policy.adapter.encode(_state())
            output = policy.net.act(batch, policy._recurrent, validate=False)
        self.assertIsNone(getattr(output, "gate_play_prob", None))
        with patch.object(policy, "_last_backend", "cuda_graph"):
            trace = policy._decision_trace(batch, output, policy.adapter.command_from(output, plan))
        self.assertIsNone(trace["gate_play_prob"])
        self.assertEqual(trace["gate_play_prob_reason"], "cuda_graph_not_captured")


class ReplayImportTests(unittest.TestCase):
    def test_synthetic_parquet_trains_one_bc_step(self):
        importer = _load_script("import_firstlight_replays.py")
        trainer = _load_script("train_bc.py")
        deck = [
            "hog-rider",
            "musketeer",
            "cannon",
            "fireball",
            "the-log",
            "skeletons",
            "ice-golem",
            "ice-spirit",
        ]
        other = ["knight", "archers", "giant", "arrows", "zap", "minions", "goblins", "fireball"]

        def payload(tag, keys, card):
            return {
                "replay_tag": tag,
                "battle": {
                    "team": {"players": [{"deck": [{"card_key": key} for key in keys]}]},
                },
                "events": [
                    {
                        "kind": "play_card",
                        "side": "team",
                        "replay_tick_20hz": 40,
                        "card_key": card,
                        "coordinates": {"grid_cell_floor": {"x": 3, "y": 10}},
                        "source_fields": {"data_i": 1},
                    }
                ],
                "replay": {"duration": {"timeline_seconds": 3}},
            }

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "parquet"
            output = root / "npz"
            source.mkdir()
            rows = [
                ("keep", payload("keep", deck, "hog-rider")),
                ("drop", payload("drop", other, "knight")),
            ]
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq.write_table(
                pa.table(
                    {
                        "replay_tag": [item[0] for item in rows],
                        "payload_json": [json.dumps(item[1]) for item in rows],
                    }
                ),
                source / "part-00000.parquet",
            )
            written = importer.convert(
                source,
                output,
                cards=ROOT / "configs" / "cards.yaml",
                require_card=["hog_rider"],
                max_matches=5,
                stride=2,
            )
            self.assertEqual(written, 1)
            shards = list(output.glob("*.npz"))
            self.assertEqual(len(shards), 1)
            samples = trainer.load_samples(shards[0])
            self.assertGreaterEqual(len(samples), 1)
            self.assertIn("features", samples[0])
            self.assertIn("units", samples[0]["features"])
            self.assertIn("label", samples[0])
            played = [sample for sample in samples if int(sample["label"]["slot"]) < 4]
            self.assertEqual(len(played), 1)
            self.assertAlmostEqual(played[0]["label"]["x"], 3.5)
            self.assertAlmostEqual(played[0]["label"]["y"], 10.5)
            result = trainer.train(
                samples,
                epochs=1,
                batch_size=8,
                device="cpu",
                out_path=root / "bc_policy.pt",
                cards_path=ROOT / "configs" / "cards.yaml",
                val_ratio=0.1,
            )
            self.assertTrue(result["train_loss"])
            self.assertTrue((root / "bc_policy.pt").is_file())


class IsolationTests(unittest.TestCase):
    def test_src_does_not_reference_private_server_modules(self):
        banned = (
            "native_runner",
            "build_offline_engine",
            "install_offline_engine",
            "check_original_game",
            "launch_interface",
            "Null's Royale",
        )
        offenders = []
        for path in (ROOT / "src" / "cr_agent").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for token in banned:
                if token in text:
                    offenders.append(f"{path.name}:{token}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
