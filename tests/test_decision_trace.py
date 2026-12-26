"""決策追蹤：分清每一幀是沒推論、模型選 WAIT、還是送出後被攔截。"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.policy.firstlight_policy import FirstLightPolicy
from cr_agent.policy.firstlight_v4.config import ModelConfigV4
from cr_agent.policy.firstlight_v4.tensors import (
    ActionSequenceV4,
    PolicyOutputV4,
    RecurrentPolicyStateV4,
)
from cr_agent.state.schemas import (
    CardSlot,
    ElixirInterval,
    GameState,
    TowerState,
    UnitState,
    play_action,
    wait_action,
)


def _load_run_live():
    script = ROOT / "scripts" / "run_live.py"
    spec = importlib.util.spec_from_file_location("run_live", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


class _FakeNet:
    def __init__(self) -> None:
        import torch

        self.config = ModelConfigV4()
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self._param

    def eval(self):
        return self

    def initial_state(self, batch_size, device=None):
        import torch

        hidden = torch.zeros(batch_size, 1, 1, device=device)
        cell = torch.zeros(batch_size, 1, 1, device=device)
        return RecurrentPolicyStateV4(hidden=hidden, cell=cell)

    def act(self, batch, state, validate=False, *, collect_gate_play_prob=False):
        import torch

        del validate, collect_gate_play_prob
        device = batch.candidates.mask.device
        gate = torch.tensor([1], dtype=torch.long, device=device)
        count = torch.tensor([1], dtype=torch.long, device=device)
        candidate = torch.tensor([[0]], dtype=torch.long, device=device)
        target = torch.tensor([[188]], dtype=torch.long, device=device)
        delay = torch.tensor([[0]], dtype=torch.long, device=device)
        actions = ActionSequenceV4(
            gate=gate,
            micro_action_count=count,
            candidate_index=candidate,
            candidate_uid=torch.tensor([[1]], dtype=torch.long, device=device),
            target_cell=target,
            delay_offset_bin=delay,
        )
        next_state = RecurrentPolicyStateV4(hidden=state.hidden.clone(), cell=state.cell.clone())
        return PolicyOutputV4(
            actions=actions,
            log_prob=torch.tensor([math.log(0.9)], dtype=torch.float32, device=device),
            entropy=torch.zeros(1, dtype=torch.float32, device=device),
            value=torch.zeros(1, dtype=torch.float32, device=device),
            next_state=next_state,
        )

    sample_for_ppo_rollout = act


class DecisionTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_run_live()

    def _policy(self, net=None) -> FirstLightPolicy:
        policy = FirstLightPolicy(
            _FakeNet() if net is None else net,
            {"raw_card_ids": tuple(range(30)), "name_to_vocab": {"knight": 4}},
            temperature=0.0,
        )
        policy.trace_enabled = True
        return policy

    def _run_offline_loop(self, firstlight, engine, argv, *, preview):
        module = self.module
        source = Mock(last_capture_ms=0.0)
        source.grab.return_value = SimpleNamespace(image=None)
        catalog = Mock()
        catalog.get.return_value = None
        serialize = Mock(wraps=module.decision_trace_row)
        args = module.build_parser().parse_args(["--window-title", "unused", *argv])
        # Mock 的 .inner 沒有盡頭，要給真的物件。
        engine.own_deck = ()
        engine.policy = SimpleNamespace(inner=firstlight)
        with patch.multiple(
            module,
            load_arena=Mock(return_value=SimpleNamespace(viewport_crop=None)),
            load_catalog=Mock(return_value=catalog),
            WindowCaptureSource=Mock(return_value=source),
            build_policy=Mock(return_value=SimpleNamespace(inner=firstlight)),
            BeliefEngine=Mock(),
            build_card_classifier=Mock(),
            HudReader=Mock(),
            Engine=Mock(return_value=engine),
            draw_debug=Mock(),
            pump_preview=preview,
            decision_trace_row=serialize,
        ), patch("cv2.destroyAllWindows"):
            self.assertEqual(module.run(args), 0)
        source.close.assert_called_once_with()
        return serialize

    def test_policy_clock_skip_is_not_inference(self):
        policy = self._policy()
        policy.choose(_state(elapsed_s=10.0))
        steps = policy.policy_steps
        policy.choose(_state(elapsed_s=10.02))
        self.assertEqual(policy.policy_steps, steps)
        self.assertFalse(policy.last_trace["inferred"])
        self.assertEqual(policy.last_trace["reason"], "policy_clock")

    def test_inferred_frame_records_gate_and_shadow_legal_candidates(self):
        policy = self._policy()
        policy.choose(_state(elapsed_s=10.0))
        trace = policy.last_trace
        self.assertTrue(trace["inferred"])
        self.assertEqual(trace["backend"], "cpu")
        self.assertEqual(trace["gate"], 1)
        self.assertEqual(trace["model_kind"], "play")
        # knight ready + 費用/落點都合法 → 1 個有效候選。
        self.assertEqual(trace["legal_candidates"], 1)
        self.assertTrue(trace["can_play"])
        self.assertEqual(trace["decoded"]["slot"], 0)
        self.assertAlmostEqual(trace["decoded"]["x"], 8.5, places=2)
        self.assertAlmostEqual(trace["decoded"]["y"], 10.5, places=2)

    def test_non_battle_reset_is_not_inference(self):
        policy = self._policy()
        policy.choose(_state(screen="non_battle", elapsed_s=10.0))
        self.assertFalse(policy.last_trace["inferred"])
        self.assertEqual(policy.last_trace["reason"], "non_battle")

    def test_trace_disabled_by_default_leaves_empty_dict(self):
        policy = FirstLightPolicy(
            _FakeNet(),
            {"raw_card_ids": tuple(range(30)), "name_to_vocab": {"knight": 4}},
            temperature=0.0,
        )
        policy.choose(_state(elapsed_s=10.0))
        self.assertEqual(policy.last_trace, {})

    def test_decision_trace_row_chains_engine_gesture_and_driver(self):
        module = self.module

        class _Gesture:
            samples = ((0, 0), (1, 1))

        state = _state()
        row = module.decision_trace_row(
            7,
            12.345,
            state,
            play_action(0, 8.5, 10.5, reason="firstlight"),
            _Gesture(),
            None,
            driver_called=True,
        )
        self.assertEqual(row["frame"], 7)
        self.assertEqual(row["mono"], 12.345)
        self.assertEqual(row["screen"], "battle")
        self.assertEqual(row["hand"][0], {"name": "knight", "ready": True, "cost": 3})
        self.assertEqual(row["engine"]["action"], "play")
        self.assertEqual(row["engine"]["reason"], "firstlight")
        self.assertEqual(row["engine"]["slot"], 0)
        self.assertTrue(row["gesture"])
        self.assertTrue(row["driver_called"])

        rejected = module.decision_trace_row(
            8, 12.5, state, play_action(0, 9.5, 0.5, reason="rejected"), None, None, driver_called=False
        )
        self.assertEqual(rejected["engine"]["reason"], "rejected")
        self.assertFalse(rejected["gesture"])
        self.assertFalse(rejected["driver_called"])

    def test_decision_trace_row_captures_game_state_with_full_precision(self):
        state = _state(
            elapsed_s=10.123456789,
            phase=3,
            own_elixir=6.123456789,
            time_left_s=24.234567891,
            overtime=True,
            hand=(CardSlot(0, "knight", 3, True, True, 2, 2), *_hand()[1:]),
            next_card=CardSlot(4, "fireball", 4, False),
            units=(
                UnitState("knight", "evolution", "ally", 8.123456789, 10.234567891, 0.345678912, evolved=True),
                UnitState("minions", "troop", "enemy", 9.0, 25.0, air=True),
            ),
            towers={"enemy_left": TowerState(1148.0, 0.456789123), "ally_king": TowerState()},
            opponent_elixir=ElixirInterval(2.123456789, 6.234567891, leaked=0.345678912, misses=1),
            opponent_cycle=replace(
                empty_cycle(),
                known_cards=("minions", "arrows"),
                play_log=("arrows", "minions", "arrows"),
                hand_excluded=("minions",),
                unseen_count=6,
                evolution_charges={"minions": 1},
                evolution_ready=("minions",),
                broken=True,
            ),
            own_deck=("knight", "fireball"),
        )
        # 透過 JSON 確認輸出可寫入 trace，且未知值仍為 null。
        row = self.module.decision_trace_row(
            9, 123.456789123, state, wait_action(), None, None, driver_called=False
        )
        row = json.loads(json.dumps(row))
        self.assertEqual(row["elapsed_s"], 10.123)
        self.assertEqual(row["elixir"], 6.12)
        self.assertEqual(row["mono"], 123.4568)
        self.assertEqual(row["hand"][0], {"name": "knight", "ready": True, "cost": 3})
        self.assertEqual(row["elapsed_s_exact"], state.elapsed_s)
        self.assertEqual(row["own_elixir"], state.own_elixir)
        self.assertEqual(row["mono_exact"], 123.456789123)
        self.assertEqual(row["time_left_s"], state.time_left_s)
        self.assertEqual(row["phase"], 3)
        self.assertIs(row["overtime"], True)
        self.assertEqual(row["units"][0], {
            "name": "knight", "category": "evolution", "side": "ally",
            "x": 8.123456789, "y": 10.234567891, "hp_ratio": 0.345678912,
            "evolved": True, "air": False, "track_id": None, "bbox": None, "velocity": None,
        })
        self.assertEqual(row["units"][1]["name"], "minions")
        self.assertIs(row["units"][1]["air"], True)
        self.assertIsNone(row["units"][1]["hp_ratio"])
        self.assertEqual(row["towers"]["enemy_left"], {"hp": 1148.0, "hp_ratio": 0.456789123, "troop": "princess"})
        self.assertIsNone(row["towers"]["ally_king"]["hp"])
        self.assertIsNone(row["towers"]["ally_king"]["hp_ratio"])
        self.assertEqual(row["next_card"], {
            "index": 4, "name": "fireball", "cost": 4, "ready": False,
            "evolution_ready": False, "evolution_charges": 0, "evolution_required": None,
        })
        self.assertEqual(row["hand_details"][0], {
            "index": 0, "name": "knight", "cost": 3, "ready": True,
            "evolution_ready": True, "evolution_charges": 2, "evolution_required": 2,
        })
        self.assertEqual(row["own_deck"], ["knight", "fireball"])
        self.assertEqual(row["opponent_elixir"], {
            "low": 2.123456789, "high": 6.234567891, "leaked": 0.345678912, "misses": 1,
        })
        self.assertEqual(row["opponent_cycle"], {
            "known_cards": ["minions", "arrows"],
            "play_log": ["arrows", "minions", "arrows"],
            "hand": None,
            "hand_excluded": ["minions"],
            "unseen_count": 6,
            "evolution_charges": {"minions": 1},
            "evolution_ready": ["minions"],
            "ready_in_hand": [],
            "broken": True,
        })

    def test_decision_trace_row_captures_non_battle_with_unknown_fields(self):
        row = self.module.decision_trace_row(
            10, 124.0, _state(screen="defeat"), wait_action(), None, None, driver_called=False
        )
        self.assertEqual(row["screen"], "defeat")
        self.assertEqual(row["engine"]["action"], "wait")
        self.assertNotIn("policy", row)
        self.assertIsNone(row["next_card"])
        self.assertIsNone(row["time_left_s"])
        self.assertEqual(row["units"], [])
        self.assertEqual(row["towers"], {})

    def test_decision_trace_loop_clears_bypassed_policy_and_logs_final_result(self):
        for enabled in (True, False):
            with self.subTest(trace_enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                firstlight = self._policy()
                firstlight.trace_enabled = False
                firstlight.last_trace = {"reason": "prior_frame"}
                observed_at_tick = []
                inference_trace = {"inferred": True, "gate": 0}
                lethal = play_action(0, 9.5, 5.5, reason="lethal:spell:enemy_left")
                frames = iter((
                    (_state(), wait_action()),
                    (_state(elapsed_s=10.16), lethal),
                    (_state(screen="victory", elapsed_s=10.32), wait_action()),
                ))

                def tick_frame(frame, elapsed, *, overtime=False):
                    pair = next(frames, None)
                    if pair is None:
                        raise KeyboardInterrupt  # 防止迴圈停止條件失效時掛住測試。
                    state, action = pair
                    observed_at_tick.append(dict(firstlight.last_trace))
                    # 只有首幀呼叫 FirstLight；後兩幀模擬斬殺接管及結算。
                    if len(observed_at_tick) == 1 and firstlight.trace_enabled:
                        firstlight.last_trace = inference_trace.copy()
                    return SimpleNamespace(state=state, action=action, gesture=None, timings_ms={})

                engine = Mock(tick_frame=Mock(side_effect=tick_frame))
                trace_path = Path(tmp) / "decisions.jsonl"
                argv = ["--max-matches", "1"]
                if enabled:
                    argv.extend(("--decision-trace", str(trace_path)))
                serialize = self._run_offline_loop(
                    firstlight, engine, argv, preview=Mock(return_value=(-1, None))
                )
                self.assertEqual(engine.tick_frame.call_count, 3)

                if enabled:
                    self.assertEqual(observed_at_tick, [{}, {}, {}])
                    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual([row["frame"] for row in rows], [1, 2, 3])
                    self.assertEqual([row["screen"] for row in rows], ["battle", "battle", "victory"])
                    self.assertEqual([row["policy"] for row in rows], [inference_trace, {}, {}])
                    self.assertEqual(rows[1]["engine"]["reason"], lethal.reason)
                    self.assertFalse(any(row["driver_called"] for row in rows))
                else:
                    self.assertEqual(observed_at_tick, [{"reason": "prior_frame"}] * 3)
                    self.assertFalse(firstlight.trace_enabled)
                    serialize.assert_not_called()
                    self.assertFalse(trace_path.exists())

    def test_decision_trace_loop_logs_execution_failure_and_recovers(self):
        class GateNet(_FakeNet):
            def act(self, batch, state, validate=False, *, collect_gate_play_prob=False):
                output = super().act(batch, state, validate)
                if collect_gate_play_prob:
                    return replace(output, gate_play_prob=output.log_prob.new_tensor([0.8125]))
                return output

        for enabled, driver_called in ((True, False), (True, True), (False, True)):
            with self.subTest(enabled=enabled, driver_called=driver_called), tempfile.TemporaryDirectory() as tmp:
                firstlight = self._policy(GateNet())
                firstlight.trace_enabled = False
                state = _state(elapsed_s=10.123456789, phase=2, time_left_s=65.234567891)
                engine = SimpleNamespace(on_execution_failure=None, in_battle=True, reset_match=lambda: None)
                gesture = SimpleNamespace(samples=((0, 0), (1, 1))) if driver_called else None
                error = OSError("driver send failed") if driver_called else ValueError("gesture failed")

                def tick_frame(frame, elapsed, *, overtime=False):
                    if engine.tick_frame.call_count == 1:
                        action = firstlight.choose(state)
                        if engine.on_execution_failure is not None:
                            engine.on_execution_failure(state, action, gesture, driver_called, error)
                        raise error
                    return SimpleNamespace(
                        state=_state(elapsed_s=10.28), action=wait_action(), gesture=None, timings_ms={}
                    )

                engine.tick_frame = Mock(side_effect=tick_frame)
                trace_path = Path(tmp) / "decisions.jsonl"
                argv = ["--decision-trace", str(trace_path)] if enabled else []
                serialize = self._run_offline_loop(
                    firstlight, engine, argv, preview=Mock(side_effect=((-1, None), (ord("q"), None)))
                )
                self.assertEqual(engine.tick_frame.call_count, 2)
                if enabled:
                    self.assertIsNotNone(engine.on_execution_failure)
                    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual([row["frame"] for row in rows], [1, 2])
                    failed, recovered = rows
                    self.assertEqual(failed["execution_error"], {"type": type(error).__name__, "message": str(error)})
                    self.assertIs(failed["driver_called"], driver_called)
                    self.assertIs(failed["gesture"], driver_called)
                    self.assertLessEqual(failed["mono_exact"], recovered["mono_exact"])
                    self.assertEqual(failed["elapsed_s_exact"], state.elapsed_s)
                    self.assertEqual(failed["time_left_s"], state.time_left_s)
                    self.assertEqual(failed["phase"], 2)
                    self.assertEqual(failed["hand"][0]["name"], "knight")
                    self.assertEqual(failed["engine"]["action"], "play")
                    self.assertTrue(failed["policy"]["inferred"])
                    self.assertEqual(failed["policy"]["gate"], 1)
                    self.assertEqual(failed["policy"]["gate_play_prob"], 0.8125)
                    self.assertNotIn("execution_error", recovered)
                else:
                    self.assertIsNone(engine.on_execution_failure)
                    serialize.assert_not_called()
                    self.assertFalse(trace_path.exists())


if __name__ == "__main__":
    unittest.main()
