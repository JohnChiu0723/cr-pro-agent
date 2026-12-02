"""決策追蹤：分清每一幀是沒推論、模型選 WAIT、還是送出後被攔截。"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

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
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, play_action, wait_action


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

    def act(self, batch, state, validate=False):
        import torch

        del validate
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

    def _policy(self) -> FirstLightPolicy:
        policy = FirstLightPolicy(
            _FakeNet(),
            {"raw_card_ids": tuple(range(30)), "name_to_vocab": {"knight": 4}},
            temperature=0.0,
        )
        policy.trace_enabled = True
        return policy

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


if __name__ == "__main__":
    unittest.main()
