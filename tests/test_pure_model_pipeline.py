"""純模型、4 Hz 節拍、手牌 CNN、單位平滑，以及實機套件的 import 邊界。"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Gesture
from cr_agent.loop.engine import Engine, Observation
from cr_agent.perception.card_cnn import IMAGE_SIZE, CardSlotCNN
from cr_agent.perception.hud_reader import TemplateCardClassifier, build_card_classifier
from cr_agent.perception.unit_tracker import UnitTracker
from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_policy import FirstLightPolicy
from cr_agent.policy.firstlight_v4.tensors import ActionSequenceV4, PolicyOutputV4, RecurrentPolicyStateV4
from cr_agent.policy.firstlight_v4.catalogs import UNKNOWN_CARD_VOCAB_ID
from cr_agent.policy.firstlight_v4.config import ModelConfigV4
from cr_agent.policy.tactical_guard import TacticalGuard
from cr_agent.state.schemas import CardSlot, ElixirInterval, TowerState, UnitState, play_action, wait_action
from cr_agent.state.tables import CardStats, Catalog
from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.state.schemas import GameState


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
}


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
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


def torch_equal(left, right) -> bool:
    import torch

    return bool(torch.equal(left, right))


def _guard_catalog() -> Catalog:
    return Catalog(
        {
            "fireball": CardStats("fireball", 4, "spell", crown_tower_damage=572),
            "ice_spirit": CardStats("ice_spirit", 1, "troop"),
            "knight": CardStats("knight", 3, "troop"),
        }
    )


class PureModelTests(unittest.TestCase):
    def test_firstlight_defaults_to_pure_model_and_the_guard_flag_wins(self):
        module = _load_script("run_live.py")
        self.assertTrue(module.resolve_pure_model("firstlight", pure_model=False, use_tactical_guard=False))
        self.assertFalse(module.resolve_pure_model("firstlight", pure_model=True, use_tactical_guard=True))
        self.assertFalse(module.resolve_pure_model("rule", pure_model=False, use_tactical_guard=False))
        self.assertTrue(module.resolve_pure_model("rule", pure_model=True, use_tactical_guard=False))
        self.assertTrue(module.resolve_pure_model("bc", pure_model=True, use_tactical_guard=False))

    def test_pure_model_leaves_the_network_action_untouched(self):
        class FirstLightPolicy:
            def choose(self, state):
                del state
                return play_action(0, 5.6, 8.1, reason="firstlight")

        catalog = _guard_catalog()
        guard = TacticalGuard(
            FirstLightPolicy(),
            catalog,
            ANCHORS,
            kite_cards={"ice_spirit"},
            bypass_geometry_snap=False,
        )
        pure = Engine(BeliefEngine({}), guard, detector=object(), bc_weights=None, pure_model=True)
        wrapped = Engine(BeliefEngine({}), guard, detector=object(), bc_weights=None, pure_model=False)
        self.assertIs(pure.policy, guard.inner)
        self.assertIs(wrapped.policy, guard)
        kite = Observation(
            elapsed_s=6.0,
            own_elixir=6.0,
            hand=_hand("ice_spirit", 1, True),
            units=(UnitState("knight", "unit", "enemy", 4.0, 10.0, hp_ratio=0.8),),
            screen="battle",
        )
        raw = pure.tick_observation(kite)
        snapped = wrapped.tick_observation(kite)
        self.assertEqual(raw.action.reason, "firstlight")
        self.assertEqual((raw.action.target_x, raw.action.target_y), (5.6, 8.1))
        self.assertTrue(snapped.action.reason.startswith("snap:"))
        lethal = Observation(
            elapsed_s=6.0,
            own_elixir=6.0,
            hand=_hand("fireball", 4, True),
            towers={"enemy_left": TowerState(hp=100.0, hp_ratio=0.05)},
            screen="battle",
        )
        kept = pure.tick_observation(lethal)
        killed = wrapped.tick_observation(lethal)
        self.assertEqual(kept.action.reason, "firstlight")
        self.assertEqual((kept.action.target_x, kept.action.target_y), (5.6, 8.1))
        self.assertTrue(killed.action.reason.startswith("lethal:"))

    def test_a_rejected_bottom_tile_is_not_played_six_times(self):
        class Repeat:
            def __init__(self, y=2.5) -> None:
                self.n, self.y = 0, y

            def choose(self, state):
                del state
                self.n += 1
                return play_action(3, 9.5 if self.n % 2 else 8.5, self.y, reason="firstlight")

        catalog = Catalog(
            {
                "giant": CardStats("giant", 5, "troop"),
                "fireball": CardStats("fireball", 4, "spell"),
            }
        )
        hand = (
            CardSlot(0, "fireball", 4, True),
            CardSlot(1, "mini_pekka", 4, True),
            CardSlot(2, "arrows", 3, True),
            CardSlot(3, "giant", 5, True),
        )
        # On the king tower: moved in front of it, and tried once. Behind it is a real tile.
        for y, expected in ((2.5, [4.5]), (0.5, [0.5, 0.5])):
            engine = Engine(
                BeliefEngine({"giant": 5}),
                Repeat(y),
                catalog,
                detector=object(),
                bc_weights=None,
                pure_model=True,
            )
            sent = []
            for stamp in (0.02, 1.22, 1.9, 3.22, 4.03, 5.22):
                result = engine.tick_observation(Observation(stamp, 9.6, hand, screen="battle"))
                if result.action.kind == "play":
                    sent.append((result.action.target_x, result.action.target_y))
            self.assertEqual([item[1] for item in sent], expected)
            self.assertEqual(len(set(sent)), len(sent))
        spell = Engine(
            BeliefEngine({"fireball": 4}),
            Repeat(),
            catalog,
            detector=object(),
            bc_weights=None,
            pure_model=True,
        )
        spell.policy.choose = lambda state: play_action(0, 9.0, 2.0, reason="spell")
        kept = spell.tick_observation(Observation(0.2, 6.0, hand, screen="battle"))
        self.assertEqual((kept.action.target_x, kept.action.target_y), (9.0, 2.0))
        landed = Engine(
            BeliefEngine({"giant": 5}),
            Repeat(),
            catalog,
            detector=object(),
            bc_weights=None,
            pure_model=True,
        )
        first = landed.tick_observation(Observation(0.2, 9.6, hand, screen="battle"))
        self.assertEqual(first.action.target_y, 4.5)
        second = landed.tick_observation(Observation(1.6, 4.0, hand, screen="battle"))
        self.assertEqual(second.action.kind, "play")
        self.assertEqual(second.action.target_y, 4.5)
        lifted = TacticalGuard(
            Repeat(),
            catalog,
            {},
            bypass_geometry_snap=True,
        ).choose(_state(hand=hand, own_elixir=9.6))
        self.assertEqual(lifted.target_y, 4.5)

    def test_ready_slots_stay_legal_without_a_recognized_name(self):
        adapter = FirstLightAdapter(ModelConfigV4(), {"knight": 4}, tuple(range(30)))
        hand = (
            CardSlot(0, None, 0, True),
            CardSlot(1, "knight", 3, False),
            CardSlot(2, None, 0, False),
            CardSlot(3, "missing_card", 9, True),
        )
        _batch, plan = adapter.encode(_state(hand=hand, own_elixir=0.0))
        self.assertEqual([item["legal"] for item in plan], [True, False, False, True])
        self.assertEqual(plan[0]["vocab"], UNKNOWN_CARD_VOCAB_ID)
        self.assertGreaterEqual(plan[3]["vocab"], 2)
        blank = tuple(CardSlot(index, None, 0, True) for index in range(4))
        batch, full = adapter.encode(_state(hand=blank, own_elixir=1.0))
        self.assertTrue(all(item["legal"] for item in full))
        self.assertEqual(int(batch.candidates.mask.sum().item()), 4)

    def test_physical_placement_masks_follow_engine_geometry(self):
        catalog = Catalog(
            {
                "knight": CardStats("knight", 3, "troop"),
                "cannon": CardStats("cannon", 3, "building"),
                "fireball": CardStats("fireball", 4, "spell"),
                "arrows": CardStats("arrows", 3, "spell"),
                "miner": CardStats("miner", 3, "troop"),
                "the_log": CardStats("the_log", 2, "spell"),
                "barbarian_barrel": CardStats("barbarian_barrel", 2, "spell"),
                "royal_delivery": CardStats("royal_delivery", 3, "spell"),
                "goblin_barrel": CardStats("goblin_barrel", 3, "spell"),
                "goblin_drill": CardStats("goblin_drill", 4, "building"),
                "graveyard": CardStats("graveyard", 5, "spell"),
            }
        )
        names = {
            "knight": 4,
            "fireball": 5,
            "the_log": 6,
            "miner": 7,
            "arrows": 8,
            "cannon": 9,
            "graveyard": 10,
            "goblin_drill": 11,
            "goblin_barrel": 12,
            "royal_delivery": 13,
            "barbarian_barrel": 14,
        }
        adapter = FirstLightAdapter(ModelConfigV4(), names, tuple(range(30)), catalog)
        hand = (
            CardSlot(0, "knight", 3, True),
            CardSlot(1, "fireball", 4, True),
            CardSlot(2, "the_log", 2, True),
            CardSlot(3, None, 0, True),
        )
        batch, plan = adapter.encode(_state(hand=hand))
        knight = batch.candidates.placement[0, 0]
        fireball = batch.candidates.placement[0, 1]
        the_log = batch.candidates.placement[0, 2]
        unknown = batch.candidates.placement[0, 3]
        self.assertFalse(bool(knight[15, 8].item()))
        self.assertFalse(bool(knight[16, 8].item()))
        self.assertTrue(bool(knight[15, 2].item()))
        self.assertFalse(bool(knight[6, 3].item()))
        self.assertFalse(bool(knight[4, 9].item()))
        self.assertTrue(bool(knight[5, 9].item()))
        self.assertTrue(bool(knight[4, 11].item()))
        self.assertTrue(bool(knight[10, 8].item()))
        self.assertFalse(bool(knight[17, 2].item()))
        self.assertEqual(plan[0]["legal_tiles"], 231)
        from cr_agent.policy.firstlight_v4.config import TOWER_FEATURE_NAMES

        hp_index = TOWER_FEATURE_NAMES.index("hitpoints_ratio")
        self.assertAlmostEqual(float(batch.towers.features[0, 4, hp_index]), 1.0)
        self.assertAlmostEqual(float(batch.towers.features[0, 5, hp_index]), 1.0)
        self.assertTrue(torch_equal(unknown, knight))
        self.assertFalse(bool(unknown[15, 8].item()))
        self.assertFalse(bool(unknown[6, 3].item()))
        self.assertFalse(bool(unknown[25, 8].item()))
        standing = _state(
            hand=hand,
            towers={
                "enemy_left": TowerState(hp=2400.0, hp_ratio=1.0),
                "enemy_right": TowerState(hp=2400.0, hp_ratio=1.0),
            },
        )
        standing_knight = adapter.encode(standing)[0].candidates.placement[0, 0]
        self.assertFalse(bool(standing_knight[17, 2].item()))
        self.assertFalse(bool(standing_knight[17, 9].item()))
        left_down = _state(hand=hand, towers={"enemy_left": TowerState(hp=0.0, hp_ratio=0.0)})
        opened = adapter.encode(left_down)[0].candidates.placement[0, 0]
        self.assertTrue(bool(opened[17, 2].item()))
        self.assertTrue(bool(opened[17, 8].item()))
        self.assertFalse(bool(opened[17, 0].item()))
        self.assertFalse(bool(opened[17, 9].item()))
        adapter.reset()
        right_down = _state(hand=hand, towers={"enemy_right": TowerState(hp=0.0, hp_ratio=0.0)})
        opened_right = adapter.encode(right_down)[0].candidates.placement[0, 0]
        self.assertTrue(bool(opened_right[17, 9].item()))
        self.assertTrue(bool(opened_right[22, 17].item()))
        self.assertFalse(bool(opened_right[17, 8].item()))
        self.assertFalse(bool(opened_right[17, 2].item()))
        self.assertEqual(int(fireball.sum().item()), 18 * 32)
        self.assertTrue(bool(fireball[0, 0].item()))
        self.assertTrue(bool(fireball[31, 17].item()))
        self.assertTrue(bool(fireball[15, 8].item()))
        self.assertTrue(bool(fireball[6, 3].item()))
        self.assertEqual(int(the_log.sum().item()), 17 * 18)
        self.assertTrue(bool(the_log[:17].all().item()))
        self.assertFalse(bool(the_log[17:].any().item()))
        self.assertTrue(bool(the_log[10, 8].item()))
        self.assertFalse(bool(the_log[25, 8].item()))
        adapter.reset()
        opened_log = adapter.encode(left_down)[0].candidates.placement[0, 2]
        self.assertTrue(bool(opened_log[17, 0].item()))
        self.assertTrue(bool(opened_log[22, 8].item()))
        self.assertFalse(bool(opened_log[17, 9].item()))
        self.assertFalse(bool(opened_log[25, 8].item()))
        self.assertEqual(int(opened_log.sum().item()), 17 * 18 + 6 * 9)
        self.assertGreater(plan[0]["legal_tiles"], 0)

        def mask_of(name: str, towers=None):
            adapter.reset()
            encoded, built = adapter.encode(_state(hand=_hand(name, 3, True), towers=towers or {}))
            return encoded.candidates.placement[0, 0], built

        arrows, _arrows_plan = mask_of("arrows")
        self.assertEqual(int(arrows.sum().item()), 18 * 32)
        royal, _royal_plan = mask_of("royal_delivery")
        barrel, _barrel_plan = mask_of("barbarian_barrel")
        self.assertTrue(torch_equal(royal, fireball))
        self.assertTrue(torch_equal(barrel, the_log))
        royal_closed, _closed_plan = mask_of("royal_delivery", {"enemy_left": TowerState(hp=None, hp_ratio=None)})
        self.assertTrue(bool(royal_closed[17, 2].item()))
        self.assertTrue(bool(royal_closed[25, 8].item()))
        miner, miner_plan = mask_of("miner")
        self.assertEqual(miner_plan[0]["name"], "miner")
        self.assertTrue(bool(miner[25, 8].item()))
        self.assertFalse(bool(miner[25, 3].item()))
        self.assertFalse(bool(miner[15, 8].item()))
        self.assertFalse(bool(miner[6, 3].item()))
        self.assertFalse(bool(miner[4, 9].item()))
        self.assertEqual(miner_plan[0]["legal_tiles"], 454)
        miner_open, miner_open_plan = mask_of("miner", {"enemy_left": TowerState(hp=0.0)})
        self.assertTrue(bool(miner_open[25, 3].item()))
        self.assertFalse(bool(miner_open[25, 14].item()))
        self.assertEqual(miner_open_plan[0]["legal_tiles"], 463)
        drill, drill_plan = mask_of("goblin_drill")
        self.assertTrue(torch_equal(drill, miner))
        self.assertEqual(drill_plan[0]["legal_tiles"], 454)
        graveyard, grave_plan = mask_of("graveyard")
        goblin_barrel, goblin_plan = mask_of("goblin_barrel")
        self.assertTrue(torch_equal(graveyard, goblin_barrel))
        self.assertTrue(torch_equal(graveyard, fireball))
        self.assertTrue(bool(graveyard[15, 8].item()))
        self.assertTrue(bool(graveyard[25, 8].item()))
        self.assertTrue(bool(graveyard[6, 3].item()))
        self.assertTrue(bool(graveyard[25, 3].item()))
        self.assertTrue(bool(graveyard[4, 9].item()))
        self.assertEqual(grave_plan[0]["legal_tiles"], 18 * 32)
        self.assertEqual(goblin_plan[0]["legal_tiles"], 18 * 32)
        cannon, _cannon_plan = mask_of("cannon")
        self.assertTrue(bool(cannon[10, 8].item()))
        self.assertFalse(bool(cannon[15, 2].item()))
        self.assertFalse(bool(cannon[0, 8].item()))
        self.assertFalse(bool(cannon[6, 3].item()))
        self.assertFalse(bool(cannon[25, 8].item()))

    def test_missing_bar_stays_full_until_the_tower_was_hurt(self):
        from cr_agent.policy.firstlight_v4.config import TOWER_FEATURE_NAMES

        adapter = FirstLightAdapter(ModelConfigV4(), {"knight": 4}, tuple(range(30)), Catalog({"knight": CardStats("knight", 3, "troop")}))
        hand = _hand("knight", 3, True)
        blank = {
            "enemy_left": TowerState(hp=None, hp_ratio=None),
            "enemy_right": TowerState(hp=None, hp_ratio=None),
        }
        hp_index = TOWER_FEATURE_NAMES.index("hitpoints_ratio")
        batch, plan = adapter.encode(_state(hand=hand, towers=blank))
        self.assertEqual(plan[0]["legal_tiles"], 231)
        self.assertNotEqual(plan[0]["legal_tiles"], 337)
        self.assertAlmostEqual(float(batch.towers.features[0, 4, hp_index]), 1.0)
        self.assertAlmostEqual(float(batch.towers.features[0, 5, hp_index]), 1.0)
        self.assertFalse(bool(batch.candidates.placement[0, 0, 17, 2].item()))
        adapter.encode(_state(hand=hand, towers={"enemy_left": TowerState(hp_ratio=0.96), "enemy_right": TowerState(hp_ratio=0.8)}))
        gone = {
            "enemy_left": TowerState(hp=None, hp_ratio=None),
            "enemy_right": TowerState(hp=None, hp_ratio=None),
        }
        batch, plan = adapter.encode(_state(hand=hand, towers=gone))
        self.assertAlmostEqual(float(batch.towers.features[0, 4, hp_index]), 1.0)
        self.assertAlmostEqual(float(batch.towers.features[0, 5, hp_index]), 0.0)
        self.assertFalse(bool(batch.candidates.placement[0, 0, 17, 2].item()))
        self.assertTrue(bool(batch.candidates.placement[0, 0, 17, 9].item()))
        self.assertEqual(plan[0]["legal_tiles"], 284)
        adapter.encode(_state(hand=hand, towers={"enemy_left": TowerState(hp_ratio=0.4)}))
        batch, plan = adapter.encode(_state(hand=hand, towers=gone))
        self.assertAlmostEqual(float(batch.towers.features[0, 4, hp_index]), 0.0)
        self.assertTrue(bool(batch.candidates.placement[0, 0, 17, 2].item()))
        self.assertTrue(bool(batch.candidates.placement[0, 0, 17, 9].item()))
        self.assertEqual(plan[0]["legal_tiles"], 337)
        fresh = adapter
        fresh.reset()
        batch, plan = fresh.encode(_state(hand=hand, towers={"enemy_right": TowerState(hp_ratio=0.01)}))
        self.assertAlmostEqual(float(batch.towers.features[0, 5, hp_index]), 0.0)
        self.assertTrue(bool(batch.candidates.placement[0, 0, 17, 9].item()))
        self.assertFalse(bool(batch.candidates.placement[0, 0, 17, 2].item()))
        fresh.reset()
        batch, plan = fresh.encode(_state(hand=hand, towers=blank, screen="battle"))
        self.assertEqual(plan[0]["legal_tiles"], 231)

    def test_tower_at_minimum_live_ratio_is_not_dead_and_down_tower_can_recover(self):
        adapter = FirstLightAdapter(ModelConfigV4(), {"knight": 4}, tuple(range(30)))
        self.assertEqual(adapter._advance_tower("enemy_left", TowerState(hp_ratio=0.02)), 0.02)
        adapter._tower_down.add("enemy_left")
        self.assertEqual(adapter._advance_tower("enemy_left", TowerState()), 0.0)
        self.assertEqual(adapter._advance_tower("enemy_left", TowerState(hp_ratio=0.02)), 0.02)
        self.assertNotIn("enemy_left", adapter._tower_down)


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
        gate = torch.tensor([1], dtype=torch.long, device=batch.candidates.mask.device)
        count = torch.tensor([1], dtype=torch.long, device=batch.candidates.mask.device)
        candidate = torch.tensor([[0]], dtype=torch.long, device=batch.candidates.mask.device)
        target = torch.tensor([[188]], dtype=torch.long, device=batch.candidates.mask.device)
        delay = torch.tensor([[0]], dtype=torch.long, device=batch.candidates.mask.device)
        actions = ActionSequenceV4(
            gate=gate,
            micro_action_count=count,
            candidate_index=candidate,
            candidate_uid=torch.tensor([[1]], dtype=torch.long, device=batch.candidates.mask.device),
            target_cell=target,
            delay_offset_bin=delay,
        )
        next_state = RecurrentPolicyStateV4(hidden=state.hidden.clone(), cell=state.cell.clone())
        return PolicyOutputV4(
            actions=actions,
            log_prob=torch.tensor([math.log(0.9)], dtype=torch.float32, device=batch.candidates.mask.device),
            entropy=torch.zeros(1, dtype=torch.float32, device=batch.candidates.mask.device),
            value=torch.zeros(1, dtype=torch.float32, device=batch.candidates.mask.device),
            next_state=next_state,
        )

    sample_for_ppo_rollout = act


class FixedCadenceTests(unittest.TestCase):
    def setUp(self):
        self.policy = FirstLightPolicy(
            _FakeNet(), {"raw_card_ids": tuple(range(30)), "name_to_vocab": {"knight": 4}},
        )

    def test_sixty_seconds_at_160_ms_per_frame_stays_near_250_ms(self):
        inference_times = []
        for frame in range(376):  # Includes t=0 and t=60.
            elapsed = frame * 0.16
            if self.policy.choose(_state(elapsed_s=elapsed)).reason != "policy_clock":
                inference_times.append(elapsed)
        self.assertEqual(len(inference_times), 241)
        self.assertEqual(self.policy.policy_steps, len(inference_times))
        self.assertAlmostEqual((inference_times[-1] - inference_times[0]) / 240, 0.25, delta=0.002)

    def test_stall_reanchors_without_catchup(self):
        for after_stall in (10.5, 25.0):
            with self.subTest(after_stall=after_stall):
                self.policy.choose(_state(screen="non_battle", elapsed_s=0.0))
                self.policy.choose(_state(elapsed_s=10.0))
                before = self.policy.policy_steps
                self.policy.choose(_state(elapsed_s=after_stall))
                self.assertEqual(self.policy.policy_steps, before + 1)
                for lag in (0.0, 0.01, 0.16):
                    action = self.policy.choose(_state(elapsed_s=after_stall + lag))
                    self.assertEqual(action.reason, "policy_clock")
                    self.assertEqual(self.policy.policy_steps, before + 1)
                self.policy.choose(_state(elapsed_s=after_stall + 0.25))
                self.assertEqual(self.policy.policy_steps, before + 2)

    def test_rewind_from_skipped_frame_infers_immediately(self):
        self.policy.choose(_state(elapsed_s=10.0))
        self.assertEqual(self.policy.choose(_state(elapsed_s=10.16)).reason, "policy_clock")
        resets = self.policy.adapter.resets
        self.policy.choose(_state(elapsed_s=10.08))
        self.assertEqual(self.policy.policy_steps, 2)
        self.assertEqual(self.policy.adapter.resets, resets + 1)
        self.assertEqual(self.policy.choose(_state(elapsed_s=10.32)).reason, "policy_clock")

    def test_adapter_reset_is_checked_even_on_early_frame(self):
        self.policy.choose(_state(elapsed_s=10.0))
        resets = self.policy.adapter.resets
        self.policy.adapter.needs_reset = lambda state: True
        self.policy.choose(_state(elapsed_s=10.01))
        self.assertEqual(self.policy.policy_steps, 2)
        self.assertEqual(self.policy.adapter.resets, resets + 1)

    def test_engine_non_battle_restarts_cadence_with_monotonic_time(self):
        for engine_policy in (self.policy, TacticalGuard(self.policy, _guard_catalog(), ANCHORS)):
            with self.subTest(policy=type(engine_policy).__name__):
                engine = Engine(BeliefEngine({}), engine_policy, detector=object(), bc_weights=None)
                hand = _hand("knight", 3, True)
                engine.tick_observation(Observation(elapsed_s=10.0, own_elixir=6.0, hand=hand, screen="battle"))
                before = self.policy.policy_steps
                resets = self.policy.adapter.resets
                out = engine.tick_observation(
                    Observation(elapsed_s=10.01, own_elixir=6.0, hand=hand, screen="non_battle")
                )
                self.assertEqual(out.action.kind, "wait")
                self.assertEqual(self.policy.policy_steps, before)
                self.assertEqual(self.policy.adapter.resets, resets + 1)
                engine.tick_observation(Observation(elapsed_s=10.02, own_elixir=6.0, hand=hand, screen="battle"))
                self.assertEqual(self.policy.policy_steps, before + 1)

    def test_training_reset_restarts_cadence_without_timestamp_rewind(self):
        from scripts.auto_rl_train import reset_match

        engine = Engine(BeliefEngine({}), self.policy, detector=object(), bc_weights=None)
        self.policy.choose(_state(elapsed_s=0.0))
        reset_match(engine)
        self.policy.choose(_state(elapsed_s=0.0))
        self.assertEqual(self.policy.policy_steps, 2)


class ExecutionFailureTraceTests(unittest.TestCase):
    def test_failed_execution_exposes_decision_once_and_preserves_original_error(self):
        for failure_stage in ("gesture", "driver", "diagnostic_callback"):
            with self.subTest(stage=failure_stage):
                policy = FirstLightPolicy(
                    _FakeNet(), {"raw_card_ids": tuple(range(30)), "name_to_vocab": {"knight": 4}},
                )
                error = OSError("execution failed")
                gesture = Gesture("tap", 0, 0.0, ())
                driver = Mock(send=Mock(side_effect=error))
                engine = Engine(
                    BeliefEngine({}), policy, detector=object(), bc_weights=None,
                    calibration=Mock(), humanizer=Mock(), driver=driver, execute=True,
                )
                engine._gesture = Mock(return_value=gesture, side_effect=error if failure_stage == "gesture" else None)
                callback_error = OSError("diagnostics could not be written")
                failure = Mock(side_effect=callback_error if failure_stage == "diagnostic_callback" else None)
                engine.on_execution_failure = failure
                observation = Observation(elapsed_s=3.0, own_elixir=6.0, hand=_hand("knight", 3, True))

                with self.assertRaises(OSError) as caught:
                    engine.tick_observation(observation)
                self.assertIs(caught.exception, error)
                self.assertEqual(policy.policy_steps, 1)
                failure.assert_called_once()
                state, action, attempted_gesture, driver_called, exception = failure.call_args.args
                self.assertEqual(state.elapsed_s, observation.elapsed_s)
                self.assertEqual(state.hand, observation.hand)
                self.assertEqual(action.kind, "play")
                self.assertIs(exception, error)
                self.assertEqual(driver_called, failure_stage != "gesture")
                self.assertIs(attempted_gesture, gesture if driver_called else None)
                self.assertEqual(driver.send.call_count, int(driver_called))


class PolicyClockTests(unittest.TestCase):
    policy: FirstLightPolicy

    @classmethod
    def setUpClass(cls):
        if not (WEIGHTS / "hog26.pt").is_file() or not (WEIGHTS / "catalog_bundle.pt").is_file():
            raise unittest.SkipTest("需要 models/firstlight 權重")
        cls.policy = FirstLightPolicy.load(str(WEIGHTS / "hog26.pt"))

    def test_intermediate_frames_do_not_step_the_lstm(self):
        import torch

        self.assertEqual(self.policy.policy_tick_hz, 4.0)
        self.policy.choose(_state(screen="non_battle", elapsed_s=0.0))
        self.policy.choose(_state(elapsed_s=10.0))
        hidden = self.policy._recurrent.hidden.detach().clone()
        cell = self.policy._recurrent.cell.detach().clone()
        hidden_ptr = self.policy._recurrent.hidden.data_ptr()
        cell_ptr = self.policy._recurrent.cell.data_ptr()
        steps = self.policy.policy_steps
        mid = self.policy.choose(_state(elapsed_s=10.16))
        self.assertEqual(mid.kind, "wait")
        self.assertEqual(mid.reason, "policy_clock")
        self.assertEqual(self.policy.policy_steps, steps)
        self.assertEqual(self.policy._recurrent.hidden.data_ptr(), hidden_ptr)
        self.assertEqual(self.policy._recurrent.cell.data_ptr(), cell_ptr)
        self.assertTrue(torch.equal(self.policy._recurrent.hidden, hidden))
        self.assertTrue(torch.equal(self.policy._recurrent.cell, cell))
        self.policy.choose(_state(elapsed_s=10.25))
        self.assertGreater(self.policy.policy_steps, steps)

    def test_zero_temperature_is_stable_and_cuda_graph_stays_under_8ms(self):
        import torch

        state = _state(hand=_hand("knight", 3, True), elapsed_s=40.0)
        seen = []
        for _ in range(5):
            self.policy._reset_memory()
            action = self.policy.choose(state)
            seen.append((action.kind, action.card_slot, action.target_x, action.target_y))
        self.assertEqual(len(set(seen)), 1)
        self.assertEqual(self.policy.temperature, 0.0)
        if self.policy.device.type != "cuda":
            return
        self.assertTrue(self.policy._graphs)
        placement = next(iter(self.policy._graphs.values()))["batch"].candidates.placement
        self.assertFalse(bool(placement[0, 0, 15, 8].item()))
        self.assertFalse(bool(placement[0, 0, 6, 3].item()))
        self.assertTrue(bool(placement[0, 0, 10, 8].item()))
        steps = self.policy.policy_steps
        samples = []
        for index in range(8):
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            started.record()
            self.policy.choose(_state(elapsed_s=41.0 + index * 0.25))
            finished.record()
            torch.cuda.synchronize()
            samples.append(started.elapsed_time(finished))
        self.assertEqual(self.policy.policy_steps, steps + len(samples))
        samples.sort()
        median = samples[len(samples) // 2]
        self.assertLess(median, 8.0, f"FirstLight 前向中位數 {median:.2f} ms")


class CardCnnTests(unittest.TestCase):
    def test_forward_shape_and_cuda_batch_latency(self):
        import torch

        classes = 32
        model = CardSlotCNN(classes).eval()
        batch = torch.rand(5, 3, IMAGE_SIZE, IMAGE_SIZE)
        output = model(batch)
        self.assertEqual(tuple(output.shape), (5, classes))
        if not torch.cuda.is_available():
            self.skipTest("沒有 CUDA")
        model.to("cuda")
        cuda_batch = batch.to("cuda")
        for _ in range(5):
            model(cuda_batch)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        finish = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(30):
            model(cuda_batch)
        finish.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(finish) / 30.0
        self.assertLess(elapsed, 2.0, f"CardSlotCNN 批次 {elapsed:.3f} ms")

    def test_hud_uses_the_cnn_when_the_checkpoint_exists(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            missing = build_card_classifier(root, model_path=root / "card_cnn.pt")
            self.assertIsInstance(missing, TemplateCardClassifier)
            model = CardSlotCNN(2)
            weights = root / "card_cnn.pt"
            meta = root / "card_cnn_meta.json"
            torch.save({"state_dict": model.state_dict()}, weights)
            meta.write_text(
                json.dumps({"classes": ["archers", "knight"], "image_size": IMAGE_SIZE}),
                encoding="utf-8",
            )
            loaded = build_card_classifier(root, model_path=weights, meta_path=meta)
            self.assertEqual(type(loaded).__name__, "CardSlotCNNClassifier")
            import numpy as np

            name = loaded.identify(np.zeros((90, 70, 3), dtype=np.uint8))
            self.assertIn(name, {"archers", "knight"})

    def test_empty_label_and_low_score_are_not_a_card(self):
        from cr_agent.perception.card_cnn import accept_card

        self.assertIsNone(accept_card("empty", 0.99, 0.4))
        self.assertIsNone(accept_card("unknown", 0.99, 0.4))
        self.assertIsNone(accept_card("minions", 0.39, 0.4))
        self.assertEqual(accept_card("archers", 0.4, 0.4), "archers")


class UnitTrackerTests(unittest.TestCase):
    def test_short_gaps_stay_then_drop_after_the_hold(self):
        unit = UnitState("knight", "unit", "enemy", 4.0, 10.0, hp_ratio=0.8)
        tracker = UnitTracker()
        self.assertEqual(tracker.max_hold_frames, 8)
        first = tracker.update([unit])
        tracker.update([unit])
        self.assertEqual(len(first), 1)
        self.assertFalse(tracker.held[0])
        for _ in range(8):
            held = tracker.update([])
            self.assertEqual(len(held), 1)
            self.assertEqual(held[0].track_id, first[0].track_id)
            self.assertTrue(tracker.held[0])
        self.assertEqual(tracker.update([]), [])
        brief = UnitTracker(max_hold_frames=1)
        brief.update([unit])
        self.assertEqual(len(brief.update([])), 1)
        self.assertEqual(brief.update([]), [])

    def test_a_flipped_prefix_keeps_the_track_side(self):
        tracker = UnitTracker()
        first = tracker.update([UnitState("giant", "unit", "enemy", 16.0, 20.0, hp_ratio=0.9)])
        flipped = tracker.update([UnitState("giant", "unit", "ally", 16.2, 19.7, hp_ratio=0.9)])
        self.assertEqual(flipped[0].track_id, first[0].track_id)
        self.assertEqual(flipped[0].side, "enemy")

    def test_a_new_track_takes_the_resolved_side(self):
        tracker = UnitTracker()

        def above_river(unit):
            return "enemy" if unit.y >= 18.0 else "ally"

        spawned = tracker.update(
            [UnitState("giant", "unit", "ally", 16.0, 22.0, hp_ratio=0.9)],
            side_of_new=above_river,
        )
        self.assertEqual(spawned[0].side, "enemy")

    def test_low_hp_and_off_board_are_not_held(self):
        dying = UnitTracker()
        dying.update([UnitState("knight", "unit", "enemy", 4.0, 10.0, hp_ratio=0.25)])
        self.assertEqual(dying.update([]), [])
        wounded = UnitTracker(max_hold_frames=1)
        wounded.update([UnitState("knight", "unit", "enemy", 4.0, 10.0, hp_ratio=0.26)])
        self.assertEqual(len(wounded.update([])), 1)
        self.assertEqual(wounded.update([]), [])
        missing_hp = UnitTracker(max_hold_frames=1)
        missing_hp.update([UnitState("knight", "unit", "enemy", 4.0, 10.0, hp_ratio=None)])
        self.assertEqual(len(missing_hp.update([])), 1)
        self.assertEqual(missing_hp.update([]), [])
        outside = UnitTracker()
        outside.update([UnitState("knight", "unit", "enemy", 4.0, 40.0, hp_ratio=0.9)])
        self.assertEqual(outside.update([]), [])

    def test_iou_matches_when_the_center_jumped(self):
        tracker = UnitTracker(match_radius=0.05, iou_min=0.2)
        start = UnitState("musketeer", "unit", "ally", 4.0, 10.0, hp_ratio=0.7)
        first = tracker.update([start], boxes=[(3.5, 9.5, 4.5, 10.5)])
        jumped = UnitState("musketeer", "unit", "ally", 8.0, 14.0, hp_ratio=0.7)
        followed = tracker.update([jumped], boxes=[(3.6, 9.6, 4.6, 10.6)])
        self.assertEqual(followed[0].track_id, first[0].track_id)
        self.assertFalse(tracker.held[0])

    def test_update_stays_under_a_third_of_a_millisecond(self):
        units = [
            UnitState(f"card{index % 6}", "unit", "enemy" if index % 2 else "ally", float(index % 18), float(index % 32), hp_ratio=0.5)
            for index in range(24)
        ]
        tracker = UnitTracker()
        tracker.update(units)
        started = time.perf_counter()
        loops = 200
        for _ in range(loops):
            tracker.update(units)
        elapsed_ms = (time.perf_counter() - started) * 1000.0 / loops
        self.assertLess(elapsed_ms, 0.3, f"UnitTracker {elapsed_ms:.3f} ms")


class BoundaryTests(unittest.TestCase):
    def test_live_package_does_not_import_training_or_native_modules(self):
        pattern = re.compile(r"(?m)^(?:from|import)\s+([A-Za-z0-9_\.]+)")
        banned_roots = {"training", "external", "native_runner"}
        offenders = []
        for path in (ROOT / "src" / "cr_agent").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for match in pattern.finditer(text):
                if match.group(1).split(".")[0] in banned_roots:
                    offenders.append(f"{path.name}:{match.group(1)}")
            if "native_runner" in text:
                offenders.append(f"{path.name}:native_runner")
        self.assertEqual(offenders, [])


class _SamplingNet(_FakeNet):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def act(self, batch, state, validate=False):
        self.calls.append("act")
        return super().act(batch, state, validate=validate)

    def sample_for_ppo_rollout(self, batch, state, validate=False):
        self.calls.append("sample")
        output = super().act(batch, state, validate=validate)
        output.actions.target_cell = output.actions.target_cell.clone()
        output.actions.target_cell[0, 0] = 10
        return output


class DeterministicInferenceTests(unittest.TestCase):
    def test_temperature_zero_is_deterministic_and_records_decision(self):
        net = _SamplingNet()
        bundle = {"raw_card_ids": tuple(range(30)), "name_to_vocab": {"knight": 4}}
        policy = FirstLightPolicy(net, bundle, temperature=0.0)
        seen = []
        for index in range(100):
            action = policy.choose(_state(hand=_hand("knight", 3, True), elapsed_s=10.0 + index * 0.25))
            seen.append((action.kind, action.card_slot, action.target_x, action.target_y))
        self.assertEqual(net.calls, ["act"] * 100)
        self.assertEqual(len(set(seen)), 1)
        self.assertEqual(seen[0][0], "play")
        self.assertEqual(policy.last_decision["card"], "knight")
        self.assertEqual(policy.last_decision["slot"], 0)
        self.assertGreater(policy.last_decision["legal_tiles"], 0)
        self.assertAlmostEqual(float(policy.last_decision["prob"]), 0.9, places=4)
        hot_net = _SamplingNet()
        hot = FirstLightPolicy(hot_net, bundle, temperature=0.5)
        sampled = hot.choose(_state(hand=_hand("knight", 3, True), elapsed_s=10.0))
        self.assertEqual(hot_net.calls, ["sample"])
        self.assertNotEqual((sampled.target_x, sampled.target_y), (seen[0][2], seen[0][3]))

    def test_clock_skips_encode_and_leaving_battle_resets_towers(self):
        policy = FirstLightPolicy(
            _FakeNet(),
            {"raw_card_ids": tuple(range(30)), "name_to_vocab": {"knight": 4}},
            temperature=0.0,
        )
        policy.choose(_state(hand=_hand("knight", 3, True), elapsed_s=10.0))
        encoded = []
        original = policy.adapter.encode

        def wrapped(state):
            encoded.append(state.elapsed_s)
            return original(state)

        policy.adapter.encode = wrapped
        hidden = policy._recurrent.hidden
        mid = policy.choose(_state(hand=_hand("knight", 3, True), elapsed_s=10.02))
        self.assertEqual(mid.reason, "policy_clock")
        self.assertEqual(encoded, [])
        self.assertEqual(policy.policy_steps, 1)
        self.assertIs(policy._recurrent.hidden, hidden)
        policy.adapter._tower_hurt.add("enemy_left")
        policy.adapter._tower_down.add("enemy_right")
        left = policy.choose(_state(screen="non_battle", elapsed_s=10.03))
        self.assertEqual(left.kind, "wait")
        self.assertEqual(policy.adapter._tower_hurt, set())
        self.assertEqual(policy.adapter._tower_down, set())
        self.assertEqual(encoded, [])

    def test_temperature_flag_and_play_diag_line(self):
        module = _load_script("run_live.py")
        args = module.build_parser().parse_args(["--window-title", "MuMu"])
        self.assertEqual(args.temperature, 0.0)
        self.assertIsNone(module.format_play_diag(wait_action(), {"prob": 0.2}, "sendinput"))
        line = module.format_play_diag(
            play_action(2, 3.0, 14.0, reason="firstlight"),
            {"card": "knight", "prob": 0.42, "legal_tiles": 231},
            "adb_motionevent",
        )
        self.assertEqual(
            line,
            "card=knight slot=2 -> (3.0, 14.0) prob=0.42 legal=231 driver=adb_motionevent",
        )

    def test_overlay_dir_also_writes_an_undecorated_raw_frame(self):
        import cv2
        import numpy as np

        module = _load_script("run_live.py")
        raw = np.zeros((32, 48, 3), dtype=np.uint8)
        raw[:, :] = (220, 30, 40)
        canvas = np.zeros_like(raw)
        canvas[:, :] = (0, 220, 30)
        cv2.putText(canvas, "debug", (2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / "overlay"
            overlay_path, raw_path = module.save_overlay_and_raw(overlay, "f000001.jpg", canvas, raw)
            self.assertTrue(overlay_path.is_file())
            self.assertEqual(raw_path, Path(tmp) / "raw" / "f000001.jpg")
            self.assertTrue(raw_path.is_file())
            stored_raw = cv2.imread(str(raw_path))
            stored_overlay = cv2.imread(str(overlay_path))
            self.assertIsNotNone(stored_raw)
            self.assertGreater(int(np.abs(stored_raw.astype(int) - stored_overlay.astype(int)).sum()), 1000)
            self.assertLess(int(np.abs(stored_raw[:, :, 2].astype(int) - 220).mean()), 25)
            self.assertGreater(int(stored_raw[:, :, 2].mean()), int(stored_raw[:, :, 1].mean()))
        self.assertTrue(module.should_save_raw(1.0, 0.0))
        self.assertFalse(module.should_save_raw(1.4, 1.0))
        self.assertTrue(module.should_save_raw(1.5, 1.0))


class TouchBackendTests(unittest.TestCase):
    def test_adb_motionevent_holds_then_falls_back_to_swipe(self):
        from cr_agent.exec.humanizer import Gesture, TouchSample
        from cr_agent.exec.input_driver import (
            ADB_RELEASE_HOLD_S,
            ADB_SWIPE_MS,
            DRAG_PRESS_HOLD_S,
            DRAG_RELEASE_HOLD_S,
            MUMU12_ADB,
            MaatouchDriver,
            SendInputDriver,
            adb_motionevent_script,
        )

        script = adb_motionevent_script(100, 200, 140, 80)
        self.assertEqual(
            script,
            "input motionevent DOWN 100 200; sleep 0.04; "
            "input motionevent MOVE 110 170; input motionevent MOVE 120 140; "
            "input motionevent MOVE 130 110; input motionevent MOVE 140 80; "
            "sleep 0.06; input motionevent UP 140 80",
        )
        self.assertEqual(DRAG_PRESS_HOLD_S, 0.04)
        self.assertEqual(ADB_RELEASE_HOLD_S, 0.06)
        self.assertEqual(ADB_SWIPE_MS, 360)
        gesture = Gesture(
            "drag",
            0,
            0.0,
            (
                TouchSample(0.0, 100, 200, True),
                TouchSample(0.12, 140, 80, False),
            ),
        )
        success_calls = []

        def success(args):
            success_calls.append(list(args))
            if "ls" in args:
                return 1, "No such file"
            return 0, ""

        driver = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(round(x)), int(round(y))),
            adb_serial=MUMU12_ADB,
            adb_executable="adb",
            runner=success,
        )
        driver._sleep = lambda _delay: None
        driver.send(gesture, pace=False)
        self.assertEqual(driver.backend_name(), "adb_motionevent")
        self.assertIn(["adb", "-s", MUMU12_ADB, "shell", script], success_calls)
        self.assertFalse(any("swipe" in item for item in success_calls))

        failure_calls = []

        def failure(args):
            failure_calls.append(list(args))
            if "ls" in args:
                return 1, "No such file"
            if args and isinstance(args[-1], str) and "motionevent" in args[-1]:
                return 1, "unknown command"
            return 0, ""

        fallback = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(round(x)), int(round(y))),
            adb_serial=MUMU12_ADB,
            adb_executable="adb",
            runner=failure,
        )
        fallback._sleep = lambda _delay: None
        fallback.send(gesture, pace=False)
        fallback.send(gesture, pace=False)
        swipe = ["adb", "-s", MUMU12_ADB, "shell", "input", "swipe", "100", "200", "140", "80", "360"]
        self.assertEqual(failure_calls.count(swipe), 2)
        self.assertEqual(
            sum(1 for item in failure_calls if item and isinstance(item[-1], str) and "motionevent" in item[-1]),
            1,
        )
        self.assertFalse(fallback._motionevent_supported)
        self.assertEqual(fallback.backend_name(), "adb_swipe")

        sleeps = []
        sock_events = []

        class _Sock:
            def sendall(self, data):
                sock_events.append(data)

            def recv(self, _size):
                return b""

            def settimeout(self, _timeout):
                return None

            def close(self):
                return None

        def maatouch_runner(args):
            if "ls" in args:
                return 0, "/data/local/tmp/maatouch\n"
            return 0, ""

        touch = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(x), int(y)),
            adb_serial=MUMU12_ADB,
            adb_executable="adb",
            runner=maatouch_runner,
            opener=lambda _address, _timeout: _Sock(),
            spawn=lambda _args: None,
        )
        touch._sleep = lambda delay: sleeps.append(delay)
        touch.send(
            Gesture(
                "drag",
                0,
                0.0,
                (
                    TouchSample(0.0, 10, 20, True),
                    TouchSample(0.0, 15, 25, True),
                    TouchSample(0.0, 15, 25, False),
                ),
            ),
            pace=False,
        )
        self.assertEqual(touch.backend_name(), "maatouch")
        self.assertEqual(sleeps, [DRAG_PRESS_HOLD_S, DRAG_RELEASE_HOLD_S])
        self.assertIn(b"m 0 15 25 50\nc\n", sock_events)
        self.assertEqual(sock_events[-1], b"u 0\nc\n")

        pointer = SendInputDriver("MuMu", (0, 40, 720, 1320))
        log = []
        pointer._focus = lambda: None
        pointer._to_screen = lambda x, y: (x, y)
        pointer._move = lambda x, y: log.append(("move", x, y))
        pointer._button = lambda pressed: log.append("down" if pressed else "up")
        pointer._sleep = lambda delay: log.append(("sleep", delay))
        pointer.send(
            Gesture(
                "drag",
                0,
                0.0,
                (
                    TouchSample(0.0, 10, 20, True),
                    TouchSample(0.0, 30, 40, True),
                    TouchSample(0.0, 30, 40, False),
                ),
            ),
            pace=False,
        )
        self.assertEqual(
            log,
            [
                ("move", 10, 20),
                "down",
                ("sleep", DRAG_PRESS_HOLD_S),
                ("move", 30, 40),
                ("move", 30, 40),
                ("sleep", DRAG_RELEASE_HOLD_S),
                "up",
            ],
        )
        self.assertEqual(pointer.backend_name(), "sendinput")

    def test_adb_play_drag_ignores_the_windows_toolbar_offset(self):
        from cr_agent.exec.humanizer import Gesture, Humanizer, TouchSample
        from cr_agent.exec.input_driver import MUMU12_ADB, MaatouchDriver
        from cr_agent.state.tables import load_arena

        arena = load_arena(str(ROOT / "configs" / "arena_calibration.yaml"))
        self.assertEqual(arena.viewport_crop[1], 40.0)
        self.assertEqual(arena.screen_to_device(222, 1131), (222, 1131))
        human = Humanizer(drag_probability=0.0, clock=lambda: 0.0)
        gesture = human.plan(play_action(0, 4.0, 8.0, drag=True), (100, 200), (140, 1131), 5.0, (None,) * 4, now_s=0.0)
        self.assertEqual(gesture.mode, "drag")
        calls = []

        def runner(args):
            calls.append(list(args))
            if "ls" in args:
                return 1, "No such file"
            return 0, ""

        driver = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(round(x)), int(round(y))),
            adb_serial=MUMU12_ADB,
            adb_executable="adb",
            runner=runner,
        )
        driver._sleep = lambda _delay: None
        driver.send(
            Gesture(
                "tap_tap",
                0,
                0.0,
                (
                    TouchSample(0.0, 100, 200, True),
                    TouchSample(0.04, 100, 200, False),
                    TouchSample(0.08, 140, 1131, True),
                    TouchSample(0.16, 140, 1131, False),
                ),
            ),
            pace=False,
        )
        script = next(item[-1] for item in calls if isinstance(item[-1], str) and "motionevent" in item[-1])
        self.assertIn("input motionevent DOWN 100 200", script)
        self.assertIn("sleep 0.06", script)
        self.assertTrue(script.endswith("input motionevent UP 140 1131"))
        self.assertNotIn("240", script)
        self.assertNotIn("1171", script)
        self.assertFalse(any(isinstance(item[-1], str) and item[-1] == "tap" for item in calls))
        self.assertEqual(driver.backend_name(), "adb_motionevent")


if __name__ == "__main__":
    unittest.main()
