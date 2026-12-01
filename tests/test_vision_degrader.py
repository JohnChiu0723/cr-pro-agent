"""殘缺視覺退化：未曝光手牌、聖水抖動、YOLO 雜訊，以及 V4 張量形狀。"""

from __future__ import annotations

import random
import sys
import unittest
from dataclasses import fields, is_dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_v4.config import ModelConfigV4, PENDING_TICKS_REMAINING_FEATURE_INDEX
from cr_agent.policy.firstlight_v4.tensors import CardSetV4
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, UnitState
from training.vision_ppo.check_sandbox_env import inspect_sandbox
from training.vision_ppo.train_vision_ppo import (
    BEGINNER_DECK,
    HOG_CYCLE_26,
    DeckSchedule,
    LeagueOpponent,
    LeaguePool,
    kl_coefficient,
    ppo_objective,
)
from training.vision_ppo.vision_degrader import ELIXIR_UPPER_INDEX, VisionObservationDegrader


def _state() -> GameState:
    hand = (
        CardSlot(0, "knight", 3, True),
        CardSlot(1, None, 0, False),
        CardSlot(2, None, 0, False),
        CardSlot(3, None, 0, False),
    )
    return GameState(
        elapsed_s=8.0,
        phase=1,
        own_elixir=6.0,
        hand=hand,
        opponent_elixir=ElixirInterval(2.0, 8.0),
        opponent_cycle=empty_cycle(),
        units=(UnitState("musketeer", "unit", "enemy", 8.0, 20.0, hp_ratio=0.6),),
        screen="battle",
    )


def _batch():
    names = {
        "knight": 4,
        "musketeer": 6,
        "hog_rider": 5,
        "fireball": 7,
        "cannon": 8,
        "bats": 9,
        "archers": 10,
        "zap": 11,
        "giant": 12,
    }
    adapter = FirstLightAdapter(ModelConfigV4(), names, tuple(range(40)))
    batch, _plan = adapter.encode(_state())
    width = int(batch.opponent_cards.runtime_features.shape[-1])
    import torch

    god_ids = [4, 5, 6, 7, 8, 9, 10, 11, 1]
    batch.opponent_cards = CardSetV4(
        card_vocab_id=torch.tensor([god_ids], dtype=torch.long),
        runtime_form=torch.zeros(1, 9, dtype=torch.long),
        role_bits=torch.zeros(1, 9, 2, dtype=torch.bool),
        runtime_features=torch.zeros(1, 9, width),
        mask=torch.ones(1, 9, dtype=torch.bool),
    )
    source = batch.groups.source_card_vocab_id.clone()
    owner = batch.groups.owner_type.clone()
    mask = batch.groups.mask.clone()
    source[0, 0] = 6
    owner[0, 0] = 1
    mask[0, 0] = True
    batch.groups.source_card_vocab_id = source
    batch.groups.owner_type = owner
    batch.groups.mask = mask
    runtime = batch.own_cards.runtime_features.clone()
    if int(runtime.shape[-1]) > PENDING_TICKS_REMAINING_FEATURE_INDEX:
        runtime[..., PENDING_TICKS_REMAINING_FEATURE_INDEX] = 0.8
    batch.own_cards.runtime_features = runtime
    return batch


def _shapes(value) -> list[tuple]:
    import torch

    if isinstance(value, torch.Tensor):
        return [tuple(value.shape)]
    if is_dataclass(value):
        found = []
        for item in fields(value):
            found.extend(_shapes(getattr(value, item.name)))
        return found
    return []


class DegraderTests(unittest.TestCase):
    def test_hides_unrevealed_cards_and_keeps_v4_shapes(self):
        import torch

        batch = _batch()
        before = _shapes(batch)
        degrader = VisionObservationDegrader(p_drop=0.0, coord_sigma=0.0, hp_sigma=0.0, seed=1)
        degrader.observe_opponent_play(4)
        degraded = degrader.degrade(batch, enemy_elixir=(2.0, 8.0))
        self.assertEqual(_shapes(degraded), before)
        self.assertEqual(int(batch.opponent_cards.card_vocab_id[0, 1]), 5)
        ids = degraded.opponent_cards.card_vocab_id[0].tolist()
        mask = degraded.opponent_cards.mask[0].tolist()
        visible = [token for token, kept in zip(ids, mask) if kept and token >= 2]
        self.assertEqual(sorted(visible), [4, 6])
        self.assertNotIn(5, visible)
        self.assertEqual(ids[-1], 1)
        self.assertTrue(mask[-1])
        point = float(degraded.match_scalars[0, ELIXIR_UPPER_INDEX]) * 10.0
        self.assertLessEqual(abs(point - 5.0), 0.35 + 1e-4)
        self.assertEqual(float(degraded.match_scalars[0, ELIXIR_UPPER_INDEX + 1]), 0.0)
        self.assertTrue(degrader.pending_countdown_cleared(degraded))
        column = degraded.own_cards.runtime_features[..., PENDING_TICKS_REMAINING_FEATURE_INDEX]
        self.assertTrue(torch.all(column == 0))

    def test_noise_moves_units_and_drop_clears_them(self):
        import torch

        clean = _batch()
        noisy = VisionObservationDegrader(p_drop=0.0, coord_sigma=0.35, hp_sigma=0.05, seed=2)
        moved = noisy.degrade(clean, enemy_elixir=(4.0, 4.0))
        self.assertFalse(torch.allclose(moved.groups.position, clean.groups.position))
        self.assertEqual(tuple(moved.groups.position.shape), tuple(clean.groups.position.shape))
        dropped = VisionObservationDegrader(p_drop=1.0, coord_sigma=0.0, hp_sigma=0.0, seed=3)
        hidden = dropped.degrade(_batch(), enemy_elixir=(4.0, 4.0))
        self.assertEqual(int(hidden.groups.mask.sum().item()), 0)
        self.assertEqual(int(hidden.groups.child_mask.sum().item()), 0)
        self.assertEqual(tuple(hidden.explicit_spatial_planes.shape), tuple(clean.explicit_spatial_planes.shape))

    def test_elixir_jitter_stays_inside_the_band(self):
        points = []
        for seed in range(24):
            degrader = VisionObservationDegrader(elixir_noise="uniform", elixir_jitter=0.35, seed=seed)
            point = degrader._elixir_noise()
            points.append(point)
            self.assertLessEqual(abs(point), 0.35 + 1e-6)
        self.assertGreater(len(set(round(item, 5) for item in points)), 1)

    def test_loaded_v4_accepts_the_degraded_batch(self):
        import torch

        weights = ROOT / "models" / "firstlight" / "everlight.pt"
        bundle = ROOT / "models" / "firstlight" / "catalog_bundle.pt"
        if not weights.is_file() or not bundle.is_file():
            self.skipTest("需要 everlight 權重")
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            if free < 3 * 1024**3:
                self.skipTest("顯存不夠再載一個 V4")
        from cr_agent.policy.firstlight_policy import FirstLightPolicy

        policy = FirstLightPolicy.load(str(weights))
        batch, _plan = policy.adapter.encode(_state())
        degrader = VisionObservationDegrader(p_drop=0.0, coord_sigma=0.0, hp_sigma=0.0, seed=4)
        degrader.observe_opponent_play(4)
        degraded = degrader.degrade(batch, enemy_elixir=(1.0, 3.0))
        self.assertEqual(_shapes(degraded), _shapes(batch))
        state = policy.net.initial_state(1, device=policy.device)
        with torch.inference_mode():
            output = policy.net.act(degraded.to(policy.device), state, validate=False)
        self.assertEqual(tuple(output.actions.gate.shape), (1,))


class TrainerMathTests(unittest.TestCase):
    def test_kl_anneals_to_zero_and_the_penalty_scales(self):
        import torch

        self.assertAlmostEqual(kl_coefficient(0, 0.2, 100), 0.2)
        self.assertAlmostEqual(kl_coefficient(50, 0.2, 100), 0.1)
        self.assertEqual(kl_coefficient(100, 0.2, 100), 0.0)
        new = torch.zeros(4)
        old = torch.zeros(4)
        advantage = torch.ones(4)
        value = torch.zeros(4)
        returns = torch.ones(4)
        kl = torch.full((4,), 0.5)
        high = ppo_objective(new, old, advantage, value, returns, kl, 1.0)
        low = ppo_objective(new, old, advantage, value, returns, kl, 0.0)
        self.assertGreater(float(high["loss"]), float(low["loss"]))
        self.assertAlmostEqual(float(high["loss"] - low["loss"]), 0.5)

    def test_league_mixes_frozen_baselines_with_history(self):
        fixed = [
            LeagueOpponent("everlight", Path("everlight.pt")),
            LeagueOpponent("hog26", Path("hog26.pt")),
            LeagueOpponent("general", Path("general.pt")),
        ]
        pool = LeaguePool(fixed)
        pool.remember(Path("snap.pt"), 3)
        rng = random.Random(0)
        names = {pool.sample(rng).name for _ in range(60)}
        self.assertIn("everlight", names)
        self.assertIn("snapshot-3", names)

    def test_training_decks_cover_competitive_and_beginner(self):
        from cr_agent.state.tables import load_catalog

        schedule = DeckSchedule()
        self.assertEqual(HOG_CYCLE_26.family, "competitive")
        self.assertIn("hog_rider", HOG_CYCLE_26.cards)
        self.assertEqual(
            set(BEGINNER_DECK.cards),
            {"giant", "musketeer", "knight", "mini_pekka", "archers", "skeletons", "fireball", "arrows"},
        )
        catalog = load_catalog(str(ROOT / "configs" / "cards.yaml"))
        families = set()
        for step in range(4):
            learner, opponent = schedule.match_decks(step)
            self.assertNotEqual(learner.family, opponent.family)
            families.add(learner.family)
            for name in learner.cards + opponent.cards:
                self.assertIsNotNone(catalog.get(name), name)
        self.assertEqual(families, {"competitive", "beginner"})

    def test_sandbox_report_lists_the_offline_tree(self):
        checks = inspect_sandbox(ROOT)
        keys = {item.key for item in checks}
        self.assertIn("yes_delay", keys)
        self.assertIn("everlight", keys)
        self.assertIn("cuda", keys)
        self.assertTrue(all(item.detail for item in checks))


if __name__ == "__main__":
    unittest.main()
