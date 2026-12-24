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
from cr_agent.perception.detector import MockDetector
from cr_agent.perception.hud_reader import ELIXIR_BAR_ROI, ELIXIR_ICON_ROI, PANEL_EDGE_ROI
from cr_agent.policy.base import WaitPolicy
from cr_agent.policy.bc_policy import BCPolicy, build_net, collate_features, featurize
from cr_agent.policy.reward import RewardWeights, counter_clears, damage_spell_whiff, own_leaked_elixir, step_reward
from cr_agent.policy.rl_update import discounted_returns, policy_gradient_step
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, TowerState, UnitState, play_action, wait_action


def _load_script(filename: str, module_name: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _hand():
    slots = [CardSlot(i, None, 0, False) for i in range(4)]
    slots[0] = CardSlot(0, "hog_rider", 4, True)
    return tuple(slots)


def _state(elapsed=0.0, elixir=5.0, towers=None, units=(), phase=1, screen="battle"):
    return GameState(
        elapsed_s=elapsed,
        phase=phase,
        own_elixir=elixir,
        hand=_hand(),
        opponent_elixir=ElixirInterval(3, 7, 0, 0),
        opponent_cycle=empty_cycle(),
        units=tuple(units),
        towers={} if towers is None else towers,
        screen=screen,
    )


def _towers(**ratios):
    return {key: TowerState(hp_ratio=value) for key, value in ratios.items()}


def _battle_image():
    import numpy as np

    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[ELIXIR_ICON_ROI[1] : ELIXIR_ICON_ROI[3], ELIXIR_ICON_ROI[0] : ELIXIR_ICON_ROI[2]] = (230, 40, 180)
    left, top, right, bottom = PANEL_EDGE_ROI
    image[top:bottom, left:right] = (20, 90, 180)
    left, top, right, bottom = ELIXIR_BAR_ROI
    split = left + (right - left) // 3
    image[top:bottom, left:split] = (230, 40, 180)
    image[top:bottom, split:right] = (30, 80, 220)
    return image


class TowerRewardTests(unittest.TestCase):
    def test_enemy_princess_damage_is_one_point_per_percent(self):
        previous = _state(towers=_towers(enemy_left=1.0, ally_left=1.0), elapsed=1)
        current = _state(towers=_towers(enemy_left=0.9, ally_left=1.0), elapsed=2)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.tower, 10.0)
        self.assertAlmostEqual(reward.destroy, 0.0)
        self.assertAlmostEqual(reward.terminal, 0.0)
        self.assertAlmostEqual(reward.total, 10.0)

    def test_ally_princess_damage_is_negative(self):
        previous = _state(towers=_towers(ally_left=1.0), elapsed=1)
        current = _state(towers=_towers(ally_left=0.9), elapsed=2)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.tower, -10.0)
        self.assertAlmostEqual(reward.total, -10.0)

    def test_destroying_a_princess_adds_a_bonus(self):
        previous = _state(towers=_towers(enemy_right=0.2), elapsed=1)
        current = _state(towers=_towers(enemy_right=0.0), elapsed=2)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.tower, 20.0)
        self.assertAlmostEqual(reward.destroy, 8.0)
        self.assertAlmostEqual(reward.terminal, 0.0)
        self.assertAlmostEqual(reward.total, 28.0)

    def test_enemy_king_collapse_pays_the_win(self):
        previous = _state(towers=_towers(enemy_king=1.0), elapsed=1)
        current = _state(towers=_towers(enemy_king=0.0), elapsed=2)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.tower, 150.0)
        self.assertAlmostEqual(reward.destroy, 15.0)
        self.assertAlmostEqual(reward.terminal, 20.0)
        self.assertAlmostEqual(reward.total, 185.0)

    def test_ally_king_collapse_is_a_loss(self):
        previous = _state(towers=_towers(ally_king=1.0), elapsed=1)
        current = _state(towers=_towers(ally_king=0.0), elapsed=2)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.tower, -150.0)
        self.assertAlmostEqual(reward.destroy, -15.0)
        self.assertAlmostEqual(reward.terminal, -20.0)
        self.assertAlmostEqual(reward.total, -185.0)

    def test_missing_tower_reading_is_not_treated_as_destroyed(self):
        previous = _state(towers=_towers(enemy_left=0.4), elapsed=1)
        current = _state(towers={}, elapsed=2)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.total, 0.0)

    def test_king_damage_uses_the_higher_scale(self):
        weights = RewardWeights(king_scale=2.0)
        previous = _state(towers=_towers(enemy_king=0.5), elapsed=1)
        current = _state(towers=_towers(enemy_king=0.4), elapsed=2)
        reward = step_reward(previous, current, weights=weights)
        self.assertAlmostEqual(reward.tower, 20.0)
        self.assertAlmostEqual(reward.destroy, 0.0)


class LeakAndCounterTests(unittest.TestCase):
    def test_full_elixir_over_one_cycle_is_one_leaked_elixir(self):
        previous = _state(elapsed=0.0, elixir=10.0, phase=1)
        current = _state(elapsed=2.8, elixir=10.0, phase=1)
        self.assertAlmostEqual(own_leaked_elixir(previous, current), 1.0)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.leaked_elixir, 1.0)
        self.assertAlmostEqual(reward.leak, -0.5)
        self.assertAlmostEqual(reward.total, -0.5)

    def test_double_elixir_leaks_twice_as_fast(self):
        previous = _state(elapsed=130.0, elixir=10.0, phase=2)
        current = _state(elapsed=132.8, elixir=10.0, phase=2)
        self.assertAlmostEqual(own_leaked_elixir(previous, current), 2.0)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.leak, -1.0)

    def test_spending_elixir_is_not_a_leak(self):
        previous = _state(elapsed=0.0, elixir=5.0)
        current = _state(elapsed=2.8, elixir=6.0)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.leaked_elixir, 0.0)
        self.assertAlmostEqual(reward.leak, 0.0)

    def test_explicit_leak_replaces_the_timer(self):
        previous = _state(elapsed=0.0, elixir=10.0)
        current = _state(elapsed=2.8, elixir=10.0)
        held = step_reward(previous, current, leaked_elixir=0.0)
        forced = step_reward(previous, current, leaked_elixir=4.0)
        self.assertAlmostEqual(held.leak, 0.0)
        self.assertAlmostEqual(forced.leaked_elixir, 4.0)
        self.assertAlmostEqual(forced.leak, -2.0)

    def test_clearing_our_half_and_pushing_is_a_counter(self):
        enemy = UnitState("hog_rider", "unit", "enemy", 4.0, 8.0, 0.8)
        before_ally = UnitState("musketeer", "unit", "ally", 8.0, 6.0, 0.9)
        after_ally = UnitState("musketeer", "unit", "ally", 8.0, 10.0, 0.7)
        previous = _state(units=(enemy, before_ally), elapsed=1)
        current = _state(units=(after_ally,), elapsed=2)
        self.assertAlmostEqual(counter_clears(previous, current), 1.0)
        reward = step_reward(previous, current)
        self.assertAlmostEqual(reward.counter, 2.0)

    def test_defense_without_a_living_push_is_not_a_counter(self):
        enemy = UnitState("hog_rider", "unit", "enemy", 4.0, 8.0, 0.8)
        ally = UnitState("musketeer", "unit", "ally", 8.0, 6.0, 0.9)
        stayed = _state(units=(ally,), elapsed=2)
        dead = _state(units=(UnitState("musketeer", "unit", "ally", 8.0, 12.0, 0.0),), elapsed=2)
        previous = _state(units=(enemy, ally), elapsed=1)
        self.assertAlmostEqual(counter_clears(previous, stayed), 0.0)
        self.assertAlmostEqual(counter_clears(previous, dead), 0.0)
        self.assertAlmostEqual(step_reward(previous, dead).counter, 0.0)


def _spell_state(name, ready, elapsed, elixir=6.0, units=(), towers=None):
    slots = [CardSlot(index, None, 0, False) for index in range(4)]
    slots[0] = CardSlot(0, name, 4, ready)
    return GameState(
        elapsed_s=elapsed,
        phase=1,
        own_elixir=elixir,
        hand=tuple(slots),
        opponent_elixir=ElixirInterval(3, 7, 0, 0),
        opponent_cycle=empty_cycle(),
        units=tuple(units),
        towers={} if towers is None else towers,
        screen="battle",
    )


class SpellWhiffTests(unittest.TestCase):
    def test_damage_spell_on_empty_ground_is_penalized_after_two_seconds(self):
        cast = _spell_state("fireball", True, 1.0)
        later = _spell_state("fireball", False, 3.0, elixir=6.4)
        penalty = damage_spell_whiff(cast, play_action(0, 9.0, 16.0), [later])
        self.assertAlmostEqual(penalty, -0.35)
        for name in ("arrows", "the_log", "zap", "poison", "rocket", "lightning"):
            opened = _spell_state(name, True, 1.0)
            self.assertAlmostEqual(damage_spell_whiff(opened, play_action(0, 9.0, 16.0), [later]), -0.35)

    def test_enemy_unit_damage_or_death_inside_the_radius_cancels_the_whiff(self):
        living = UnitState("knight", "unit", "enemy", 9.0, 16.0, 0.9)
        hurt = UnitState("knight", "unit", "enemy", 9.2, 16.1, 0.4)
        cast = _spell_state("arrows", True, 2.0, units=(living,))
        later = _spell_state("arrows", False, 4.0, units=(hurt,))
        self.assertEqual(damage_spell_whiff(cast, play_action(0, 9.0, 16.0), [later]), 0.0)
        gone = _spell_state("zap", False, 4.0, units=())
        self.assertEqual(damage_spell_whiff(cast, play_action(0, 9.0, 16.0), [gone]), 0.0)

    def test_damage_outside_the_radius_is_still_a_whiff(self):
        far = UnitState("knight", "unit", "enemy", 1.0, 2.0, 0.9)
        hurt = UnitState("knight", "unit", "enemy", 1.2, 2.2, 0.2)
        cast = _spell_state("rocket", True, 1.0, units=(far,), towers=_towers(enemy_left=1.0))
        later = _spell_state("rocket", False, 3.2, units=(hurt,), towers=_towers(enemy_left=0.4))
        self.assertAlmostEqual(damage_spell_whiff(cast, play_action(0, 9.0, 16.0), [later]), -0.35)

    def test_enemy_tower_inside_the_radius_counts_as_a_hit(self):
        cast = _spell_state("fireball", True, 5.0, towers=_towers(enemy_left=1.0, ally_left=1.0))
        later = _spell_state("fireball", False, 7.0, towers=_towers(enemy_left=0.8, ally_left=1.0))
        self.assertEqual(damage_spell_whiff(cast, play_action(0, 3.5, 25.5), [later]), 0.0)

    def test_troops_and_an_open_window_are_not_penalized(self):
        cast = _spell_state("hog_rider", True, 1.0)
        later = _spell_state("hog_rider", False, 4.0)
        self.assertEqual(damage_spell_whiff(cast, play_action(0, 4.0, 12.0), [later]), 0.0)
        early = _spell_state("poison", False, 2.0)
        self.assertEqual(damage_spell_whiff(_spell_state("poison", True, 1.0), play_action(0, 9.0, 16.0), [early]), 0.0)

    def test_trace_and_step_reward_keep_tower_leak_and_add_the_whiff(self):
        cast = _spell_state("fireball", True, 1.0, elixir=10.0)
        later = _spell_state("fireball", False, 3.0, elixir=10.0)
        plain = step_reward(cast, later)
        combined = step_reward(cast, later, spell_penalty=damage_spell_whiff(cast, play_action(0, 9.0, 16.0), [later]))
        self.assertAlmostEqual(combined.spell, -0.35)
        self.assertAlmostEqual(combined.leak, plain.leak)
        self.assertLess(plain.leak, 0.0)
        self.assertAlmostEqual(combined.tower, plain.tower)
        self.assertAlmostEqual(combined.total, plain.total - 0.35)
        module = _load_script("auto_rl_train.py", "auto_rl_spell_trace")
        trace = module.BattleTrace({"fireball": 1})
        trace.push(cast, play_action(0, 9.0, 16.0))
        trace.push(later, wait_action())
        self.assertAlmostEqual(trace.steps[0]["reward"], step_reward(cast, later).total - 0.35)


class ReturnTests(unittest.TestCase):
    def test_done_stops_the_next_episode_but_keeps_the_terminal_step(self):
        returns = discounted_returns([1.0, 5.0, 3.0], [False, True, True], 0.5)
        self.assertAlmostEqual(returns[2], 3.0)
        self.assertAlmostEqual(returns[1], 5.0)
        self.assertAlmostEqual(returns[0], 3.5)


class PolicyGradientTests(unittest.TestCase):
    def _policy(self):
        import torch

        torch.manual_seed(0)
        index = {"hog_rider": 1}
        policy = BCPolicy(build_net(1), index)
        policy.to("cpu")
        policy.net.eval()
        return policy

    def _pair(self, policy):
        features = featurize(_state(elapsed=4.0, elixir=6.0), policy.card_index)
        return [
            {"features": features, "label": {"slot": 0, "x": 4.0, "y": 12.0}, "reward": 5.0, "done": True},
            {"features": features, "label": {"slot": 4, "x": 0.0, "y": 0.0}, "reward": -5.0, "done": True},
        ], features

    def _play_probability(self, policy, features) -> float:
        import torch

        policy.net.eval()
        batch = collate_features([features])
        with torch.no_grad():
            logits, _slot, _xy = policy.net(batch)
            return float(torch.softmax(logits[0], dim=0)[1])

    def test_one_step_reinforces_the_rewarded_action_and_stays_finite(self):
        import torch

        policy = self._policy()
        transitions, features = self._pair(policy)
        before = {key: value.detach().clone() for key, value in policy.net.state_dict().items()}
        play_before = self._play_probability(policy, features)
        result = policy_gradient_step(
            policy,
            transitions,
            lr=0.2,
            std=1.0,
            awbc_coef=1.0,
            grad_clip=5.0,
            device="cpu",
        )
        self.assertTrue(math.isfinite(result["loss"]))
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["device"], "cpu")
        changed = any(not torch.equal(before[key], policy.net.state_dict()[key]) for key in before)
        self.assertTrue(changed)
        self.assertGreater(self._play_probability(policy, features), play_before)

    def test_session_updates_weights_and_writes_episode_checkpoints(self):
        module = _load_script("auto_rl_train.py", "auto_rl_train_under_test")
        policy = self._policy()
        transitions, _features = self._pair(policy)
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "bc_policy.pt"
            session = module.UpdateSession(
                policy,
                weights,
                update_every=1,
                checkpoint_every=2,
                device="cpu",
                lr=0.05,
            )
            first = session.add_match([transitions])
            self.assertTrue(weights.is_file())
            self.assertIn("saved", first)
            self.assertTrue(math.isfinite(first["loss"]))
            second = session.add_match([transitions])
            checkpoint = Path(folder) / "checkpoints" / "bc_ep2.pt"
            self.assertEqual(second["checkpoint"], str(checkpoint))
            self.assertTrue(checkpoint.is_file())
            loaded = BCPolicy.load(str(weights), device="cpu")
            self.assertEqual(loaded.card_index, policy.card_index)
            self.assertEqual(session.episodes, 2)

    def test_trace_attaches_the_dense_reward_to_the_previous_action(self):
        module = _load_script("auto_rl_train.py", "auto_rl_trace_under_test")
        previous = _state(towers=_towers(enemy_left=1.0), elapsed=1.0)
        current = _state(towers=_towers(enemy_left=0.9), elapsed=2.0)
        trace = module.BattleTrace({"hog_rider": 1})
        trace.push(previous, wait_action())
        trace.push(current, wait_action())
        self.assertAlmostEqual(trace.steps[0]["reward"], step_reward(previous, current).total)
        finished = trace.finish()
        self.assertTrue(finished[-1]["done"])
        self.assertEqual(trace.steps, [])
        self.assertIsNone(trace._prev)


class CampAndFriendlyTests(unittest.TestCase):
    def test_training_camp_confirms_then_requeues_and_wakes_when_stuck(self):
        module = _load_script("auto_rl_train.py", "auto_rl_camp_under_test")
        flow = module.CampFlow(end_s=2.0, stuck_s=60.0)
        self.assertEqual(flow.update("non_battle", 0.0).name, "camp")
        self.assertIsNone(flow.update("battle", 1.0))
        self.assertIsNone(flow.update("non_battle", 1.4))
        self.assertIsNone(flow.update("non_battle", 3.3))
        action = flow.update("non_battle", 3.5)
        self.assertEqual(action.name, "ok")
        self.assertTrue(flow.consume_finished())
        self.assertEqual(flow.matches, 1)
        self.assertEqual(flow.update("non_battle", 3.6).name, "camp")

        stuck = module.CampFlow(end_s=2.0, stuck_s=60.0)
        self.assertEqual(stuck.update("non_battle", 0.0).name, "camp")
        self.assertEqual(stuck.update("non_battle", 60.0).name, "wake")
        self.assertEqual(stuck.update("non_battle", 60.1).name, "ok")
        self.assertEqual(stuck.update("non_battle", 60.2).name, "camp")

    def test_friendly_match_waits_for_both_sides_and_a_stuck_side_wakes(self):
        module = _load_script("auto_rl_train.py", "auto_rl_friendly_under_test")
        flow = module.FriendlyFlow(end_s=2.0, stuck_s=60.0)
        self.assertEqual(flow.update("battle", "battle", 5.0), None)
        self.assertIsNone(flow.update("non_battle", "battle", 6.0))
        self.assertFalse(flow.consume_finished())
        self.assertIsNone(flow.update("non_battle", "non_battle", 6.0))
        action = flow.update("non_battle", "non_battle", 8.0)
        self.assertEqual((action.side, action.name), ("host", "ok"))
        self.assertTrue(flow.consume_finished())
        self.assertEqual(flow.matches, 1)
        self.assertEqual(flow.update("non_battle", "non_battle", 8.1).name, "ok")
        invited = flow.update("non_battle", "non_battle", 8.2)
        self.assertEqual((invited.side, invited.name), ("host", "friendly"))

        stuck = module.FriendlyFlow(end_s=2.0, stuck_s=60.0)
        stuck._host_saw = True
        stuck._guest_saw = True
        stuck._end_sent = True
        stuck._host_non = 0.0
        stuck._guest_non = 0.0
        wake = stuck.update("non_battle", "non_battle", 60.0)
        self.assertEqual((wake.side, wake.name), ("host", "wake"))

    def test_device_name(self):
        module = _load_script("auto_rl_train.py", "auto_rl_device_under_test")
        self.assertEqual(module.torch_device("0"), "cuda:0")
        self.assertEqual(module.torch_device("cuda"), "cuda")


class HarvestTests(unittest.TestCase):
    def test_cruise_waits_three_seconds_then_opens_the_next_replay(self):
        module = _load_script("auto_harvest_tv.py", "auto_harvest_under_test")
        cruise = module.TvCruise(end_s=3.0, max_matches=2)
        self.assertEqual(cruise.update("non_battle", 0.0).name, "replay")
        self.assertEqual(cruise.update("battle", 1.0).name, "speed")
        self.assertIsNone(cruise.update("battle", 1.5))
        self.assertIsNone(cruise.update("non_battle", 2.0))
        self.assertIsNone(cruise.update("non_battle", 4.9))
        done = cruise.update("non_battle", 5.0)
        self.assertEqual(done.name, "ok")
        self.assertEqual(cruise.completed, 1)
        self.assertTrue(cruise.pending_flush)
        self.assertEqual(cruise.update("non_battle", 5.2).name, "replay")

        last = module.TvCruise(end_s=3.0, max_matches=1)
        last.update("battle", 0.0)
        last.update("non_battle", 1.0)
        self.assertIsNone(last.update("non_battle", 4.0))
        self.assertTrue(last.pending_flush)
        self.assertEqual(last.phase, "done")
        self.assertEqual(last.completed, 1)

    def test_list_scrolls_after_the_visible_rows(self):
        module = _load_script("auto_harvest_tv.py", "auto_harvest_scroll_under_test")
        cruise = module.TvCruise(end_s=3.0, max_matches=10, row_count=2)
        self.assertEqual(cruise.update("non_battle", 0.0).name, "replay")
        cruise.update("battle", 1.0)
        cruise.update("non_battle", 2.0)
        self.assertEqual(cruise.update("non_battle", 5.0).name, "ok")
        self.assertEqual(cruise.update("non_battle", 5.2).name, "replay")
        cruise.update("battle", 6.0)
        cruise.update("non_battle", 7.0)
        self.assertEqual(cruise.update("non_battle", 10.0).name, "ok")
        scroll = cruise.update("non_battle", 10.2)
        self.assertEqual(scroll.name, "scroll")
        self.assertEqual(cruise.update("non_battle", 10.4).name, "replay")

    def test_deck_filter_keeps_only_matches_with_the_core_card(self):
        module = _load_script("auto_harvest_tv.py", "auto_harvest_filter_under_test")
        hog = [{"names": [None, None, None, None], "allies": [], "enemies": [{"name": "Hog Rider"}]}]
        other = [{"names": ["musketeer"], "allies": [], "enemies": []}]
        self.assertTrue(module.accepts_deck(hog, ["hog_rider"]))
        self.assertFalse(module.accepts_deck(other, ["hog_rider"]))
        self.assertTrue(module.accepts_deck(other, []))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            state = _state()
            frames = [
                module.records.snapshot_from_state(state, 0.0),
                module.records.snapshot_from_state(state, 1.2),
            ]
            frames[0]["enemies"] = [{"name": "hog_rider"}]
            frames[1]["enemies"] = [{"name": "hog_rider"}]
            written = module.commit_match(frames, out, {"hog_rider": 1}, 3, ["hog_rider"])
            self.assertEqual(written.suffix, ".npz")
            self.assertTrue(written.is_file())
            self.assertEqual(list(out.glob("*.mp4")), [])
            skipped = module.commit_match(frames, out, {"hog_rider": 1}, 4, ["musketeer"])
            self.assertIsNone(skipped)
            self.assertFalse((out / "tv_0004.npz").exists())

    def test_stream_loop_writes_npz_without_a_video_file(self):
        module = _load_script("auto_harvest_tv.py", "auto_harvest_loop_under_test")
        battle = _battle_image()
        lobby = battle * 0
        shots = [battle, battle, lobby, lobby]

        class Source:
            def open(self):
                return None

            def grab(self):
                import numpy as np

                if not shots:
                    return None
                image = shots.pop(0)
                return type("Shot", (), {"image": image, "width": image.shape[1], "height": image.shape[0], "grab_s": 0.0})()

            def close(self):
                return None

        class Clicker:
            def __init__(self):
                self.sent = []

            def send(self, gesture, pace=False):
                del pace
                self.sent.append(gesture)

        times = iter([0.0, 0.5, 4.0, 7.0])
        engine = Engine(BeliefEngine({}), WaitPolicy(), detector=MockDetector(), execute=False, bc_weights=None)
        clicker = Clicker()
        with tempfile.TemporaryDirectory() as folder:
            code = module.run_harvest(
                capture=Source(),
                clicker=clicker,
                engine=engine,
                cruise=module.TvCruise(end_s=3.0, max_matches=1),
                output_dir=Path(folder),
                card_index={"hog_rider": 1},
                required=[],
                clock=lambda: next(times),
                sleep=lambda _seconds: None,
                sample_fps=8.0,
                stop=lambda: False,
            )
            written = list(Path(folder).glob("*.npz"))
            self.assertEqual(code, 0)
            self.assertEqual(len(written), 1)
            self.assertEqual(list(Path(folder).glob("*.mp4")), [])
            self.assertGreaterEqual(len(clicker.sent), 1)
            self.assertTrue(np_loaded(written[0]))


def np_loaded(path: Path) -> bool:
    import numpy as np

    payload = np.load(path, allow_pickle=True)
    return "samples" in payload.files


class DatasetNameTests(unittest.TestCase):
    def test_katacr_and_roboflow_names_normalize_to_the_card_table(self):
        module = _load_script("train_yolo.py", "train_yolo_names_under_test")
        cards = ROOT / "configs" / "cards.yaml"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            roboflow = root / "roboflow.yaml"
            roboflow.write_text(
                "train: train/images\nvalid: valid/images\nnames:\n"
                "  - Hog Rider\n  - The Log\n  - Mini P.E.K.K.A\n  - 敵方火槍兵\n  - 進化騎士\n",
                encoding="utf-8",
            )
            katacr = root / "katacr.yaml"
            katacr.write_text(
                "path: .\ntrain: images/train\nvalid: images/val\nnames:\n"
                "  0: hog-rider\n  1: ally-skeletons-evo\n  2: elixir-collector\n  3: log\n",
                encoding="utf-8",
            )
            self.assertEqual(module.validate_names(roboflow, cards), [])
            self.assertEqual(module.validate_names(katacr, cards), [])
            self.assertEqual(
                [module.canonical_class_name(name) for name in module.load_class_names(roboflow)],
                ["hog_rider", "the_log", "mini_pekka", "enemy_musketeer", "evo_knight"],
            )
            normalized = module.materialize_normalized_yaml(katacr, root / "katacr.canonical.yaml", cards)
            names = module.load_class_names(normalized)
            self.assertEqual(names, ["hog_rider", "ally_evo_skeletons", "elixir_collector", "the_log"])
            text = normalized.read_text(encoding="utf-8")
            self.assertIn("val:", text)
            self.assertNotIn("valid:", text)
            for name in names:
                self.assertEqual(module.canonical_class_name(name), name)
            unknown = root / "unknown.yaml"
            unknown.write_text("names:\n  0: not_a_real_card\n", encoding="utf-8")
            self.assertEqual(module.validate_names(unknown, cards), ["not_a_real_card"])
        self.assertEqual(module.validate_names(ROOT / "data" / "yolo_dataset" / "data.yaml", cards), [])


class KataCRBuildTests(unittest.TestCase):
    def test_ui_slices_drop_and_units_keep_side_and_evo(self):
        from cr_agent.state.tables import load_catalog

        module = _load_script("build_katacr_yolo.py", "build_katacr_yolo_under_test")
        catalog = load_catalog(str(ROOT / "configs" / "cards.yaml"))
        for name in ("bar", "text", "emote", "clock", "elixir", "king-tower-bar", "big-text", "evolution-symbol"):
            self.assertTrue(module.is_ui_class(name))
            self.assertIsNone(module.card_from_folder(name, catalog))
        self.assertFalse(module.is_ui_class("elixir-collector"))
        self.assertEqual(module.card_from_folder("hog-rider", catalog), ("hog_rider", False))
        self.assertEqual(module.card_from_folder("skeleton-evolution", catalog), ("skeletons", True))
        self.assertEqual(module.card_from_folder("queen-tower", catalog), ("tower_princess", False))
        self.assertEqual(module.card_from_folder("the-log", catalog), ("the_log", False))
        self.assertIsNone(module.card_from_folder("king-tower", catalog))
        self.assertEqual(module.class_name("ally", "skeletons", True), "ally_skeletons_evo")
        self.assertEqual(module.side_from_filename("hog-rider", "hog-rider_0_0000004.png"), "ally")
        self.assertEqual(module.side_from_filename("hog-rider", "hog-rider_1_0000493.png"), "enemy")

    def test_window_defaults_to_the_android_device_title(self):
        harvest = _load_script("auto_harvest_tv.py", "auto_harvest_window_under_test")
        train = _load_script("auto_rl_train.py", "auto_rl_window_under_test")
        self.assertEqual(harvest.build_parser().parse_args([]).window, "Android Device-1")
        self.assertEqual(harvest.build_parser().parse_args(["--window-title", "Phone"]).window, "Phone")
        args = train.build_parser().parse_args(["--mode", "training-camp"])
        self.assertEqual(args.window, "Android Device-1")
        self.assertEqual(train.chosen_window(args), "Android Device-1")
        named = train.build_parser().parse_args(["--mode", "training-camp", "--window-title", "Tablet"])
        self.assertEqual(train.chosen_window(named), "Tablet")


class FrozenEvalGateTests(unittest.TestCase):
    def test_king_collapse_is_a_win_and_the_first_eval_prints_the_rate(self):
        import io
        from contextlib import redirect_stdout

        module = _load_script("auto_rl_train.py", "auto_rl_eval_gate_under_test")
        won = _state(
            towers={
                "ally_king": TowerState(hp_ratio=0.8),
                "enemy_king": TowerState(hp=0.0, hp_ratio=0.0),
            }
        )
        self.assertEqual(module.crown_winner(won), 0)
        lost = _state(towers={"ally_king": TowerState(hp_ratio=0.0), "enemy_king": TowerState(hp_ratio=0.4)})
        self.assertEqual(module.crown_winner(lost), 1)
        self.assertIsNone(module.crown_winner(_state()))
        result = module.learner_result(won, 30)
        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.terminal_return, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                stored = module.publish_vision_eval(
                    [result],
                    played=4,
                    best=None,
                    best_path=root / "best_win_rate.json",
                    out=root / "everlight_vision_ft.pt",
                    anchor=ROOT / "models" / "firstlight" / "everlight.pt",
                    kl_coef=0.05,
                    learner=None,
                    league_dir=root / "league",
                    run_dir=root,
                )
            text = buffer.getvalue()
        self.assertIn("eval 勝率=1.000", text)
        self.assertIn("平均回報=1.000", text)
        self.assertIn("寫入=no", text)
        self.assertEqual(stored, 1.0)
        self.assertFalse((root / "everlight_vision_ft.pt").exists())


if __name__ == "__main__":
    unittest.main()
