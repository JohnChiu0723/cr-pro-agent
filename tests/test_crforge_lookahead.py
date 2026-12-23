"""CPU contracts for real Ladder forks, branch memory, and lookahead shards."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
MODULE = "training.crforge_rl.lookahead"


@pytest.fixture
def local_engine():
    from training.crforge_rl.duel import engine_unavailable_reason

    reason = engine_unavailable_reason()
    if reason:
        pytest.skip(reason)


def test_ladder_fork_keeps_both_seats_and_pending_plays(local_engine):
    # Keep the JVM out of the pytest process (HotSpot handles Windows signals).
    run = subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])['_exercise_fork']()",
         str(Path(__file__).resolve())],
        cwd=ROOT, capture_output=True, text=True, timeout=20,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def _exercise_fork():
    from training.crforge_rl.lookahead import _fork
    from training.crforge_rl.duel import (
        DEFAULT_DECK, INSTALL, TABLES, _deck_rows, _engine_module,
    )

    engine = _engine_module()

    def ladder(count):
        return engine.VectorBattle(
            count, 1, install=INSTALL, tables=TABLES, fields=True,
            config=engine.LadderConfig(decision_ticks=5, level=11, tower_level=11),
        )

    buffers = ("observations", "masks", "fields")
    with ladder(1) as source, ladder(2) as forks:
        deck = _deck_rows(source, DEFAULT_DECK)
        source.reset([17], deck, deck)
        forks.reset([34, 51], deck, deck)
        source.set_autoreset(False)
        forks.set_autoreset(False)
        schema = source.schema

        def field(seat, name):
            return schema.field(source.observations[0, seat], name)

        def plays():
            actions = []
            for seat in (0, 1):
                legal = np.flatnonzero(source.masks[0, seat, 1:2305]) + 1
                costs = field(seat, "hand_cost")
                if legal.size:
                    slot_costs = costs[(legal - 1) // 576]
                    cheap = legal[slot_costs == slot_costs.min()]
                    actions.append(int(cheap[len(cheap) // 2]))
                else:
                    actions.append(0)
            return actions

        def both_play():
            for _ in range(160):
                actions = plays()
                if all(actions):
                    source.step([actions])
                    for seat in (0, 1):
                        assert field(seat, "last_refusal") == 0
                        assert field(seat, "pending_count") > 0
                    return
                source.step([[0, 0]])
            pytest.fail("both seats never opened an affordable play")

        both_play()
        for _ in range(5):
            source.step([[0, 0]])
        assert all(field(seat, "pending_count") == 0 for seat in (0, 1))
        assert all(field(seat, "enemy_play_count") > 0 for seat in (0, 1))
        # Let both sides bank enough to keep playing after the fork.
        for _ in range(80):
            source.step([[0, 0]])
        both_play()
        before = {name: getattr(source, name).copy() for name in buffers}
        _fork(forks, source, [0, 1], seeds=None)
        for name in buffers:
            assert getattr(source, name).tobytes() == before[name].tobytes(), name

        accepted = [0, 0]
        for decision in range(48):
            actions = plays()
            source.step([actions])
            forks.step([actions, actions])
            assert not source.dones[0]
            for seat, action in enumerate(actions):
                if action:
                    assert field(seat, "last_refusal") == 0
                    accepted[seat] += 1
            for name in (*buffers, "dones", "rewards"):
                original = getattr(source, name)[0].tobytes()
                for target in (0, 1):
                    assert getattr(forks, name)[target].tobytes() == original, (
                        decision, name, target,
                    )
        assert all(accepted), accepted


def test_clone_seat_copies_mutable_history_and_recurrent_state():
    import torch

    from cr_agent.policy.firstlight_v4.config import ModelConfigV4
    from cr_agent.policy.firstlight_v4.tensors import RecurrentPolicyStateV4
    from training.crforge_rl.lookahead import _clone_seat
    from training.crforge_rl.sim_policy import CachedFirstLightAdapter, _SeatMemory
    from training.crforge_rl.sim_state import SeatState

    adapter = CachedFirstLightAdapter(ModelConfigV4(), {"knight": 4}, (0, 1, 2, 3, 4))
    adapter.previous = {"gate": 1, "target_cell": 123}
    adapter.last_t = 1.25
    adapter._tower_hurt.add("ally_left")
    adapter._tower_down.add("enemy_right")
    adapter._tower_ratios["ally_left"] = 0.5
    memory = _SeatMemory(
        adapter, RecurrentPolicyStateV4(torch.ones(1, 1, 4), torch.full((1, 1, 4), 2.0)),
        last_tick=25, next_decision=30,
    )
    state = SeatState()
    state._plays[7] = "knight"
    state._last_play_count, state._last_tick = 8, 25

    clone, cloned_state = _clone_seat(memory, state)
    assert clone is not memory and clone.adapter is not adapter
    assert cloned_state is not state and cloned_state == state
    assert (clone.last_tick, clone.next_decision, clone.adapter.last_t) == (25, 30, 1.25)
    for field in ("previous", "_tower_hurt", "_tower_down", "_tower_ratios"):
        assert getattr(clone.adapter, field) == getattr(adapter, field)
    torch.testing.assert_close(clone.recurrent.hidden, memory.recurrent.hidden)
    torch.testing.assert_close(clone.recurrent.cell, memory.recurrent.cell)

    cloned_state._plays[7] = "archers"
    cloned_state._last_tick = 30
    clone.adapter.previous["target_cell"] = 321
    clone.adapter._tower_hurt.clear()
    clone.adapter._tower_down.clear()
    clone.adapter._tower_ratios["ally_left"] = 0.25
    clone.recurrent.hidden.zero_()
    clone.recurrent.cell.add_(3.0)
    assert state._plays == {7: "knight"} and state._last_tick == 25
    assert adapter.previous == {"gate": 1, "target_cell": 123}
    assert adapter._tower_hurt == {"ally_left"}
    assert adapter._tower_down == {"enemy_right"}
    assert adapter._tower_ratios == {"ally_left": 0.5}
    assert torch.all(memory.recurrent.hidden == 1.0)
    assert torch.all(memory.recurrent.cell == 2.0)


def test_lookahead_cli_shard_replays_first_step_on_cpu(local_engine, tmp_path):
    import torch

    weights = ROOT / "runs/crforge/base/everlight_sharp.pt"
    if not weights.is_file():
        weights = ROOT / "models/firstlight/everlight.pt"
    bundle = ROOT / "models/firstlight/catalog_bundle.pt"
    if not weights.is_file() or not bundle.is_file():
        pytest.skip("local Everlight model or catalog bundle is missing")

    out = tmp_path / "lookahead"
    run = subprocess.run(
        [sys.executable, "-m", MODULE, "--weights", str(weights), "--out", str(out),
         "--workers", "1", "--states", "2", "--device", "cpu", "--envs", "2",
         "--horizon", "6", "--marks", "2", "6", "--branch-prob", "1",
         "--deck-mix", "1", "0", "0", "--options", "4", "--repeats", "2",
         "--seed", "16", "--minutes", "2"],
        cwd=ROOT, capture_output=True, text=True, timeout=150,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert run.returncode == 0, run.stdout + run.stderr

    from cr_agent.policy.firstlight_v4.build import load_firstlight_model
    from cr_agent.policy.firstlight_v4.tensors import RecurrentPolicyStateV4, UniversalSemanticBatchV4
    from training.crforge_rl.lookahead import restore_obs
    from training.crforge_rl.ppo_core import first_step

    shards = sorted(out.rglob("*.pt"))
    assert shards, run.stdout + run.stderr
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        net = load_firstlight_model(weights, bundle_path=bundle, device="cpu")
        with torch.inference_mode():
            count = 0
            for path in shards:
                shard = torch.load(path, map_location="cpu", weights_only=True)
                assert {"states", "base_games", "marks", "version"} <= shard.keys()
                assert isinstance(shard["states"], list)
                assert isinstance(shard["base_games"], list) and shard["base_games"]
                assert shard["marks"] == [2, 6]
                for game in shard["base_games"]:
                    base_features = torch.as_tensor(game["features"])
                    assert base_features.ndim == 3
                    assert base_features.shape[0] == 2 and base_features.shape[2] == 24
                    assert base_features.shape[1] > 0
                for record in shard["states"]:
                    count += 1
                    assert isinstance(record["obs"], dict)
                    obs = restore_obs(record["obs"])
                    assert isinstance(obs, UniversalSemanticBatchV4)
                    assert set(record["initial"]) == {"hidden", "cell"}
                    initial = RecurrentPolicyStateV4(**record["initial"])
                    action = torch.as_tensor(record["action"], dtype=torch.long)
                    assert action.shape == (4, 3)
                    expected_shapes = {
                        "executed": (4,), "option_mask": (4,), "log_prob": (4,),
                        "strategy_action": (3,), "source_actions": (2,), "features": (24,),
                        "valid": (4, 2), "mark_features": (4, 2, 2, 24), "seeds": (2,),
                        "seat": (), "result": (4, 2), "end_step": (4, 2),
                    }
                    for name, shape in expected_shapes.items():
                        assert torch.as_tensor(record[name]).shape == shape, name
                    seat = int(record["seat"])
                    assert seat in (0, 1)
                    mask = torch.as_tensor(record["option_mask"])
                    assert mask.dtype == torch.bool and mask[0] and mask[1]
                    torch.testing.assert_close(
                        action[0], torch.as_tensor(record["strategy_action"], dtype=torch.long),
                    )
                    executed = torch.as_tensor(record["executed"])
                    assert executed[0] != 0 and executed[0] == record["source_actions"][seat]
                    assert executed[1] == 0  # Native WAIT.
                    assert executed[mask].unique().numel() == int(mask.sum())
                    assert torch.as_tensor(record["seeds"]).unique().numel() == 2
                    valid = torch.as_tensor(record["valid"])
                    assert valid.dtype == torch.bool and valid.any()
                    assert not valid[~mask].any()
                    assert torch.isfinite(torch.as_tensor(record["mark_features"])[valid]).all()
                    log_prob = torch.as_tensor(record["log_prob"])
                    assert torch.isfinite(log_prob[mask]).all()
                    for i in mask.nonzero(as_tuple=True)[0]:
                        actual = first_step(net, obs, initial, action=action[i:i + 1]).log_prob
                        torch.testing.assert_close(actual[0], log_prob[i], rtol=0, atol=1e-4)
            assert count == 2
    finally:
        torch.set_num_threads(old_threads)


def test_terminal_rejects_done_fault_with_stale_info():
    from types import SimpleNamespace

    from training.crforge_rl.lookahead import _terminal

    stale_info = {"fault": 0, "truncated": 0, "winner": -1}
    fault = object()
    running = SimpleNamespace(dones=[0], fault=lambda index: fault)
    failed = SimpleNamespace(dones=[1], fault=lambda index: fault)
    assert _terminal(running, 0, stale_info) == (False, True)
    assert _terminal(failed, 0, stale_info) == (True, False)


def test_base_only_cli_requires_minutes(capsys):
    from training.crforge_rl.lookahead import main

    with pytest.raises(SystemExit, match="2"):
        main(["--weights", "unused.pt", "--branch-prob", "0"])
    assert "--minutes is required with --branch-prob 0" in capsys.readouterr().err


def test_default_marks_keep_short_horizons_scorable():
    from training.crforge_rl.lookahead import _default_marks

    assert _default_marks(6) == [6]
    assert _default_marks(120) == [20, 40, 80, 120]


def test_base_only_cli_writes_game_trajectories(local_engine, tmp_path):
    import torch

    weights = ROOT / "runs/crforge/base/everlight_sharp.pt"
    if not weights.is_file() or not (ROOT / "models/firstlight/catalog_bundle.pt").is_file():
        pytest.skip("local Everlight model or catalog bundle is missing")
    out = tmp_path / "base"
    run = subprocess.run(
        [sys.executable, "-m", MODULE, "--weights", str(weights), "--out", str(out),
         "--workers", "1", "--device", "cpu", "--envs", "1", "--branch-prob", "0",
         "--deck-mix", "1", "0", "0", "--minutes", "0.16"],
        cwd=ROOT, capture_output=True, text=True, timeout=20,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "(0 branch)" in run.stdout
    shards = [torch.load(path, weights_only=True) for path in sorted(out.glob("worker-*.pt"))]
    assert shards and all(not shard["states"] for shard in shards), run.stdout + run.stderr
    games = [game for shard in shards for game in shard["base_games"]]
    assert games and all(game["features"].shape[0] == 2 and game["features"].shape[2] == 24
                         for game in games)


def test_aimed_spells_cover_the_biggest_enemy_group():
    from types import SimpleNamespace

    from training.crforge_rl.lookahead import _aimed_spells

    vocab = {"fireball": 10, "arrows": 11, "zap": 12}
    planes = torch.zeros(1, 14, 32, 18)
    planes[0, 7, 10, 4] = 3
    planes[0, 8, 11, 5] = 1
    planes[0, 7, 25, 15] = 1
    planes[0, 0, 25, 15] = 9  # own units do not attract spells
    cards = SimpleNamespace(
        mask=torch.tensor([[True, True, False, True]]),
        effective_card_vocab_id=torch.tensor([[2, 10, 11, 12]]),
        placement=torch.ones(1, 4, 32, 18, dtype=torch.bool),
    )
    obs = SimpleNamespace(explicit_spatial_planes=planes, candidates=cards)
    found = _aimed_spells(obs, lambda name: vocab.get(name, 1), 2)
    assert {c for c, _ in found} == {1, 3}
    for _, cell in found:
        assert (cell // 18 - 10) ** 2 + (cell % 18 - 4) ** 2 <= 2.5 ** 2
        assert (cell // 18 - 11) ** 2 + (cell % 18 - 5) ** 2 <= 2.5 ** 2
    assert len(_aimed_spells(obs, lambda name: vocab.get(name, 1), 1)) == 1
    planes[0, 7:9] = 0
    planes[0, 7, 25, 15] = 1  # a lone unit is left to the policy's own sampling
    assert _aimed_spells(obs, lambda name: vocab.get(name, 1), 2) == []
