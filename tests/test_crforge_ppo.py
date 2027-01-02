import json
import math
import shutil
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


DRIFT_LIMITS = (.25, .75, 1., .125)


def _drift_row(gate=.5, elixir=6., kl=.0625):
    return dict(gate_prob_mean=gate, elixir_at_play_mean=elixir, reference_kl=kl)


@pytest.mark.parametrize("gate,kl,reason", [
    (.24, .0625, "gate_prob_mean"), (.76, .0625, "gate_prob_mean"),
    (.25, .125, None), (.75, .125, None),
    (.5, .126, "reference_kl"), (None, .126, "reference_kl"),
    (.24, None, "gate_prob_mean"), (None, None, None),
])
def test_drift_stop_round_twenty_gate_and_kl_boundaries(gate, kl, reason):
    from training.crforge_rl.train_ppo import _drift_stop_reason

    # Pre-baseline extremes do not leak into the first window.
    history = [_drift_row(.99, 10., 1.)] * 15 + [_drift_row(gate, None, kl)] * 5
    assert _drift_stop_reason(history[:19], DRIFT_LIMITS) is None
    actual = _drift_stop_reason(history, DRIFT_LIMITS)
    assert actual is None if reason is None else actual is not None and reason in actual
    assert _drift_stop_reason(history, None) is None


def test_drift_stop_uses_frozen_baseline_and_requires_complete_windows():
    from training.crforge_rl.train_ppo import _drift_stop_reason

    first = [_drift_row(elixir=10.)] * 15
    baseline = [_drift_row(elixir=8.)] + [_drift_row(elixir=5.5)] * 4  # mean 6
    equal = [_drift_row(elixir=5.)] * 5
    low = [_drift_row(elixir=4.5)] * 5
    assert _drift_stop_reason(first + baseline + equal, DRIFT_LIMITS) is None
    # Enough modest rounds to catch an accidentally rolling baseline.
    history = first + baseline + equal * 3 + low
    assert "elixir_at_play_mean" in _drift_stop_reason(history, DRIFT_LIMITS)
    assert _drift_stop_reason(first + baseline[:-1] + [_drift_row(elixir=None)] + low, DRIFT_LIMITS) is None
    assert _drift_stop_reason(history[:-1] + [_drift_row(elixir=None)], DRIFT_LIMITS) is None
    assert _drift_stop_reason(first + baseline + [_drift_row(.1, None, 1.)] * 4
                              + [_drift_row(None, None, None)], DRIFT_LIMITS) is None


def _actor_payload(**telemetry):
    return dict(decisions=1, timing={}, games=[], full_counts={}, mask_stats={},
                rss_bytes=0, allocated=None, reserved=None, streams=[], **telemetry)


def test_drift_stop_elixir_payload_aggregation():
    from training.crforge_rl.train_ppo import _aggregate_payloads

    old = _actor_payload()
    first = _actor_payload(elixir_at_play_sum=8., elixir_at_play_count=1)
    second = _actor_payload(elixir_at_play_sum=12., elixir_at_play_count=3)
    assert _aggregate_payloads([old])["elixir_at_play_mean"] is None
    assert _aggregate_payloads([old, first, second])["elixir_at_play_mean"] == 5.


@pytest.mark.parametrize("limits", [
    (".5", ".5", "1", "1"), (".5", ".4", "1", "1"),
    (".2", ".8", "0", "1"), (".2", ".8", "1", "-1"),
    (".2", ".8", "1", "inf"), (".2", ".8", "nan", "1"),
    ("nan", "0", "1", "1"), (".2", ".8", "1"),
])
def test_drift_stop_cli_rejects_invalid_limits(tmp_path, monkeypatch, capsys, limits):
    from training.crforge_rl import train_ppo

    base = tmp_path / "base.pt"
    base.touch()
    monkeypatch.setattr(train_ppo, "full_speed", lambda: None)
    monkeypatch.setattr(train_ppo, "engine_unavailable_reason", lambda: None)
    monkeypatch.setattr(train_ppo, "run", lambda _: pytest.fail("invalid limits reached training"))
    with pytest.raises(SystemExit) as exc:
        train_ppo.main(["--base", str(base), "--drift-stop", *limits])
    assert exc.value.code == 2
    expected = "--drift-stop needs" if len(limits) == 4 else "expected 4 arguments"
    assert expected in capsys.readouterr().err


@pytest.fixture
def drift_trainer(monkeypatch, tmp_path):
    from training.crforge_rl import train_ppo

    class Policy(torch.nn.Linear):
        config = _MinimalPolicyConfig()
        play_adapter = None

    def update_policy(net, *_, policy_step, **__):
        with torch.no_grad():
            net.weight.add_(1)
        return {"policy_step": policy_step + 1, "ratio_mean": None}

    actor = SimpleNamespace(idx=0, conn=SimpleNamespace(send=lambda _: None))
    last = SimpleNamespace(elixir=6., gate=.5, collections=0, interrupt=False, shutdowns=0)
    artifact = tmp_path / "actor.pt"

    def collect(*_):
        if last.interrupt:
            raise KeyboardInterrupt
        last.collections += 1
        torch.save(_actor_payload(elixir_at_play_sum=last.elixir, elixir_at_play_count=1), artifact)
        return {0: (artifact, 0., 0.)}

    def shutdown(_):
        last.shutdowns += 1

    monkeypatch.setattr(train_ppo, "load_catalog_bundle", lambda: None)
    monkeypatch.setattr(train_ppo, "time", SimpleNamespace(monotonic=count().__next__))
    monkeypatch.setattr(train_ppo, "load_firstlight_model", lambda *_, **__: Policy(1, 1))
    monkeypatch.setitem(train_ppo.CRITICS, "plain", lambda: torch.nn.Linear(1, 1))
    monkeypatch.setattr(train_ppo, "_spawn_actors", lambda *_: [actor])
    monkeypatch.setattr(train_ppo, "_wait_ready", lambda *_: None)
    monkeypatch.setattr(train_ppo, "_recv_results", collect)
    recorder = SimpleNamespace(deck=torch.zeros(1), take=lambda: [])
    monkeypatch.setattr(train_ppo, "_policy_server",
                        lambda *_: SimpleNamespace(recorder=recorder, start_iteration=lambda *_: None,
                                                   serve=collect, rows=0, batches=0, busy=0.))
    monkeypatch.setattr(train_ppo, "round_record", lambda *_: {})
    monkeypatch.setattr(train_ppo.live_check, "require", lambda *_: None)
    monkeypatch.setattr(train_ppo, "_shutdown", shutdown)
    monkeypatch.setattr(train_ppo, "_compute_values_gae", lambda *_: (
        [], None, torch.tensor([0., 1.]), torch.tensor([0., 1.]),
        0., 0., 0., 0., last.gate, 0.,
    ))
    monkeypatch.setattr(train_ppo, "_train_critic", lambda *_: 0.)
    monkeypatch.setattr(train_ppo, "_train_policy", update_policy)
    monkeypatch.setattr(train_ppo, "full_speed", lambda: None)
    monkeypatch.setattr(train_ppo, "engine_unavailable_reason", lambda: None)
    base = tmp_path / "base.pt"
    base.touch()

    def execute(out, rounds, *, resume=False, enabled=True, pool=False):
        return train_ppo.main(["--base", str(base), "--out", str(out), "--actor-device",
                               "server" if pool else "cpu", "--actors", "1",
                               "--critic-warmup", "0", "--snapshot-every", "0",
                               "--start-iteration", "100", "--iterations", str(rounds)]
                              + (["--resume"] if resume else [])
                              + (["--pool", str(base), "--account-deck", "--live-levels", "1"] if pool else [])
                              + (["--drift-stop", *map(str, DRIFT_LIMITS)] if enabled else []))

    return execute, last


@dataclass
class _MinimalPolicyConfig:
    pass


def test_drift_stop_resume_uses_checkpoint_history_and_exits_after_saving(
    drift_trainer, tmp_path, capsys,
):
    execute, last = drift_trainer
    out = tmp_path / "training"
    assert execute(out, 20) == 0
    last.interrupt = True
    assert execute(out, 1, resume=True) == 130
    last.interrupt = False
    last.elixir = 4.
    (out / "policy.pt").unlink()
    (out / "metrics.jsonl").unlink()  # history must come from latest.pt only
    assert execute(out, 10, resume=True) == 3
    assert last.collections == 23
    assert last.shutdowns == 3
    lines = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [line["drift_stop"] for line in lines[:-1]] == [None, None]
    assert "elixir_at_play_mean" in lines[-1]["drift_stop"]
    assert lines[-1]["elixir_at_play_mean"] == 4.
    assert f"[train] drift stop: {lines[-1]['drift_stop']}" in capsys.readouterr().err
    checkpoint = torch.load(out / "latest.pt", weights_only=True)
    exported = torch.load(out / "policy.pt", weights_only=True)
    assert checkpoint["iteration"] == lines[-1]["iteration"]
    assert checkpoint["policy_step"] == 23
    for key in exported["model_state_dict"]:
        torch.testing.assert_close(exported["model_state_dict"][key], checkpoint["model_state_dict"][key])


@pytest.mark.parametrize("mode", ["copied", "legacy", "disabled", "never_enabled"])
def test_drift_stop_without_same_run_enabled_history(drift_trainer, tmp_path, mode):
    execute, last = drift_trainer
    out = tmp_path / "training"
    assert execute(out, 19, enabled=mode != "legacy") == 0
    if mode == "copied":
        copy = tmp_path / "copied"
        copy.mkdir()
        shutil.copyfile(out / "latest.pt", copy / "latest.pt")
        out = copy
    if mode == "never_enabled":
        out = tmp_path / "fresh"
    last.gate = .99
    # Long enough to hit a bad window with carried history, but not from scratch.
    rounds = 24 if mode == "never_enabled" else 8
    assert execute(out, rounds, resume=True, enabled=mode not in {"disabled", "never_enabled"}) == 0
    lines = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert all(line["drift_stop"] is None for line in lines)


def test_drift_stop_pool_exports_the_fixed_policy_when_stopping(drift_trainer, tmp_path):
    execute, last = drift_trainer
    out = tmp_path / "training"
    assert execute(out, 19) == 0
    old = torch.load(out / "latest.pt", weights_only=True)
    (out / "policy.pt").unlink()
    last.gate = .99
    assert execute(out, 8, resume=True, pool=True) == 3
    latest = torch.load(out / "latest.pt", weights_only=True)
    assert latest["policy_step"] == old["policy_step"]
    torch.testing.assert_close(latest["model_state_dict"]["weight"], old["model_state_dict"]["weight"])
    exported = torch.load(out / "policy.pt", weights_only=True)
    assert not torch.equal(exported["model_state_dict"]["weight"], latest["model_state_dict"]["weight"])


def test_shaping_telescopes_and_ignores_terminal_board():
    from training.crforge_rl.ppo_core import shaped_reward

    gamma = .999
    potentials = [.1, -.2, .25, 99.]
    rewards = [shaped_reward(a, b, gamma, 1. if i == 2 else None)
               for i, (a, b) in enumerate(zip(potentials, potentials[1:]))]
    assert sum(gamma**i * r for i, r in enumerate(rewards)) == pytest.approx(gamma**2 - .1)


def test_gae_resets_at_done_and_bootstraps_rollout_cut():
    from training.crforge_rl.ppo_core import gae

    adv, returns = gae(torch.tensor([0., 1., 0.]), torch.tensor([.2, .3, .4]),
                       torch.tensor([False, True, False]), .8, gamma=.9, lam=.5)
    torch.testing.assert_close(adv, torch.tensor([.385, .7, .32]))
    torch.testing.assert_close(returns, adv + torch.tensor([.2, .3, .4]))


def test_masked_policy_loss_has_no_invalid_direct_gradient():
    from training.crforge_rl.ppo_core import policy_objective

    logp = torch.tensor([0., 100., 0.], requires_grad=True)
    loss, _ = policy_objective(logp, torch.zeros(3), torch.tensor([1., 1000., -1.]),
                               torch.tensor([True, False, True]), .1)
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([-.5, 0., .5]))


@pytest.fixture(scope="module")
def everlight():
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
    from training.crforge_rl.duel import ROOT

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bundle = load_catalog_bundle()
        net = load_firstlight_model(ROOT / "models/firstlight/everlight.pt", bundle=bundle, device="cpu")
        yield net, bundle
    finally:
        torch.set_num_threads(previous)


def _state():
    from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState

    return GameState(elapsed_s=15., phase=1, own_elixir=8.,
                     opponent_elixir=ElixirInterval(4., 4.),
                     opponent_cycle=CycleState((), (), None, (), 8, {}, (), ()),
                     hand=(CardSlot(0, "giant", 5, True), CardSlot(1, "knight", 3, True),
                           CardSlot(2, None, 0, False), CardSlot(3, None, 0, False)))


def _observations(net, bundle):
    from cr_agent.state.schemas import UnitState
    from training.crforge_rl.sim_policy import BatchedFirstLight

    adapter = BatchedFirstLight(net, bundle)._new_seat().adapter
    state = _state()
    rows = []
    for t in range(5):
        obs = replace(state, elapsed_s=15. + t * .25, units=(
            UnitState("knight", "unit", "enemy", 6., 20. - t / 4, .5, track_id=1),
        ))
        adapter.note_time(obs)
        rows.append(adapter.encode(obs)[0])
    return rows


def test_first_command_ratio_one_across_mid_sequence_done(everlight):
    from training.crforge_rl.ppo_core import first_step, replay_sequence

    net, bundle = everlight
    rows = _observations(net, bundle)
    starts = torch.tensor([[False], [False], [True], [False], [False]])
    with torch.no_grad(), torch.random.fork_rng():
        torch.manual_seed(123)
        initial = net.initial_state(1)
        initial.hidden.fill_(.2)
        initial.cell.fill_(-.2)
        state = initial
        actions, old = [], []
        for row, start in zip(rows, starts):
            if start.item():
                state = net.initial_state(1)
            step = first_step(net, row, state)
            actions.append(step.action)
            old.append(step.log_prob)
            state = step.state
        replay = list(replay_sequence(net, rows, initial, starts, actions))
        ratio = (torch.stack([r.log_prob for r in replay]) - torch.stack(old)).exp()
        assert (ratio - 1).abs().max() < 1e-3
        torch.testing.assert_close(replay[-1].state.hidden, state.hidden)
        assert all(r.log_prob.dtype == torch.float32 for r in replay)


def test_checkpoint_round_trip_and_direct_export(tmp_path, everlight):
    from cr_agent.policy.firstlight_v4.build import load_firstlight_model
    from training.crforge_rl.ppo_core import Critic, first_step, save_training, load_training

    net, bundle = everlight
    critic = Critic()
    opt = torch.optim.Adam(critic.parameters())
    policy_opt = torch.optim.Adam(net.parameters())
    critic(torch.ones(1, critic.input_dim)).sum().backward()
    opt.step()
    save_training(tmp_path / "resume.pt", net, critic, policy_opt, opt, 3, {"gamma": .999},
                  export=tmp_path / "policy.pt")
    restored = Critic()
    restored_opt = torch.optim.Adam(restored.parameters())
    payload = load_training(tmp_path / "resume.pt", net, restored, policy_opt, restored_opt)
    assert payload["iteration"] == 3 and payload["settings"] == {"gamma": .999}
    assert restored_opt.state_dict()["state"]
    x = torch.ones(1, critic.input_dim)
    torch.testing.assert_close(critic(x), restored(x))
    exported = load_firstlight_model(tmp_path / "policy.pt", bundle=bundle, device="cpu")
    row = _observations(net, bundle)[0]
    with torch.no_grad():
        expected = first_step(net, row, net.initial_state(1))
        actual = first_step(exported, row, exported.initial_state(1), action=expected.action)
    torch.testing.assert_close(expected.log_prob, actual.log_prob, rtol=0, atol=0)
    torch.testing.assert_close(expected.state.hidden, actual.state.hidden, rtol=0, atol=0)


def test_sharpen_policy_exports_tempered_distributions(tmp_path, everlight):
    from cr_agent.policy.firstlight_v4.build import load_firstlight_model
    from training.crforge_rl.duel import ROOT
    from training.crforge_rl.ppo_core import first_step
    from scripts.sharpen_policy import main

    net, bundle = everlight
    out = tmp_path / "sharp.pt"
    gate_temp, action_temp = 0.61, 0.73
    assert main(["--weights", str(ROOT / "models/firstlight/everlight.pt"), "--out", str(out),
                 "--gate-temperature", str(gate_temp), "--action-temperature", str(action_temp)]) == 0
    sharp = load_firstlight_model(out, bundle=bundle, device="cpu")
    row = _observations(net, bundle)[0]
    with torch.no_grad():
        original = first_step(net, row, net.initial_state(1))
        actual = first_step(sharp, row, sharp.initial_state(1), action=original.action)
    for name, temp in (("gate", gate_temp), ("candidate", action_temp), ("location", action_temp)):
        # Dividing normalized log-probs and renormalizing equals scaling the
        # original legal logits; masked entries retain zero probability.
        logits = getattr(original, name)
        assert (logits.exp() > 0).sum() > 1
        expected = (logits / temp).softmax(-1)
        assert (getattr(actual, name).exp() - expected).abs().max().item() < 1e-4


def test_sharpen_policy_refuses_models_output(tmp_path, capsys):
    from training.crforge_rl.duel import ROOT
    from scripts.sharpen_policy import main

    with pytest.raises(SystemExit, match="2"):
        main(["--weights", str(tmp_path / "unused.pt"),
              "--out", str(ROOT / "models" / "sharp-test.pt"),
              "--gate-temperature", "0.5", "--action-temperature", "0.5"])
    assert "models/" in capsys.readouterr().err


def test_train_policy_settings_and_missing_base(tmp_path, capsys):
    from training.crforge_rl import train_ppo

    defaults = train_ppo._build_settings(train_ppo._parser().parse_args([]))
    assert defaults["base"] == str(train_ppo.ROOT / "models/firstlight/everlight.pt")
    assert (defaults["trainable"], defaults["replay_chunk"], defaults["adam_beta1"]) == ("all", 8, 0.9)
    missing = tmp_path / "missing.pt"
    args = ["--base", str(missing), "--trainable", "heads", "--replay-chunk", "3", "--adam-beta1", "0.5"]
    settings = train_ppo._build_settings(train_ppo._parser().parse_args(args))
    assert settings["base"] == str(missing.resolve())
    assert (settings["trainable"], settings["replay_chunk"], settings["adam_beta1"]) == ("heads", 3, 0.5)
    with pytest.raises(SystemExit, match="2"):
        train_ppo.main(args)
    assert "--base" in capsys.readouterr().err


def test_resume_rejects_different_base(tmp_path):
    from training.crforge_rl.ppo_core import Critic, load_training, save_training

    net, critic = torch.nn.Linear(2, 1), Critic()
    policy_opt, critic_opt = torch.optim.Adam(net.parameters()), torch.optim.Adam(critic.parameters())
    path = tmp_path / "latest.pt"
    base = str(tmp_path / "base.pt")
    save_training(path, net, critic, policy_opt, critic_opt, 4, {"base": base})
    assert load_training(path, net, critic, policy_opt, critic_opt, expected_base=base)["iteration"] == 4
    with pytest.raises(ValueError, match="--base"):
        load_training(path, net, critic, policy_opt, critic_opt, expected_base=str(tmp_path / "other.pt"))


def test_heads_replay_gradients_and_step_match_frozen_boundary(everlight):
    from cr_agent.policy.firstlight_v4.tensors import GATE_ACT, concatenate_padded_tensor_records
    from training.crforge_rl.ppo_core import first_step, policy_objective
    from training.crforge_rl.train_ppo import DEFAULTS, _make_policy_optimizer, _replay_minibatch

    net, bundle = everlight
    rows = _observations(net, bundle)[:3]
    initial = net.initial_state(1)
    with torch.no_grad():
        state = initial
        actions = []
        for row in rows:
            action = torch.tensor([[GATE_ACT, 0, 0]])
            step = first_step(net, row, state, action=action)
            action[:, 1] = step.candidate.argmax(1)
            step = first_step(net, row, state, action=action)
            action[:, 2] = step.location.argmax(1)
            assert step.grid.all() and step.legal.all()
            actions.append(action)
            state = step.state
    segment = {
        "obs": concatenate_padded_tensor_records(tuple(rows)), "initial": initial,
        "start": torch.zeros(len(rows), dtype=torch.bool), "action": torch.cat(actions),
        "adv": torch.tensor([1., -.25, .5]), "valid": torch.ones(len(rows), dtype=torch.bool),
        "logp": torch.zeros(len(rows)),
    }
    named = dict(net.named_parameters())
    before = {name: p.detach().clone() for name, p in named.items()}
    expected_modules = {"gate_head", "decoder_initial", "cross_attention", "decoder_norm",
                        "candidate_query", "candidate_key", "location_condition", "location_film",
                        "location_key", "location_query", "constant_spatial_memory"}
    expected = {name for name in named if name.split(".")[0] in expected_modules}
    # Make both inputs differentiable so accidentally recording the frozen core
    # would be observable even with all its parameters marked non-trainable.
    scalars = segment["obs"].match_scalars.requires_grad_(True)
    initial.hidden.requires_grad_(True)
    try:
        grads = {}
        for mode in ("all", "heads"):
            settings = dict(DEFAULTS, trainable=mode, adam_beta1=0.5, bf16=False)
            opt = _make_policy_optimizer(net, settings)
            net.zero_grad(set_to_none=True)
            scalars.grad = initial.hidden.grad = None
            assert opt.param_groups[0]["betas"] == (0.5, 0.999)
            if mode == "heads":
                assert {name for name, p in named.items() if p.requires_grad} == expected
                assert {id(p) for group in opt.param_groups for p in group["params"]} == {
                    id(named[name]) for name in expected
                }

            outs = _replay_minibatch(net, [segment], settings, torch.device("cpu"))
            loss, _ = policy_objective(outs["logp"], outs["logp"].detach(),
                                       outs["adv"], outs["valid"], .1)
            (loss - .01 * outs["entropy"].mean()).backward()
            if mode == "all":
                assert all(p.requires_grad for p in named.values())
                assert named["lstm_core.weight_hh"].grad is not None
                assert scalars.grad is not None and initial.hidden.grad is not None
                grads = {name: named[name].grad.detach().clone() for name in expected}
            else:
                assert scalars.grad is None and initial.hidden.grad is None
                for name in expected:
                    actual, reference = named[name].grad, grads[name]
                    assert actual.dtype == reference.dtype == torch.float32
                    if name in {"candidate_key.bias", "location_key.bias"}:
                        # Each bias adds the same shift to all logits in its
                        # distribution; the exact gradient is zero.
                        assert max(actual.abs().max(), reference.abs().max()) < 1e-7, name
                    else:
                        error = (actual - reference).norm()
                        assert error <= 1e-5 * reference.norm(), (name, error.item(), reference.norm().item())
                opt.step()
                assert any(not torch.equal(named[name], before[name]) for name in expected)
                for name, p in named.items():
                    if name not in expected:
                        assert p.grad is None
                        assert torch.equal(p.detach().reshape(-1).view(torch.uint8),
                                           before[name].reshape(-1).view(torch.uint8)), name
    finally:
        with torch.no_grad():
            for name, p in named.items():
                p.copy_(before[name])
        net.requires_grad_(True)
        net.zero_grad(set_to_none=True)


def test_noise_seed_and_zero_configuration():
    from cr_agent.state.schemas import UnitState
    from training.crforge_rl.vision_noise import NoiseConfig, VisionNoise

    state = replace(_state(), units=(UnitState("knight", "unit", "enemy", 6., 20., .5, track_id=1),))
    a, b = VisionNoise(19), VisionNoise(19)
    assert [a(state) for _ in range(32)] == [b(state) for _ in range(32)]
    config = NoiseConfig.disabled()
    assert VisionNoise(19, config)(state) == state


def test_train_and_evaluation_deck_and_seed_namespaces():
    from training.crforge_rl.decks import EVAL_DECKS, TRAIN_DECKS, USER_DECK
    from training.crforge_rl.evaluate import evaluation_schedule
    from training.crforge_rl.train_ppo import training_seed

    assert len(TRAIN_DECKS) == 12 and len(EVAL_DECKS) == 4
    assert not {frozenset(d) for d in (*TRAIN_DECKS, USER_DECK)} & {frozenset(d) for d in EVAL_DECKS}
    train = {training_seed(19, i) for i in range(32)}
    schedule = evaluation_schedule(16, 19)
    assert all(a.seed == b.seed and a.a_seat != b.a_seat for a, b in zip(schedule[::2], schedule[1::2]))
    assert all(0 <= s < 2**30 for s in train)
    assert all(2**30 <= g.seed < 2**31 for g in schedule)


def test_defaults_schedules_and_checkpoint_policy_step(tmp_path):
    from training.crforge_rl.ppo_core import Critic, load_training, save_training
    from training.crforge_rl.train_ppo import DEFAULTS, kl_coef_at, policy_lr_at

    assert DEFAULTS["lam"] == pytest.approx(0.97)
    assert DEFAULTS["crown_shaping"] == pytest.approx(0.3)
    assert DEFAULTS["hp_shaping"] == pytest.approx(0.3)
    assert DEFAULTS["policy_lr"] == pytest.approx(1e-5)
    settings = {"start_iteration": 5, "kl_initial": .05, "kl_min": 0., "kl_anneal": 100}
    # Absolute iteration, not iteration - start_iteration.
    assert kl_coef_at(50, settings) == pytest.approx(.025)
    base = 1e-5
    assert policy_lr_at(base, 0) == pytest.approx(base / 20)
    assert policy_lr_at(base, 9) == pytest.approx(base / 2)
    assert policy_lr_at(base, 19) == pytest.approx(base)
    assert policy_lr_at(base, 200) == pytest.approx(base)


def test_reference_weight_follows_the_drift(tmp_path):
    from training.crforge_rl.ppo_core import Critic, load_training, save_training
    from training.crforge_rl.train_ppo import KL_COEF_MAX, adapt_kl

    settings = {"kl_target": .02, "kl_min": .02}
    assert adapt_kl(.05, .05, settings) == pytest.approx(.075)
    assert adapt_kl(.05, .02, settings) == pytest.approx(.05)
    assert adapt_kl(.05, .005, settings) == pytest.approx(.05 / 1.5)
    assert adapt_kl(.05, None, settings) == pytest.approx(.05)
    assert adapt_kl(.02, 0., settings) == pytest.approx(.02)
    assert adapt_kl(9., 1., settings) == KL_COEF_MAX

    net, critic = torch.nn.Linear(2, 1), Critic()
    opts = [torch.optim.Adam(m.parameters()) for m in (net, critic)]
    save_training(tmp_path / "latest.pt", net, critic, *opts, 3, {}, kl_coef=.075)
    assert load_training(tmp_path / "latest.pt", net, critic, *opts)["kl_coef"] == pytest.approx(.075)


def test_opened_choices_keep_their_order_and_stay_legal():
    from training.crforge_rl.ppo_core import _open_up
    lowest = torch.finfo(torch.float32).min
    base = torch.distributions.Categorical(logits=torch.tensor([[3., 0., lowest], [3., 0., lowest]]))
    assert torch.allclose(_open_up(base, 1.).probs, base.probs)
    wide = _open_up(base, torch.tensor([[1.], [3.]]))
    assert torch.allclose(wide.probs[0], base.probs[0])
    assert wide.probs[1, 0] < base.probs[1, 0] and wide.probs[1, 0] == pytest.approx(1 / (1 + math.exp(-1)))
    assert wide.probs[:, 2].eq(0).all() and torch.isfinite(wide.logits).all()


def test_advantage_normalization_clips_only_valid_stats():
    from training.crforge_rl.ppo_core import Critic
    from training.crforge_rl.train_ppo import _compute_values_gae

    critic = Critic()
    with torch.no_grad():
        for p in critic.parameters():
            p.zero_()
    n = 40
    reward = torch.zeros(n)
    reward[-1] = 1.0
    seg = {
        "action": torch.zeros(1, 3, dtype=torch.long),
        "features": torch.zeros(n, critic.input_dim),
        "reward": reward,
        "done": torch.ones(n, dtype=torch.bool),
        "valid": torch.ones(n, dtype=torch.bool),
        "gate": torch.zeros(n),
        "entropy": torch.zeros(n),
        "adv": torch.zeros(n),
        "returns": torch.zeros(n),
    }
    # Use a single-step segment shape requirement: split into n one-step views is
    # unnecessary; _compute_values_gae only indexes adv inside each segment.
    seg["action"] = torch.zeros(n, 3, dtype=torch.long)
    # _compute_values_gae reads segment length from "action".shape[0] for slicing;
    # use one segment of length n instead.
    streams = [{"segments": [seg], "bootstrap": None}]
    settings = {"gamma": .999, "lam": .97}
    out, *_rest, clip_fraction, norm_std, _, _ = _compute_values_gae(streams, critic, torch.device("cpu"), settings)
    adv = out[0]["adv"]
    assert adv.abs().max().item() <= 5.0
    # One outlier among 40 valid rows: pre-clip z-score sqrt(39) > 5.
    assert clip_fraction == pytest.approx(1 / 40)
    assert norm_std == pytest.approx(1.0, abs=1e-4)
    # Invalid rows must not affect the normalization statistics.
    invalid = seg | {"valid": torch.zeros(n, dtype=torch.bool)}
    invalid["adv"] = torch.zeros(n)
    # Ensure stats are computed on valid only by comparing against a valid-only run.
    out_invalid, *_r2, clip_fraction2, _, _, _ = _compute_values_gae(
        [{"segments": [invalid], "bootstrap": None}], critic, torch.device("cpu"), settings)
    assert clip_fraction2 == 0.0


def test_empty_valid_minibatch_is_skipped():
    from torch import nn
    from training.crforge_rl.train_ppo import _train_policy

    class DummyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def refresh_rollout_static_memory(self):
            pass

    net = DummyNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    seg = {
        "action": torch.zeros(2, 3, dtype=torch.long),
        "valid": torch.zeros(2, dtype=torch.bool),
        "logp": torch.zeros(2),
        "candidate_logp": torch.zeros(2),
        "adv": torch.zeros(2),
    }
    settings = {
        "seed": 0, "epochs": 1, "minibatch_sequences": 8, "clip": .1,
        "kl_initial": 0.0, "kl_min": 0.0, "kl_anneal": 1000,
        "target_kl": .02, "entropy_coef": .01, "bf16": False,
        "sequence_length": 2, "policy_lr": 1e-5, "replay_chunk": 8,
    }
    result = _train_policy(net, opt, [seg], settings, torch.device("cpu"), 0)
    assert result["minibatches_run"] == 0
    assert result["skipped_empty_minibatches"] >= 1
    assert result["approx_kl"] is None
    assert result["policy_step"] == 0


def test_kl_stop_skips_update_and_lr_warmup(monkeypatch):
    from torch import nn
    from training.crforge_rl import train_ppo

    class DummyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def refresh_rollout_static_memory(self):
            pass

    def make_outputs(logp_value, old_logp_value, requires_grad=True):
        logp = torch.full((2,), logp_value, dtype=torch.float32, requires_grad=requires_grad)
        return {
            "adv": torch.ones(2), "valid": torch.ones(2, dtype=torch.bool),
            "old_logp": torch.full((2,), old_logp_value), "logp": logp,
            "gate": torch.zeros(2, 2), "candidate": torch.zeros(2, 6),
            "location": torch.zeros(2, 576), "grid": torch.zeros(2, dtype=torch.bool),
            "legal": torch.ones(2, dtype=torch.bool), "entropy": torch.zeros(2),
            "actions_flat": torch.zeros(2, 3, dtype=torch.long),
        }

    seg = {
        "action": torch.zeros(2, 3, dtype=torch.long),
        "valid": torch.ones(2, dtype=torch.bool),
        "logp": torch.zeros(2), "candidate_logp": torch.zeros(2), "adv": torch.zeros(2),
    }
    settings = {
        "seed": 0, "epochs": 1, "minibatch_sequences": 1, "clip": .1,
        "kl_initial": 0.0, "kl_min": 0.0, "kl_anneal": 1000,
        "target_kl": .02, "entropy_coef": .01, "bf16": False,
        "sequence_length": 16, "policy_lr": 1e-4, "replay_chunk": 8,
    }
    net = DummyNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    monkeypatch.setattr(train_ppo, "_post_update_kl", lambda *a, **k: {})
    # approx_kl = expm1(delta) - delta; delta .1 gives ~0.005, delta .5 gives ~0.149.
    monkeypatch.setattr(train_ppo, "_replay_minibatch",
                        lambda *a, **k: make_outputs(.5, 0.0))
    before = net.p.detach().clone()
    result = train_ppo._train_policy(net, opt, [seg], settings, torch.device("cpu"), 0)
    assert result["stopped_early"] is True
    assert result["minibatches_run"] == 0
    assert result["policy_step"] == 0
    assert result["kl_trigger_approx_kl"] > 1.5 * settings["target_kl"]
    assert torch.equal(net.p.detach(), before)

    # Two small-KL minibatches apply two warmup steps: 1/20 and 2/20 of base lr.
    monkeypatch.setattr(train_ppo, "_replay_minibatch",
                        lambda *a, **k: make_outputs(.001, 0.0))
    settings["epochs"] = 2
    result = train_ppo._train_policy(net, opt, [seg], settings, torch.device("cpu"), 0)
    assert result["minibatches_run"] == 2
    assert result["policy_step"] == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(settings["policy_lr"] * 2 / 20)


@pytest.mark.parametrize("held", [False, True])
def test_chunked_policy_update_equals_whole_minibatch(monkeypatch, held):
    from torch import nn
    from training.crforge_rl import train_ppo

    class DummyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.tensor([.01, -.02]))

        def refresh_rollout_static_memory(self):
            pass

    generator = torch.Generator().manual_seed(3)
    segments = [{"action": torch.zeros(4, 3, dtype=torch.long), "x": torch.randn(4, 2, generator=generator),
                 "valid": torch.rand(4, generator=generator) > .3, "adv": torch.randn(4, generator=generator)}
                for _ in range(5)]
    segments.append(dict(segments[0], valid=torch.zeros(4, dtype=torch.bool)))
    if held:  # The last one is a battle in which the learner could not play: it teaches through the reference only.
        segments = [dict(s, reference=None) for s in segments]

    def replay(net, chunk, settings, device):
        x, valid, adv = (torch.cat([s[k] for s in chunk]) for k in ("x", "valid", "adv"))
        n = len(valid)
        return {"logp": x @ net.p, "old_logp": torch.zeros(n), "adv": adv, "valid": valid,
                "legal": torch.ones_like(valid) if held else valid,
                "entropy": (x @ net.p) ** 2, "gate": torch.zeros(n, 2), "candidate": torch.zeros(n, 6),
                "location": torch.zeros(n, 576), "grid": torch.zeros(n, dtype=torch.bool),
                "actions_flat": torch.zeros(n, 3, dtype=torch.long)}

    monkeypatch.setattr(train_ppo, "_replay_minibatch", replay)
    monkeypatch.setattr(train_ppo, "_reference_kl_tensor", lambda mb, outs, *a: (outs["logp"] - 1) ** 2 if held else None)
    monkeypatch.setattr(train_ppo, "_post_update_kl", lambda *a, **k: {})
    settings = {"seed": 0, "epochs": 1, "minibatch_sequences": 6, "clip": .1, "kl_initial": .5 * held, "kl_min": .5 * held,
                "kl_anneal": 1000, "target_kl": 1., "entropy_coef": .01, "bf16": False, "policy_lr": 1.}
    updated = []
    for size in (1, 4, 6):
        settings["replay_chunk"] = size
        net = DummyNet()
        result = train_ppo._train_policy(net, torch.optim.SGD(net.parameters(), lr=1.), list(segments), settings,
                                         torch.device("cpu"), 0)
        assert result["minibatches_run"] == 1
        updated.append((net.p.detach().clone(), result["approx_kl"], result["policy_loss"]))
        if held:
            x, n_valid = torch.cat([s["x"] for s in segments]), sum(int(s["valid"].sum()) for s in segments)
            expected = ((x @ torch.tensor([.01, -.02]) - 1) ** 2).sum().item() / n_valid
            assert result["reference_kl"] == pytest.approx(expected, rel=1e-5)
    for params, kl, loss in updated[1:]:
        assert torch.allclose(params, updated[0][0], atol=1e-6)
        assert kl == pytest.approx(updated[0][1], abs=1e-6) and loss == pytest.approx(updated[0][2], abs=1e-6)


def test_cached_adapter_encode_matches_base_field_by_field(everlight):
    from cr_agent.policy.firstlight_adapter import FirstLightAdapter
    from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState, TowerState, UnitState
    from cr_agent.state.tables import load_catalog
    from training.crforge_rl.duel import ROOT
    from training.crforge_rl.sim_policy import BatchedFirstLight

    net, bundle = everlight
    catalog = load_catalog(str(ROOT / "configs/cards.yaml"))
    wrapper = BatchedFirstLight(net, bundle, catalog)
    base = FirstLightAdapter(net.config, wrapper._names, wrapper._raw_ids, catalog)
    cached = wrapper._new_seat().adapter

    def compare(a, b, path="record"):
        if torch.is_tensor(a):
            assert torch.is_tensor(b), path
            assert a.shape == b.shape and a.dtype == b.dtype, path
            assert torch.equal(a, b), path
        elif is_dataclass(a):
            assert type(a) is type(b), path
            for item in fields(a):
                compare(getattr(a, item.name), getattr(b, item.name), f"{path}.{item.name}")
        elif isinstance(a, (list, tuple)):
            assert type(a) is type(b) and len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                compare(x, y, f"{path}[{i}]")
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), path
            for key in a:
                compare(a[key], b[key], f"{path}.{key}")
        else:
            assert a == b, path

    cycle = CycleState(("knight", "giant", "archers", "musketeer"), ("giant", "knight"), None, (), 4,
                       {}, (), ())
    unit_variants = (
        (),
        (UnitState("knight", "unit", "enemy", 6., 20., .5, track_id=1),),
        (UnitState("knight", "unit", "ally", 2., 8., .8, track_id=2),
         UnitState("giant", "unit", "enemy", 9., 25., 1., track_id=3),
         UnitState("cannon", "building", "ally", 3., 7., .6, track_id=4),
         UnitState("bats", "unit", "enemy", 5., 18., .3, air=True, track_id=5),
         UnitState("mini_pekka", "unit", "unknown", 1., 2., None, track_id=-1)),
    )
    for i, units in enumerate(unit_variants):
        towers = {
            "ally_king": TowerState(None, None, "king"), "ally_left": TowerState(5000., 1., "princess"),
            "ally_right": TowerState(5000., 1., "princess"), "enemy_king": TowerState(None, None, "king"),
            "enemy_left": TowerState(0., 0., "princess") if i >= 1 else TowerState(None, None, "princess"),
            "enemy_right": TowerState(None, None, "princess"),
        }
        state = GameState(
            elapsed_s=15. + i, phase=1, own_elixir=8.,
            opponent_elixir=ElixirInterval(4., 4.), opponent_cycle=cycle,
            hand=(CardSlot(0, "giant", 5, True), CardSlot(1, "knight", 3, True),
                  CardSlot(2, "archers", 3, True), CardSlot(3, "fireball", 4, True)),
            units=units, towers=towers,
            own_deck=("giant", "minions", "musketeer", "knight", "mini_pekka", "archers", "arrows", "fireball"),
        )
        for adapter in (base, cached):
            adapter.note_time(state)
        out_base, plan_base = base.encode(state)
        out_cached, plan_cached = cached.encode(state)
        compare(out_base, out_cached)
        compare(plan_base, plan_cached, "plan")


def test_t1_batched_inference_and_seeded_reproducibility(everlight):
    import numpy as np
    from training.crforge_rl.sim_policy import BatchedFirstLight

    net, bundle = everlight
    mask = np.ones(1 + 4 * 18 * 32, dtype=bool)
    state = _state()
    requests = {7: (state, mask), 8: (replace(state, elapsed_s=15.25), mask)}
    ticks = {7: 10, 8: 10}

    def run():
        policy = BatchedFirstLight(net, bundle, temperature=1.0, decision_ticks=5)
        torch.manual_seed(123)
        actions = policy.act(requests, ticks=ticks)
        return actions, policy.batch_calls, policy.policy_steps, policy.encoding_s

    actions_a, calls_a, steps_a, _ = run()
    actions_b, calls_b, steps_b, _ = run()
    # Both T=1 seats are inferred in one batched call.
    assert calls_a == 1 and steps_a == 2
    assert calls_b == 1 and steps_b == 2
    assert actions_a == actions_b


def test_server_routes_guest_rows_and_keeps_their_memory(monkeypatch):
    from contextlib import nullcontext
    from dataclasses import dataclass
    from types import SimpleNamespace

    import numpy as np

    from cr_agent.policy.firstlight_v4.tensors import RecurrentPolicyStateV4, TensorRecordV4
    from training.crforge_rl import inference_server as server
    from training.crforge_rl.styles import SELF

    @dataclass
    class Obs(TensorRecordV4):
        row: torch.Tensor

        def index_select(self, rows):
            return Obs(self.row[rows])

    class Net:
        def __init__(self, tag, width=1):
            self.tag, self.width = tag, width
            self.inputs = None

        def initial_state(self, n, *, device):
            return RecurrentPolicyStateV4(hidden=torch.zeros(n, self.width, device=device),
                                          cell=torch.zeros(n, self.width, device=device))

        def __call__(self, obs, state, *, validate):
            assert state.hidden.shape == state.cell.shape == (len(obs.row), self.width)
            self.inputs = state
            return SimpleNamespace(encoded=None, state=state)

    calls = []

    def distribution(net, obs, context, *, action, sample_rows, heat):
        calls.append((net.tag, obs.row.tolist(), None if heat is None else heat[0].flatten().tolist()))
        change = obs.row[:, None] * torch.arange(1, net.width + 1)
        state = RecurrentPolicyStateV4(hidden=context.state.hidden + change,
                                       cell=context.state.cell - change)
        zeros = torch.zeros(len(obs.row))
        return SimpleNamespace(state=state, action=obs.row.new_full((len(obs.row), 3), net.tag),
                               grid=zeros.bool(), legal=zeros.bool(), log_prob=zeros, entropy=zeros,
                               gate=zeros[:, None].expand(-1, 2), candidate=zeros[:, None].expand(-1, 5),
                               location=zeros[:, None])

    monkeypatch.setattr(server, "first_distribution", distribution)
    guest_net = Net(4, width=2)
    policy = server.PolicyServer(Net(1), Net(2), {"actors": 2, "envs": 2, "bf16": False, "explore": (2., 3.)},
                                 "cpu", lambda *_: nullcontext(), None, guest=guest_net)
    policy.snapshot = Net(3)
    guest = server.KINDS["guest"]

    def request(rows, envs, sides, kinds, *, fresh=False, keep=(), take_up=()):
        return server.Request(Obs(np.array(rows)), np.array(envs), np.array(sides), np.array(kinds),
                              np.full(len(rows), fresh), np.array(kinds) == server.LEARNER, [SELF] * len(rows), True,
                              np.array(keep, dtype=np.int64), np.array(take_up, dtype=np.int64))

    a = request([7, 1, 2], [0, 0, 1], [1, 0, 0], [guest, server.LEARNER, server.CURRENT], fresh=True)
    b = request([3, 11, 4], [0, 1, 1], [0, 1, 0], [server.SNAPSHOT, guest, server.EVERLIGHT], fresh=True)
    first, second = policy.answer([(0, a), (1, b)])
    assert calls == [(1, [1, 2], [2., 1.]), (3, [3], None), (2, [4, 1], [1., 2.]), (4, [7, 11], None)]
    assert first.packed[:, 0].tolist() == [4, 1, 1]
    assert second.packed[:, 0].tolist() == [3, 4, 2]
    assert first.numbers.shape == (1, 4) and first.reference.shape == (1, 8)
    assert first.hidden.shape == first.cell.shape == (1, 1)
    assert second.numbers.shape[0] == second.reference.shape[0] == 0

    def again(*, fresh=False, keep=(), take_up=()):
        policy.answer([(0, request([5], [0], [1], [guest], fresh=fresh, keep=keep, take_up=take_up)),
                       (1, request([9], [1], [1], [guest]))])

    for kwargs, expected in (({"keep": [0]}, (7., 11.)), ({}, (12., 20.)),
                             ({"take_up": [0]}, (7., 29.)), ({"fresh": True}, (0., 38.))):
        again(**kwargs)
        hidden = torch.tensor([[v, 2 * v] for v in expected])
        torch.testing.assert_close(guest_net.inputs.hidden, hidden)
        torch.testing.assert_close(guest_net.inputs.cell, -hidden)


def test_snapshot_prune_defers_locked_file(tmp_path, monkeypatch):
    from training.crforge_rl import train_ppo

    for i in range(10):
        (tmp_path / f"snapshot-{i}.pt").write_bytes(b"x")
    monkeypatch.setattr(train_ppo, "MAX_SNAPSHOTS", 8)

    def locked_unlink(self, *args, **kwargs):
        if self.name == "snapshot-0.pt":
            raise PermissionError("locked")
        return original_unlink(self, *args, **kwargs)

    original_unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", locked_unlink)
    train_ppo._prune_snapshots(tmp_path)  # must not raise
    assert (tmp_path / "snapshot-0.pt").exists()
    assert (tmp_path / "snapshot-1.pt").exists()
    monkeypatch.setattr(Path, "unlink", original_unlink)
    train_ppo._prune_snapshots(tmp_path)
    assert len(train_ppo._snapshot_list(tmp_path)) == 8
    assert not (tmp_path / "snapshot-0.pt").exists()


def test_card_pool_matches_inventory_catalog_and_policy_vocabulary():
    import json

    from cr_agent.policy.firstlight_names import _adapter_names
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle
    from cr_agent.state.tables import load_catalog
    from training.crforge_rl.decks import (
        CARD_POOL_PATH,
        DEFAULT_POOL,
        EVENT_CARD_PREFIXES,
        EVENT_CARDS,
    )
    from training.crforge_rl.duel import ROOT

    inventory = json.loads((ROOT / "runs/crforge/coverage/inventory.json").read_text(encoding="utf-8"))
    catalog = load_catalog(str(ROOT / "configs/cards.yaml"))
    bundle = load_catalog_bundle()
    adapter = _adapter_names(dict(bundle["name_to_vocab"]), catalog)
    vocabulary = {name for name, vocab_id in adapter.items() if vocab_id >= 2}
    formal = set(inventory["sim"]) & set(catalog.cards) & vocabulary
    excluded = {
        name for name in formal
        if name.startswith(EVENT_CARD_PREFIXES) or name in EVENT_CARDS
    }
    data = json.loads(CARD_POOL_PATH.read_text(encoding="utf-8"))
    fault_excluded = set(data.get("excluded_fault", {}))
    assert set(DEFAULT_POOL.names) == formal - excluded - fault_excluded
    assert not (set(DEFAULT_POOL.names) & (excluded | fault_excluded))
    for card in DEFAULT_POOL:
        stats = catalog.cards[card.name]
        assert (card.cost, card.kind, card.champion) == (
            int(stats.cost), stats.kind, bool(stats.is_champion)
        )


def test_random_decks_obey_rules_and_cover_every_formal_card():
    from collections import Counter
    from random import Random

    from training.crforge_rl.decks import DEFAULT_POOL, sample_deck

    rng = Random(20261222)
    counts = Counter()
    seen = Counter()
    for _ in range(5000):
        deck = sample_deck(rng, counts)
        assert len(deck) == 8 and len(set(deck)) == 8
        assert set(deck) <= set(DEFAULT_POOL.names)
        assert DEFAULT_POOL.validate(deck)
        cards = [DEFAULT_POOL.by_name[name] for name in deck]
        spells = [card for card in cards if card.kind == "spell"]
        assert 1 <= len(spells) <= 3
        assert any(card.cost <= 3 for card in spells)
        assert sum(card.kind == "building" for card in cards) <= 2
        assert any(card.win_condition for card in cards)
        assert sum(
            0.5 if card.kind == "spell" else 1.0
            for card in cards if card.air_defense
        ) >= 2.0
        assert 2.6 <= sum(card.cost for card in cards) / 8 <= 4.6
        assert sum(card.champion for card in cards) <= 1
        seen.update(deck)
        counts.update(deck)
    assert set(seen) == set(DEFAULT_POOL.names)
    assert min(seen.values()) >= 60
    # The deterministic sampling is reproducible for the same rng seed.
    assert [sample_deck(Random(9)) for _ in range(1)] == [sample_deck(Random(9))]


def test_training_deck_mix_and_mirror_chance():
    from collections import Counter
    from random import Random

    from training.crforge_rl.decks import (
        DEFAULT_DECK_MIX,
        TRAIN_DECKS,
        USER_DECK,
        sample_matchup,
        sample_training_deck,
    )

    assert DEFAULT_DECK_MIX == pytest.approx((0.2, 0.3, 0.5))
    rng = Random(123)
    counts = Counter()
    kinds = Counter()
    for _ in range(5000):
        deck = sample_training_deck(rng, DEFAULT_DECK_MIX, counts)
        if deck == USER_DECK:
            kinds["user"] += 1
        elif deck in TRAIN_DECKS:
            kinds["train"] += 1
        else:
            kinds["random"] += 1
            counts.update(deck)
    assert 0.18 <= kinds["user"] / 5000 <= 0.22
    assert 0.28 <= kinds["train"] / 5000 <= 0.32
    assert 0.48 <= kinds["random"] / 5000 <= 0.52

    rng = Random(456)
    mirrors = 0
    total = 4000
    for _ in range(total):
        learner, opponent = sample_matchup(rng, (0.0, 0.0, 1.0))
        mirrors += learner == opponent
    assert 0.23 <= mirrors / total <= 0.27


def test_train_deck_mix_settings_and_fault_payload_metrics(tmp_path):
    from training.crforge_rl import train_ppo

    args = train_ppo._parser().parse_args([
        "--actors", "1", "--envs", "1", "--iterations", "0",
        "--deck-mix", "0.1", "0.2", "0.7", "--out", str(tmp_path / "out"),
    ])
    settings = train_ppo._build_settings(args)
    assert settings["deck_mix"] == pytest.approx([0.1, 0.2, 0.7])
    assert train_ppo.DEFAULTS["deck_mix"] == pytest.approx([0.2, 0.3, 0.5])

    payload = {
        "timing": {}, "games": [], "full_counts": {}, "mask_stats": {},
        "rss_bytes": None, "allocated": None, "reserved": None,
        "decisions": 0,
        "fault_decks": [{
            "learner": ["knight", "giant"], "opponent": ["zap", "giant"],
            "seed": 7, "kind": "everlight",
        }],
    }
    agg = train_ppo._aggregate_payloads([payload])
    assert agg["fault_decks"] == payload["fault_decks"]
    assert agg["fault_cards"] == {"giant": 2, "knight": 1, "zap": 1}


def test_evaluation_random_opponent_decks_are_eval_seeded_and_valid():
    from training.crforge_rl import evaluate
    from training.crforge_rl.decks import DEFAULT_POOL

    assert "random" in evaluate.OPPONENTS
    first = evaluate._random_deck_pairs(4, 7)
    second = evaluate._random_deck_pairs(4, 7)
    other = evaluate._random_deck_pairs(4, 8)
    assert first == second
    assert first != other
    assert evaluate.EVAL_DECK_SEED_START >= evaluate.EVAL_SEED_STOP
    assert evaluate.EVAL_DECK_SEED_START > 2**30
    for pair in first:
        assert len(pair) == 2
        for deck in pair:
            assert DEFAULT_POOL.validate(deck)


def test_heat_sharpens_card_and_tile_but_not_when_to_play(everlight):
    from training.crforge_rl.ppo_core import first_step

    net, bundle = everlight
    row = _observations(net, bundle)[0]
    with torch.no_grad(), torch.random.fork_rng():
        plain = first_step(net, row, net.initial_state(1))
        same, cold = (first_step(net, row, net.initial_state(1), action=plain.action, heat=(torch.full((1, 1), heat),) * 2)
                      for heat in (1., .25))
    for name in ("gate", "candidate", "location"):
        torch.testing.assert_close(getattr(same, name), getattr(plain, name))
    torch.testing.assert_close(cold.gate, plain.gate)
    for name in ("candidate", "location"):
        before, after = getattr(plain, name).softmax(-1), getattr(cold, name).softmax(-1)
        torch.testing.assert_close(after, before.pow(4) / before.pow(4).sum(-1, keepdim=True))


def test_card_plays_are_named_and_added_up():
    import numpy as np
    from types import SimpleNamespace
    from training.crforge_rl.rollout import _chosen_card
    from training.crforge_rl.sim_policy import encode_play
    from training.crforge_rl.train_ppo import _aggregate_payloads

    schema = SimpleNamespace(first_ability=2305, field=lambda _obs, name: {"hand_card": [7, 8, 9, 3]}[name])
    names = SimpleNamespace(resolve=lambda card: {9: "cannon"}.get(card))
    seen = [_chosen_card(SimpleNamespace(actions=np.array([[0, action]]), observations=np.zeros((1, 2, 1)), schema=schema), 1, names)
            for action in (encode_play(2, 9, 12), encode_play(3, 0, 0), 2305)]
    assert seen == ["cannon", "#3", "ability"]
    payloads = [_actor_payload(), _actor_payload()]
    payloads[0]["full_counts"] = {"play:cannon": 2., "full": 1}
    payloads[1]["full_counts"] = {"play:cannon": 1., "play:ability": 4.}
    assert _aggregate_payloads(payloads)["card_plays"] == {"ability": 4, "cannon": 3}
