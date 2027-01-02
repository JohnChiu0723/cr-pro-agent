"""Small CPU-only checks for the lookahead distillation path."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_q_uses_valid_repeats_and_terminal_result_at_mark():
    from training.crforge_rl.distill import score_options

    state = {
        "option_mask": torch.tensor([True, True, True, False]),
        "valid": torch.tensor([[True, True, False], [True, True, True],
                               [False, False, False], [True, True, True]]),
        "end_step": torch.tensor([[2, -1, 1], [4, 7, -1], [1, 1, 1], [1, 1, 1]]),
        "result": torch.tensor([[1., torch.nan, 100.], [-1., 1., torch.nan],
                                [100., 100., 100.], [100., 100., 100.]]),
        "mark_features": torch.full((4, 3, 2, 24), torch.nan),
    }
    state["mark_features"][0, 1, 1] = .2
    state["mark_features"][1, 1, 1] = .4
    state["mark_features"][1, 2, 1] = -.6

    def value(x):
        assert not torch.is_grad_enabled()
        assert torch.isfinite(x).all()
        return x[:, 0]

    actual, = score_options([state], (2, 4), value, mark=4, device=torch.device("cpu"))
    torch.testing.assert_close(actual, torch.tensor([.6, -.4, torch.nan, torch.nan]),
                               equal_nan=True)
    with pytest.raises(ValueError, match="mark"):
        score_options([state], (2, 4), value, mark=3, device=torch.device("cpu"))


def test_linear_objective_probability_gradient():
    from training.crforge_rl.distill import option_objective

    logits = torch.tensor([[0., 0., 50.], [1., -2., 0.]], requires_grad=True)
    q = torch.tensor([[1., -1., torch.nan], [-.5, 1., .5]])
    before, objective = option_objective(logits, q)
    (-objective.mean()).backward()
    after, _ = option_objective(logits.detach() - logits.grad, q)
    assert after[0, 0] > before[0, 0]
    assert after[0, 1] < before[0, 1]
    assert before[0, 2] == after[0, 2] == logits.grad[0, 2] == 0
    torch.testing.assert_close(objective[1], (before[1] * (q[1] - q[1].mean())).sum())


def test_split_groups_shards_by_source_and_game_id(tmp_path):
    from training.crforge_rl.distill import split_games

    examples = [SimpleNamespace(game=(tmp_path / source, 0)) for source in ("a", "a", "b")]
    train, holdout = split_games(examples, .1, 3)
    assert len(train) + len(holdout) == 3
    assert len({e.game for e in train} & {e.game for e in holdout}) == 0
    assert sorted((len(train), len(holdout))) == [1, 2]


def test_metrics_game_clustered_se(tmp_path, monkeypatch):
    from training.crforge_rl import distill

    games = [(tmp_path, i) for i in range(2)]
    examples = [SimpleNamespace(game=games[i], improvement=x)
                for i, x in [(0, 1.), (1, 5.), (0, 1.), (0, 1.)]]

    def evaluate(_net, _reference, chunk, **_kwargs):
        improvement = torch.tensor([ex.improvement for ex in chunk])
        zero = torch.zeros_like(improvement)
        return distill.BatchResult(zero, improvement, zero, zero)

    monkeypatch.setattr(distill, "evaluate_batch", evaluate)
    monkeypatch.setattr(distill, "REPLAY_CHUNK", 2)
    kwargs = {"device": torch.device("cpu"), "train_gate": False}
    both = distill._metrics(None, None, examples, **kwargs)
    assert both["improvement_mean"] == pytest.approx(2.)  # state-weighted, not game-weighted
    assert both["improvement_se"] == pytest.approx(1.5)
    one = distill._metrics(None, None, [ex for ex in examples if ex.game == games[0]], **kwargs)
    assert one["states"] == 3 and one["games"] == 1 and one["improvement_se"] is None


@pytest.fixture
def cpu_models():
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        weights = Path(__file__).resolve().parents[1] / "models/firstlight/everlight.pt"
        bundle = load_catalog_bundle()
        net = load_firstlight_model(weights, bundle=bundle, device="cpu")
        yield net, bundle, weights
    finally:
        torch.set_num_threads(previous)


def test_real_heads_update_kl_freeze_and_export(tmp_path, cpu_models, monkeypatch):
    from cr_agent.policy.firstlight_v4.build import load_firstlight_model
    from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState
    from training.crforge_rl import distill
    from training.crforge_rl.lookahead import _obs_dict
    from training.crforge_rl.ppo_core import first_distribution
    from training.crforge_rl.sim_policy import BatchedFirstLight
    from training.crforge_rl.value import ValueNet, iter_shards, save_value

    net, bundle, weights = cpu_models
    device = torch.device("cpu")
    adapter = BatchedFirstLight(net, bundle)._new_seat().adapter
    game = GameState(elapsed_s=15., phase=1, own_elixir=8.,
                     opponent_elixir=ElixirInterval(4., 4.),
                     opponent_cycle=CycleState((), (), None, (), 8, {}, (), ()),
                     hand=(CardSlot(0, "giant", 5, True), CardSlot(1, "knight", 3, True),
                           CardSlot(2, None, 0, False), CardSlot(3, None, 0, False)))
    adapter.note_time(game)
    obs = adapter.encode(game)[0]
    initial = net.initial_state(1)
    with torch.no_grad():
        ctx = net(obs, initial, validate=False)
        draft = first_distribution(net, obs, ctx, action=torch.tensor([[1, 0, 0]]))
        c = int(draft.candidate.argmax())
        choice = first_distribution(net, obs, ctx, action=torch.tensor([[1, c, 0]]))
        assert choice.grid.item()
        a, b = choice.location[0].topk(2).indices.tolist()

    record = {"obs": _obs_dict(obs), "initial": _obs_dict(initial),
              "action": torch.tensor([[1, c, a], [0, 0, 0], [1, c, b]]),
              "option_mask": torch.ones(3, dtype=torch.bool),
              "valid": torch.ones(3, 1, dtype=torch.bool),
              "result": torch.tensor([[-1.], [1.], [torch.nan]]),
              "end_step": torch.tensor([[1], [1], [-1]]),
              "mark_features": torch.full((3, 1, 1, 24), torch.nan)}
    record["mark_features"][2] = 0
    source = tmp_path / "source"
    other = tmp_path / "other"
    for directory in (source, other):
        directory.mkdir()
    for directory, name in ((source, "worker-0-00000.pt"), (source, "worker-0-00001.pt"),
                            (other, "worker-0-00000.pt")):
        torch.save({"marks": [1], "states": [dict(record, game_id=0)]}, directory / name)
    value = ValueNet()
    with torch.no_grad():
        value.net[-1].weight.zero_()
        value.net[-1].bias.fill_(1.)
    value_path = tmp_path / "value.pt"
    save_value(value, value_path)
    data = [source, other]
    examples = distill.make_examples(iter_shards(data), value, mark=None, device=device, train_gate=False)
    assert sorted(str(ex.game[0]) for ex in examples) == sorted(map(str, (source, source, other)))
    assert examples[0].actions.tolist() == [[1, c, a], [1, c, b]]
    with_gate = distill.make_examples(iter_shards(data), value, mark=None, device=device, train_gate=True)
    assert with_gate[0].actions.tolist() == record["action"].tolist()
    frozen_reference = load_firstlight_model(weights, bundle=bundle, device=device)
    parameters = distill.configure_heads(net)
    assert all(p.requires_grad is False for p in net.gate_head.parameters())
    assert parameters
    orig_encode = net.encode_observation
    calls = []

    def encode_once(batch, **kwargs):
        assert not net.training and not torch.is_grad_enabled()
        calls.append(batch.match_scalars.shape[0])
        return orig_encode(batch, **kwargs)

    monkeypatch.setattr(net, "encode_observation", encode_once)
    own = distill.evaluate_batch(net, frozen_reference, examples, device=device, train_gate=False)
    assert calls == [3]
    assert torch.equal(own.kl, torch.zeros(3))
    assert torch.equal(own.improvement, torch.zeros(3))
    own_gate = distill.evaluate_batch(net, frozen_reference, with_gate, device=device, train_gate=True)
    assert torch.equal(own_gate.kl, torch.zeros(3))
    assert torch.equal(own_gate.improvement, torch.zeros(3))

    out = tmp_path / "policy.pt"
    assert distill.main(["--weights", str(weights), "--data", *map(str, data),
                         "--value", str(value_path), "--out", str(out), "--mark", "1",
                         "--epochs", "2", "--device", "cpu"]) == 0
    updated = load_firstlight_model(out, bundle=bundle, device=device)
    before = dict(frozen_reference.named_parameters())
    changed = []
    for name, p in updated.named_parameters():
        if not p.detach().contiguous().reshape(-1).view(torch.uint8).equal(
                before[name].detach().contiguous().reshape(-1).view(torch.uint8)):
            assert dict(net.named_parameters())[name].requires_grad, name
            changed.append(name)
    assert changed
    report = json.loads(out.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    best = report["epochs"][report["best_epoch"] - 1]
    assert best["holdout"]["improvement_mean"] == max(
        e["holdout"]["improvement_mean"] for e in report["epochs"])
    assert best["holdout"]["improvement_mean"] > 0
    with torch.no_grad():
        reloaded = distill.evaluate_batch(updated, frozen_reference, examples, device=device, train_gate=False)
        forced = torch.tensor([[1, c, b]])
        now = first_distribution(updated, obs, ctx, action=forced)
        ref = first_distribution(frozen_reference, obs, ctx, action=forced)
        expected_kl = (now.candidate.exp() * (now.candidate - ref.candidate)).sum()
        expected_kl += now.candidate[0, c].exp() * (
            now.location.exp() * (now.location - ref.location)).sum()
    assert reloaded.kl[0] > 0
    torch.testing.assert_close(reloaded.kl[0], expected_kl)
    assert reloaded.improvement[0].item() == pytest.approx(best["holdout"]["improvement_mean"])


def test_refuses_output_in_models(capsys):
    from training.crforge_rl.distill import main

    models = Path(__file__).resolve().parents[1] / "models"
    with pytest.raises(SystemExit, match="2"):
        main(["--weights", "unused.pt", "--data", "unused", "--value", "unused.pt",
              "--out", str(models / "distill-test.pt")])
    assert "models/" in capsys.readouterr().err
