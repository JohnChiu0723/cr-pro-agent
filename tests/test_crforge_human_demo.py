"""Learning-path checks independent of the replay converter and simulator."""

import json
from copy import deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
from cr_agent.policy.firstlight_v4.tensors import RecurrentPolicyStateV4, concatenate_padded_tensor_records
from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState
from training.crforge_rl import human_demo_learning as demo
from training.crforge_rl.human_demo_streams import GameStreams, ShuffledGames
from training.crforge_rl.ppo_core import first_step
from training.crforge_rl.sim_policy import BatchedFirstLight


@pytest.fixture(scope="module")
def replay_fixture():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bundle = load_catalog_bundle()
        net = load_firstlight_model("models/firstlight/everlight.pt", bundle=bundle, device="cpu")
        state = GameState(elapsed_s=15., phase=1, own_elixir=8.,
                          opponent_elixir=ElixirInterval(4., 4.),
                          opponent_cycle=CycleState((), (), None, (), 8, {}, (), ()),
                          hand=(CardSlot(0, "hog_rider", 4, True), CardSlot(1, "knight", 3, True),
                                CardSlot(2, None, 0, False), CardSlot(3, None, 0, False)))
        adapter = BatchedFirstLight(net, bundle)._new_seat().adapter
        rows = []
        for t in range(5):
            current = replace(state, elapsed_s=15. + t * .25, own_elixir=8. + t / 8)
            adapter.note_time(current)
            rows.append(adapter.encode(current)[0])
        with torch.no_grad():
            choice = torch.tensor([[1, 0, 0]])
            step = first_step(net, rows[0], net.initial_state(1), action=choice)
            best_cell = int(step.location.argmax(1)[0])
        action = torch.tensor([[0, 0, 0], [1, 0, best_cell], [0, 0, 0], [1, 0, best_cell], [0, 0, 0]])
        packed = concatenate_padded_tensor_records(tuple(rows))
        segment = dict(obs=packed, action=action, start=torch.tensor([True, False, False, False, False]),
                       valid=torch.tensor([True, True, False, True, True]),
                       cards=[None, "hog_rider", None, "hog_rider", None])
        yield net, rows, segment
    finally:
        torch.set_num_threads(threads)


def test_demo_packed_and_stepwise_logp_with_carried_memory(replay_fixture):
    net, rows, segment = replay_fixture
    device = torch.device("cpu")
    with torch.no_grad():
        state = net.initial_state(1)
        logp = []
        for t, row in enumerate(rows):
            step = first_step(net, row, state, action=segment["action"][t:t + 1],
                              episode_start=segment["start"][t:t + 1])
            logp.append(step.log_prob[0])
            state = step.state

        first = demo._slice_segment(segment, 0, 3)
        second = demo._slice_segment(segment, 3, 5)
        _, _, packed_a, memory = demo._replay(net, first, net.initial_state(1), device)
        _, _, packed_b, next_memory = demo._replay(net, second, memory, device)
        torch.testing.assert_close(torch.cat((packed_a.log_prob, packed_b.log_prob)), torch.stack(logp),
                                   atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(next_memory.hidden, state.hidden, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(next_memory.cell, state.cell, atol=2e-5, rtol=1e-5)


def test_demo_one_update_lowers_same_batch_nll(replay_fixture):
    source, _, segment = replay_fixture
    bundle = load_catalog_bundle()
    net = load_firstlight_model("models/firstlight/everlight.pt", bundle=bundle, device="cpu")
    net.load_state_dict(source.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-5, eps=demo.ADAM_EPS)
    device = torch.device("cpu")
    state = net.initial_state(1)
    before, count, (next_memory,) = demo._update(net, optimizer, [segment], [state], device, 8)
    assert count == 4
    assert not next_memory.hidden.requires_grad and not next_memory.cell.requires_grad
    with torch.no_grad():
        net.refresh_rollout_static_memory()
        _, valid, after, _ = demo._replay(net, segment, state, device)
    assert -after.log_prob[valid].mean().item() < before / count


def test_demo_detects_actual_ppo_mask_sentinel_and_ignores_invalid_labels(replay_fixture):
    net, _, segment = replay_fixture
    segment = demo._slice_segment(segment, 0, 1)
    bad_candidate = int((~segment["obs"].candidates.mask[0]).nonzero()[0].item())
    segment.update(action=torch.tensor([[1, bad_candidate, 0]]))
    with torch.no_grad():
        _, valid, step, _ = demo._replay(net, segment, net.initial_state(1), torch.device("cpu"))
        assert step.candidate[0, bad_candidate] == torch.finfo(step.log_prob.dtype).min
        with pytest.raises(ValueError, match="masked or non-finite"):
            demo._nll(step, valid)
        # An invalid ability/observation can carry sentinel indices and must not index the heads.
        segment.update(action=torch.full((1, 3), -1), valid=torch.tensor([False]))
        _, valid, step, _ = demo._replay(net, segment, net.initial_state(1), torch.device("cpu"))
        assert demo._nll(step, valid)[1] == 0


def test_demo_older_card_feature_width_preserves_shared_prefix(replay_fixture):
    _, _, segment = replay_fixture
    obs = segment["obs"]
    old = demo._compatible_obs(obs, SimpleNamespace(card_runtime_feature_dim=16))
    new = demo._compatible_obs(old, SimpleNamespace(card_runtime_feature_dim=21))
    for stack in ("own_cards", "opponent_cards"):
        reference = getattr(obs, stack).runtime_features
        adapted = getattr(new, stack).runtime_features
        torch.testing.assert_close(adapted[..., :16], reference[..., :16])
        assert torch.count_nonzero(adapted[..., 16:]).item() == 0


def test_demo_grid_mass_does_not_wrap_across_row_boundary():
    cells = torch.zeros(1, 18 * 32)
    cells[0, [0, 1, 18, 19, 17, 35, 36]] = torch.tensor([.1, .11, .12, .13, .2, .2, .14])
    got = demo._near_mass(cells, torch.tensor([0]), 18)
    torch.testing.assert_close(got, torch.tensor([.46]))


def test_demo_hog_probability_sums_candidates_and_respects_availability():
    gate = torch.tensor([.25, .5, .1])
    candidate = torch.tensor([[.2, .3, .5], [.2, 0., .8], [1., 0., 0.]])
    vocab = torch.tensor([[9, 9, 5], [5, 9, 5], [9, 5, 0]])
    legal = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=torch.bool)
    mass, available = demo._hog_probability(gate, candidate, vocab, legal, 9)
    torch.testing.assert_close(mass, torch.tensor([.125, 0., 0.]))
    assert available.tolist() == [True, False, False]


def test_demo_auc_ties_and_paired_match_bootstrap():
    auc = demo._Auc(np.array([.5, .5, .7, .4]), np.array([True, False, True, False]),
                    np.array([0, 0, 1, 1]))
    assert auc(np.array([1, 1])) == .875
    assert auc(np.array([2, 0])) == .5
    assert auc(np.array([0, 2])) == 1.

    # Two seats from the same match must appear/disappear as one cluster.
    reports = {}
    for match, loss in (("same-match", 0.), ("same-match", 4.), ("other-match", 2.)):
        cluster = reports.setdefault(match, demo._Match(2))
        cluster.add(0, (loss, .5, .3), (1, 1, 1), np.array([.2, .8]), np.array([False, True]), 0)
        cluster.add(1, (loss + 1, .5, .3), (1, 1, 1), np.array([.2, .8]), np.array([False, True]), 0)
    result = demo._bootstrap(list(reports.values()), replicas=100)
    assert result[0]["nll"]["ci95"] == [2., 2.]
    assert result[1]["nll"]["delta_ci95"] == [1., 1.]
    assert result[1]["hog_auc"]["delta_ci95"] == [0., 0.]


def test_demo_scoring_uses_valid_rows_and_clusters_both_seats(monkeypatch, replay_fixture):
    net, _, segment = replay_fixture
    monkeypatch.setattr(demo, "_games", lambda *_: iter([
        dict(match_id="same", segments=[segment]), dict(match_id="same", segments=[segment]),
    ]))
    hog = load_catalog_bundle()["name_to_vocab"]["hog_rider"]
    matches, sizes = demo._score(None, "valid", [net, net], torch.device("cpu"), hog)
    assert len(matches) == 1
    assert sizes == (2, 8, 4)
    assert matches[0].counts.tolist() == [[8, 4, 4], [8, 4, 4]]
    assert matches[0].impossible.tolist() == [0, 0]
    metrics = demo._bootstrap(matches, replicas=3)
    assert all(metrics[1][name]["delta"] == 0. for name in demo.METRICS)
    for cohort in ("late_lead", "late_tied"):
        assert metrics[0][cohort]["valid_steps"] == metrics[0][cohort]["plays"] == 0
        for name in ("actual_play_rate", "model_play_probability", "model_to_actual_ratio"):
            assert metrics[0][cohort][name] == dict(value=None, ci95=None, delta=None, delta_ci95=None)


def test_demo_late_score_and_validation_exclude_invalid_padding_and_legacy(monkeypatch, replay_fixture):
    net, _, source = replay_fixture
    segment = source | dict(
        action=source["action"].clone(),
        cards=[None] * 5,  # The replay's valid action gate, not the card name, is ground truth.
        late_lead=torch.tensor([False, True, True, False, True]),
        late_tied=torch.tensor([True, False, False, True, False]),
    )
    segment["action"][2] = segment["action"][1]  # Tagged but invalid.
    short = demo._slice_segment(segment, 0, 1)
    assert short["late_lead"].tolist() == [False]
    assert short["late_tied"].tolist() == [True]
    split = [demo._slice_segment(segment, 0, 3), demo._slice_segment(segment, 3, 5)]
    games = [
        dict(match_id="same", segments=split),
        dict(match_id="same", segments=[short]),
        dict(match_id="legacy", segments=[source]),
    ]
    monkeypatch.setattr(demo, "_games", lambda *_: iter(games))
    device = torch.device("cpu")
    hog = load_catalog_bundle()["name_to_vocab"]["hog_rider"]
    with torch.no_grad():
        _, _, step, _ = demo._replay(net, segment, net.initial_state(1), device)
    p = step.gate[:, 1].exp().tolist()
    matches, _ = demo._score(None, "valid", [net], device, hog, streams=3)
    metrics, = demo._bootstrap(matches, replicas=30)
    late_lead = (p[1] + p[4]) / 2
    late_tied = (p[0] * 2 + p[3]) / 3
    for cohort, count, expected in (("late_lead", 2, late_lead), ("late_tied", 3, late_tied)):
        stats = metrics[cohort]
        assert stats["valid_steps"] == count
        assert stats["plays"] == 1
        assert stats["actual_play_rate"]["value"] == pytest.approx(1 / count)
        assert stats["model_play_probability"]["value"] == pytest.approx(expected, abs=1e-5)
        assert stats["model_to_actual_ratio"]["value"] == pytest.approx(expected * count, abs=3e-5)
    for streams in (1, 3):
        nll, count, late = demo._validation(net, None, device, streams)
        assert nll > 0 and count == 9
        assert late == pytest.approx(dict(valid_late_lead_model_play_probability=late_lead,
                                          valid_late_tied_model_play_probability=late_tied), abs=1e-5)


def test_demo_late_bootstrap_is_paired_by_match_and_handles_zero_plays():
    a, b = demo._Match(2), demo._Match(2)
    # Match A has 2/3 of the steps; no cohort plays at all in tied.
    a.late[:] = [[[2, 1, .4], [1, 0, .2]], [[2, 1, .6], [1, 0, .3]]]
    b.late[:] = [[[1, 1, .6], [0, 0, 0]], [[1, 1, .7], [0, 0, 0]]]
    base, new = demo._bootstrap([a, b], replicas=100)
    lead = base["late_lead"]
    assert lead["actual_play_rate"]["value"] == pytest.approx(2 / 3)
    assert lead["actual_play_rate"]["ci95"] == [.5, 1.]
    assert lead["model_to_actual_ratio"]["value"] == .5
    assert lead["model_to_actual_ratio"]["ci95"] == [.4, .6]
    assert new["late_lead"]["model_play_probability"]["delta_ci95"] == pytest.approx([.1, .1])
    assert new["late_lead"]["model_to_actual_ratio"]["delta_ci95"] == pytest.approx([.1, .2])
    tied = base["late_tied"]
    assert tied["actual_play_rate"]["ci95"] == [0., 0.]
    assert tied["model_play_probability"]["ci95"] == [.2, .2]
    assert tied["model_to_actual_ratio"] == dict(value=None, ci95=None, delta=None, delta_ci95=None)


def test_demo_chunk_gradient_uses_global_valid_count(monkeypatch, replay_fixture):
    source, _, segment = replay_fixture
    full, chunked = deepcopy(source), deepcopy(source)
    # Three chunks with unequal valid counts, including a fully invalid real row.
    invalid = demo._slice_segment(segment, 2, 3)
    invalid.update(action=torch.full((1, 3), -1))
    parts = [segment, demo._slice_segment(segment, 0, 1), invalid]
    device = torch.device("cpu")
    grad_modes = []
    replay = demo._replay_batch

    def track_grad_mode(*args):
        grad_modes.append(torch.is_grad_enabled())
        return replay(*args)

    monkeypatch.setattr(demo, "_replay_batch", track_grad_mode)

    def update(net, chunk):
        optimizer = torch.optim.SGD(net.parameters(), lr=1e-3)
        return demo._update(net, optimizer, parts, [net.initial_state(1) for _ in parts], device, chunk)

    full_loss, full_count, full_memory = update(full, 32)
    loss, count, memory = update(chunked, 1)
    assert grad_modes == [True, True, True, False]
    assert count == full_count == 5
    assert loss == pytest.approx(full_loss, abs=2e-5)
    for (name, a), (_, b) in zip(full.named_parameters(), chunked.named_parameters(), strict=True):
        if a.grad is None or b.grad is None:
            assert a.grad is b.grad is None, name
        else:
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6, msg=name)
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-6, msg=name)
    for a, b in zip(full_memory, memory, strict=True):
        torch.testing.assert_close(a.hidden, b.hidden, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(a.cell, b.cell, atol=2e-5, rtol=1e-5)
    assert torch.count_nonzero(memory[-1].hidden)


def test_demo_parallel_validation_and_score_match_serial(monkeypatch, replay_fixture):
    net, _, segment = replay_fixture
    part = lambda first, last: demo._slice_segment(segment, first, last)
    games = [
        dict(match_id="a", segments=[part(0, 1)]),
        dict(match_id="b", segments=[part(0, 3), part(3, 5)]),
        dict(match_id="c", segments=[part(0, 4)]),
        dict(match_id="a", segments=[part(0, 2), part(2, 4), part(4, 5)]),
    ]
    monkeypatch.setattr(demo, "_games", lambda *_: iter(games))
    device = torch.device("cpu")
    hog = load_catalog_bundle()["name_to_vocab"]["hog_rider"]
    serial_nll, serial_count = demo._valid_nll(net, None, device, 1)
    batch_nll, batch_count = demo._valid_nll(net, None, device, 3)
    assert serial_count == batch_count == 12
    assert batch_nll == pytest.approx(serial_nll, abs=1e-3)
    serial_matches, serial_sizes = demo._score(None, "valid", [net], device, hog, 1)
    batch_matches, batch_sizes = demo._score(None, "valid", [net], device, hog, 3)
    assert serial_sizes == batch_sizes
    for a, b in zip(serial_matches, batch_matches, strict=True):
        np.testing.assert_array_equal(a.counts, b.counts)
        np.testing.assert_array_equal(a.impossible, b.impossible)
    serial_scores, = demo._bootstrap(serial_matches, replicas=20)
    batch_scores, = demo._bootstrap(batch_matches, replicas=20)
    for metric in demo.METRICS:
        for key in ("value", "ci95", "delta", "delta_ci95"):
            assert batch_scores[metric][key] == pytest.approx(serial_scores[metric][key], abs=1e-3)


def test_demo_stream_positions_split_refill_and_shuffle_window():
    reads = []
    shards = [f"s{i}" for i in range(11)]

    def games(shard):
        reads.append(shard)
        for i in range(3):
            yield dict(match_id=(shard, i), segments=[dict(action=[0, 0]), dict(action=[0])])

    order = ShuffledGames(shards, games, 0, 1)
    slots = GameStreams(order, 2)

    def describe(parts):
        return [(p.slot, p.match_id, p.first, p.last, p.reset) for p in parts]

    first = describe(slots.take(3))
    a, b = first[0][1], first[1][1]
    assert first == [(0, a, 0, 2, True), (1, b, 0, 1, True)]
    assert len(reads) == len(set(reads)) == 8
    resumed = GameStreams(ShuffledGames(shards, games, 0, 1, order.position), 2, slots.positions())
    next_batch = describe(slots.take())
    assert next_batch == [(0, a, 0, 1, False), (1, b, 1, 2, False)]
    assert describe(resumed.take()) == next_batch
    refilled = describe(slots.take())
    assert refilled[0][0] == 0 and refilled[0][1] not in (a, b) and refilled[0][-1]
    assert refilled[1] == (1, b, 0, 1, False)
    assert describe(resumed.take()) == refilled
    while batch := slots.take():
        assert describe(resumed.take()) == describe(batch)
    assert not resumed.take()

    def ordering(seed, epoch):
        return [ref for ref, _ in ShuffledGames(shards, games, seed, epoch)]

    ordered = ordering(0, 1)
    assert len(ordered) == len(set(ordered)) == 33
    assert len({shard for shard, _ in ordered[:24]}) == 8
    assert ordered == ordering(0, 1)
    assert ordered != ordering(0, 2)
    assert ordered != ordering(1, 1)


@pytest.fixture
def tiny_trainer(monkeypatch):
    @dataclass
    class Config:
        name: str = "tiny-resume-test"

    class Net(torch.nn.Module):
        config, play_adapter = Config(), None

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.))

        def initial_state(self, n):
            return RecurrentPolicyStateV4(torch.zeros(n, 1), torch.zeros(n, 1))

    monkeypatch.setattr(demo, "load_firstlight_model", lambda *_, **__: Net())


@pytest.mark.parametrize("changed_input", ["data_identity", "valid_identity", "base_identity"])
def test_demo_resume_recovers_memory_and_rejects_changed_inputs(
    monkeypatch, tmp_path, replay_fixture, tiny_trainer, changed_input,
):
    _, _, segment = replay_fixture
    monkeypatch.setattr(demo, "_games", lambda *_: iter([dict(match_id=1, segments=[segment])]))
    monkeypatch.setattr(demo, "_valid_nll", lambda net, *_: (10. - float(net.weight.detach()), 5))
    visited = []

    def update(net, optimizer, parts, memories, device, chunk):
        part, = parts
        memory, = memories
        length = len(part["action"])
        visited.append((length, memory.hidden.item()))
        with torch.no_grad():
            net.weight.add_(length)
        return .1 * length, length, [replace(memory, hidden=memory.hidden + length)]

    monkeypatch.setattr(demo, "_update", update)
    out = tmp_path / "resume"
    data, valid = tmp_path / "train", tmp_path / "valid"
    for folder in (data, valid):
        folder.mkdir()
        (folder / "shard.pt").write_bytes(b"fake shard")
    train_manifest = dict(split="train", steps=5, shards=["shard.pt"])
    valid_manifest = dict(split="valid", steps=5)  # Old fixture without a shard list.
    (data / "summary.json").write_text(json.dumps(train_manifest), encoding="utf-8")
    (valid / "summary.json").write_text(json.dumps(valid_manifest), encoding="utf-8")
    base = tmp_path / "base.pt"
    base.write_bytes(b"fake base")
    args = SimpleNamespace(data=data, valid=valid, base=base, out=out, limit_steps=None,
                           device="cpu", lr=1e-5, epochs=1)
    export = demo.export_policy

    def interrupt_after_first_quarter(net, path):
        if net.weight == 2:
            raise KeyboardInterrupt
        export(net, path)

    monkeypatch.setattr(demo, "export_policy", interrupt_after_first_quarter)
    with pytest.raises(KeyboardInterrupt):
        demo.train(args)
    assert visited == [(2, 0.)]
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 1
    # Refreshing timing-only conversion telemetry must not invalidate the resume.
    (data / "summary.json").write_text(json.dumps(train_manifest | {"elapsed_seconds": 99.}), encoding="utf-8")
    (valid / "summary.json").write_text(json.dumps(valid_manifest | {"steps_per_worker_second": 17.}),
                                       encoding="utf-8")
    monkeypatch.setattr(demo, "export_policy", export)
    assert demo.train(args) == 0
    assert visited == [(2, 0.), (1, 2.), (1, 3.), (1, 4.)]
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == [0, 2, 3, 4, 5]
    assert all(row["valid_late_lead_model_play_probability"] is None
               and row["valid_late_tied_model_play_probability"] is None for row in metrics)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert best["model_state_dict"]["weight"].item() == 5.

    altered = {"data_identity": data / "shard.pt", "valid_identity": valid / "shard.pt",
               "base_identity": base}[changed_input]
    altered.write_bytes(b"replacement at the same path")
    monkeypatch.setattr(demo, "load_firstlight_model", lambda *_, **__: pytest.fail("loaded model on mismatch"))
    with pytest.raises(ValueError, match=changed_input):
        demo.train(args)


def test_demo_early_stop_persists_after_three_stale_quarters(
    monkeypatch, tmp_path, replay_fixture, tiny_trainer,
):
    _, _, segment = replay_fixture
    segment = segment | {"valid": torch.ones_like(segment["valid"])}
    data, valid, out = (tmp_path / name for name in ("data", "valid", "out"))
    base = tmp_path / "base.pt"
    base.touch()
    for path, split in ((data, "train"), (valid, "valid")):
        path.mkdir()
        (path / "shard.pt").touch()
        (path / "summary.json").write_text(json.dumps(dict(split=split, steps=5, shards=["shard.pt"])))
    monkeypatch.setattr(demo, "_games", lambda *_: iter([dict(match_id=1, segments=[segment])]))
    validations = []

    def valid_nll(net, path, device, streams, late):
        validations.append(float(net.weight.detach()))
        late[:] = [[2, 1, .5], [1, 0, .75]]
        return 1., 5  # Ties are non-improvements, even though every update changes weights.

    monkeypatch.setattr(demo, "_valid_nll", valid_nll)

    def replay(net, segments, memories, device):
        part, = segments
        logp = (net.weight - 1.).expand(len(part["action"]))
        return None, part["valid"], SimpleNamespace(log_prob=logp), memories

    monkeypatch.setattr(demo, "_replay_batch", replay)
    args = SimpleNamespace(data=data, valid=valid, base=base, out=out, limit_steps=None,
                           device="cpu", lr=.01, epochs=3, streams=2, replay_chunk=1)
    assert demo.train(args) == 0
    latest, best, metrics = (out / name for name in ("latest.pt", "best.pt", "metrics.jsonl"))
    saved = torch.load(latest, weights_only=True)
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert len(validations) == 4
    assert [row["step"] for row in rows] == [0, 2, 3, 4]
    assert [row["valid_late_lead_model_play_probability"] for row in rows] == [.25] * 4
    assert [row["valid_late_tied_model_play_probability"] for row in rows] == [.75] * 4
    assert [row["stale"] for row in rows[1:]] == [1, 2, 3]
    assert all(not row["improved"] for row in rows[1:])
    assert saved["optimizer"]["state"][0]["step"].item() == saved["updates"] == 3
    assert (saved["epoch"], saved["cursor"], saved["stale"]) == (0, 4, 3)
    assert saved["model_state_dict"]["weight"].item() > 0
    assert torch.load(best, weights_only=True)["model_state_dict"]["weight"].item() == 0.
    contents = [p.read_bytes() for p in (latest, best, metrics)]
    assert demo.train(args) == 0
    assert len(validations) == 4
    assert [p.read_bytes() for p in (latest, best, metrics)] == contents


def test_demo_parallel_midgame_resume_is_exact(monkeypatch, tmp_path, replay_fixture):
    @dataclass
    class Config:
        name: str = "multi-stream-resume"

    class Net(torch.nn.Module):
        config, play_adapter = Config(), None

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.))

        def initial_state(self, n):
            return RecurrentPolicyStateV4(torch.zeros(n, 1), torch.zeros(n, 1))

    _, _, segment = replay_fixture
    data, valid = tmp_path / "data", tmp_path / "valid"
    data.mkdir()
    valid.mkdir()
    base = tmp_path / "base.pt"
    base.touch()
    names = [f"shard-{i}.pt" for i in range(10)]
    by_shard = {}
    for i, name in enumerate(names):
        (data / name).touch()
        games = []
        for j in range(2):
            game_id = 1 + i * 2 + j
            part1 = demo._slice_segment(segment, 0, 1 + game_id % 5)
            part2 = demo._slice_segment(segment, 2, 5)
            parts = [part1, part2]
            for k, part in enumerate(parts):
                action = part["action"].clone()
                action[:, 0] = game_id * 10 + k * 5 + torch.arange(len(action))
                part["action"] = action
            games.append(dict(match_id=game_id, segments=parts))
        by_shard[name] = games
    (data / "summary.json").write_text(json.dumps(dict(split="train", steps=100, shards=names)))
    (valid / "summary.json").write_text(json.dumps(dict(split="valid", steps=1, shards=[])))

    monkeypatch.setattr(demo, "load_firstlight_model", lambda *_, **__: Net())
    monkeypatch.setattr(demo, "_games", lambda path, _: iter(by_shard[path.name]))
    monkeypatch.setattr(demo, "_valid_nll", lambda net, *_: (10. - float(net.weight.detach()), 1))
    replayed = []

    def replay(net, segments, memories, device):
        values, masks, final = [], [], []
        for part, memory in zip(segments, memories, strict=True):
            ids = part["action"][:, 0]
            replayed.append((ids.tolist(), memory.hidden.item(), memory.cell.item()))
            hidden = memory.hidden + ids.float().cumsum(0).view(-1, 1)
            cell = memory.cell + hidden.cumsum(0) * .25 + net.weight
            values.append((net.weight - 1.) * (1. + cell.flatten() / 5000.))
            masks.append(part["valid"])
            final.append(RecurrentPolicyStateV4(hidden[-1:].detach(), cell[-1:].detach()))
        return None, torch.cat(masks), SimpleNamespace(log_prob=torch.cat(values)), final

    monkeypatch.setattr(demo, "_replay_batch", replay)
    args = SimpleNamespace(data=data, valid=valid, base=base, out=tmp_path / "uninterrupted",
                           limit_steps=35, device="cpu", lr=.01, epochs=2, streams=3, replay_chunk=2)
    assert demo.train(args) == 0
    expected = replayed[:]
    replayed.clear()
    resumed = SimpleNamespace(**(vars(args) | dict(out=tmp_path / "resumed")))
    export = demo.export_policy
    exports = 0

    def interrupt(net, path):
        nonlocal exports
        exports += 1
        if exports == 2:
            raise KeyboardInterrupt
        return export(net, path)

    monkeypatch.setattr(demo, "export_policy", interrupt)
    with pytest.raises(KeyboardInterrupt):
        demo.train(resumed)
    quarter = torch.load(resumed.out / "latest.pt", weights_only=True)
    assert quarter["cursor"] == 9
    assert sum(state is not None for state in quarter["stream_state"]["memories"]) >= 2
    monkeypatch.setattr(demo, "export_policy", export)
    assert demo.train(resumed) == 0
    assert replayed == expected  # visits AND carried hidden/cell at every chunk
    assert sum(len(ids) for ids, _, _ in replayed) == 2 * 35

    reference = torch.load(args.out / "latest.pt", weights_only=True)
    actual = torch.load(resumed.out / "latest.pt", weights_only=True)
    for key in ("model_state_dict", "optimizer", "torch_rng"):
        torch.testing.assert_close(actual[key], reference[key], atol=0, rtol=0)
    assert (actual["epoch"], actual["cursor"], actual["stream_state"]) == (2, 0, None)
    assert [row["step"] for row in actual["history"]] == [0, 9, 18, 27, 35, 9, 18, 27, 35]
    for a, b in zip(actual["history"], reference["history"], strict=True):
        rate = a.pop("steps_per_second")
        b.pop("steps_per_second")
        assert a == b
        assert a["cuda_peak_allocated_bytes"] is None
        if a["stage"] == "train":
            assert rate > 0 and a["weight_delta_l2"] > 0 and a["interval_updates"] > 0
