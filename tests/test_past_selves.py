import json
import random

import pytest

from training.crforge_rl import train_ppo
from training.crforge_rl.rollout import _opponent_kind


def _snapshots(out, count):
    paths = [out / f"snapshot-{i}.pt" for i in range(count)]
    for path in reversed(paths):
        path.touch()
    return paths


def _tracker(out, *, checkpoint_iteration=None):
    return train_ppo._PastSelves(out, 10, 1234, checkpoint_iteration=checkpoint_iteration)


def _save(tracker, iteration):
    tracker.stage(iteration)
    tracker.publish()


def test_disabled_keeps_legacy_list_and_pruning(tmp_path):
    settings = train_ppo._build_settings(train_ppo._parser().parse_args([]))
    assert "past_selves" not in settings
    paths = _snapshots(tmp_path, 12)
    expected = paths[-train_ppo.MAX_SNAPSHOTS:]
    assert train_ppo._iteration_snapshots(tmp_path, None, 0) == expected
    assert train_ppo._snapshot_list(tmp_path) == expected
    assert not (tmp_path / "past-selves.json").exists()


@pytest.mark.parametrize("rounds,device,message", [
    ("-1", "server", "at least 10"),
    ("9", "server", "at least 10"),
    ("10", "cpu", "needs --actor-device server"),
])
def test_past_selves_rejects_invalid_cli(rounds, device, message, monkeypatch, capsys):
    monkeypatch.setattr(train_ppo, "full_speed", lambda: None)
    with pytest.raises(SystemExit) as exc:
        train_ppo.main(["--past-selves", rounds, "--actor-device", device])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_enabled_keeps_all_and_actor_accepts_singleton(tmp_path):
    args = train_ppo._parser().parse_args(["--past-selves", "10", "--actor-device", "server"])
    assert train_ppo._build_settings(args)["past_selves"] == 10
    paths = _snapshots(tmp_path, 12)
    selected = train_ppo._iteration_snapshots(tmp_path, _tracker(tmp_path), 12)
    assert len(selected) == 1 and selected[0] in paths
    assert _opponent_kind(random.Random(0), (0, 0, 1, 0), selected) == "snapshot"
    assert train_ppo._snapshot_list(tmp_path) == paths


def test_selection_favors_tough_self_with_uniform_exploration(tmp_path):
    easy, hard, unplayed = _snapshots(tmp_path, 3)
    tracker = _tracker(tmp_path)
    tracker.select([easy], 0)
    tracker.finish_round({"snapshot": {"win": 100}})
    tracker.select([hard], 1)
    for _ in range(6):
        tracker.finish_round({})
    tracker.finish_round({"snapshot": {"loss": 100}})

    global_state = random.getstate()
    picks = [tracker._pick([easy, hard, unplayed], i) for i in range(3000)]
    assert random.getstate() == global_state
    assert 0.02 < picks.count(easy) / len(picks) < 0.06
    assert 0.71 < picks.count(hard) / len(picks) < 0.78
    assert 0.18 < picks.count(unplayed) / len(picks) < 0.24


def test_selection_holds_for_ten_completed_rounds(tmp_path):
    first, second = _snapshots(tmp_path, 2)
    tracker = _tracker(tmp_path)
    assert tracker.select([first], 14) == first
    for iteration in range(14, 24):
        assert tracker.select([second, first], iteration) == first
        tracker.finish_round({})
    # A draw from a two-element pool may legitimately pick the same opponent.
    assert tracker.select([second, first], 24) == tracker._pick([second, first], 24)
    assert tracker.rounds_elapsed == 0


def test_counts_snapshot_results_and_credits_first_five_rounds_to_previous(tmp_path):
    first, second = _snapshots(tmp_path, 2)
    tracker = _tracker(tmp_path)
    tracker.select([first], 0)
    assert tracker.summary() == {"name": first.name, "games": 0, "win_rate": 0.5}
    for _ in range(10):
        tracker.finish_round({"snapshot": {"win": 1}, "current": {"loss": 999}})
    tracker.select([second], 10)
    for _ in range(5):
        tracker.finish_round({"snapshot": {"loss": 2, "draw": 1}, "guest": {"win": 999}})
        assert tracker.summary()["games"] == 0
    tracker.finish_round({"snapshot": {"win": 2, "loss": 1, "draw": 1}})
    assert tracker.summary() == {"name": second.name, "games": 4, "win_rate": 3.5 / 6}
    _save(tracker, 15)
    state = json.loads((tmp_path / "past-selves.json").read_text())
    assert state["stats"][first.name] == {"win": 10, "loss": 10, "draw": 5}


def test_resume_keeps_rotation_and_accounting_identical(tmp_path):
    first, second, third = _snapshots(tmp_path, 3)
    uninterrupted = _tracker(tmp_path)
    for i in range(13):
        pool = [first] if i < 10 else [second]
        uninterrupted.select(pool, i)
        uninterrupted.finish_round({"snapshot": {"loss": i}})
    _save(uninterrupted, 12)
    resumed = _tracker(tmp_path, checkpoint_iteration=12)
    for i in range(13, 65):
        pool = [first, second, third]
        assert resumed.select(pool, i) == uninterrupted.select(pool, i)
        results = {"snapshot": {"win": 1, "loss": i % 5, "draw": 1}}
        for tracker in (uninterrupted, resumed):
            tracker.finish_round(results)
        assert resumed.summary() == uninterrupted.summary()
        _save(uninterrupted, i)
        path = tmp_path / "past-selves.json"
        expected = path.read_bytes()
        _save(resumed, i)
        assert path.read_bytes() == expected


def test_missing_snapshot_is_replaced_on_resume(tmp_path):
    first, second = _snapshots(tmp_path, 2)
    tracker = _tracker(tmp_path)
    assert tracker.select([first], 0) == first
    tracker.finish_round({})
    _save(tracker, 1)
    first.unlink()
    resumed = _tracker(tmp_path, checkpoint_iteration=1)
    assert train_ppo._iteration_snapshots(tmp_path, resumed, 2) == [second]
    second.unlink()
    assert train_ppo._iteration_snapshots(tmp_path, resumed, 3) == []
    assert resumed.summary() == {"name": None, "games": 0, "win_rate": None}


@pytest.mark.parametrize("checkpoint_iteration,expected_games", [(1, 1), (2, 3)])
def test_resume_only_recovers_staged_state_if_checkpoint_was_written(
        tmp_path, checkpoint_iteration, expected_games):
    first, = _snapshots(tmp_path, 1)
    tracker = _tracker(tmp_path)
    tracker.select([first], 1)
    tracker.finish_round({"snapshot": {"win": 1}})
    _save(tracker, 1)
    tracker.finish_round({"snapshot": {"loss": 2}})
    tracker.stage(2)
    resumed = _tracker(tmp_path, checkpoint_iteration=checkpoint_iteration)
    assert resumed.summary()["games"] == expected_games
    assert resumed.rounds_elapsed == checkpoint_iteration


def test_snapshot_from_uncheckpointed_round_is_not_in_pool(tmp_path):
    _, orphan = _snapshots(tmp_path, 2)
    (tmp_path / "snapshot-0.pt").unlink()
    assert train_ppo._iteration_snapshots(tmp_path, _tracker(tmp_path), 1) == []
    assert train_ppo._iteration_snapshots(tmp_path, _tracker(tmp_path), 2) == [orphan]


def test_old_battles_fade(tmp_path):
    first, = _snapshots(tmp_path, 1)
    tracker = _tracker(tmp_path)
    tracker.select([first], 0)
    tracker.finish_round({"snapshot": {"loss": 2000}})
    assert tracker.summary()["games"] == train_ppo.PAST_SELF_MEMORY
    for _ in range(20):
        tracker.finish_round({"snapshot": {"win": 20}})
    assert tracker.summary()["win_rate"] > .8


def test_a_file_in_use_does_not_end_training(tmp_path, monkeypatch, capsys):
    tracker = _tracker(tmp_path)
    tracker.select(_snapshots(tmp_path, 1), 0)
    monkeypatch.setattr(train_ppo.time, "sleep", lambda _: None)
    monkeypatch.setattr(train_ppo.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError()))
    _save(tracker, 0)
    assert "in use" in capsys.readouterr().err
