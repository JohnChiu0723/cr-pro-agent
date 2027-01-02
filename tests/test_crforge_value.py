import re

import pytest
import torch

from training.crforge_rl.value import fit_value, iter_shards, load_value, main, save_value


def _games(n):
    games = []
    for i in range(n):
        result = torch.tensor([1., -1.]) * (-1 if i % 2 else 1)
        features = torch.zeros(2, i % 3 + 1, 24)
        features[:, :, 0] = result[:, None]
        features[:, :, 1] = i
        games.append({"game_id": i, "valid": True, "features": features, "result": result})
    return games


def test_fit_holds_out_games_before_normalizing_and_learns_both_seats(tmp_path, capsys):
    games = _games(20)
    # Mark one validation game with an outlier that must not affect train stats.
    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(7)).tolist()
    games[order[0]]["features"][:, :, 1] = 24
    train_rows = torch.cat([games[i]["features"].reshape(-1, 24) for i in order[2:]])
    games.append({"valid": False})
    model = fit_value(games, seed=7, max_epochs=80, patience=8, batch_size=16)
    torch.testing.assert_close(model.feature_mean, train_rows.mean(0))
    torch.testing.assert_close(model.feature_scale[2:], torch.ones(22))
    output = capsys.readouterr().out
    assert "train_games=18 val_games=2" in output
    assert float(re.search(r"val_explained_variance=([-\d.]+)", output)[1]) > 0.8

    rows = games[order[1]]["features"].reshape(-1, 24)
    with torch.inference_mode():
        values = model(rows)
    assert values.shape == (len(rows),)
    assert values[0] * values[-1] < 0

    checkpoint = tmp_path / "value.pt"
    save_value(model, checkpoint)
    loaded = load_value(checkpoint, device="cpu")
    assert not loaded.training
    with torch.inference_mode():
        torch.testing.assert_close(loaded(rows), values)


def test_fit_requires_two_valid_games():
    with pytest.raises(ValueError, match="at least two valid"):
        fit_value([*_games(1), {"valid": False}])


def test_fit_early_stops_and_reports_undefined_ev_for_all_draws(capsys):
    games = _games(3)
    for game in games:
        game["result"].zero_()
    fit_value(games, lr=0., max_epochs=7, patience=2)
    output = capsys.readouterr().out
    assert "early_stop epoch=3 best_epoch=1" in output
    assert "val_explained_variance=nan" in output


def test_finalized_shards_only_in_deterministic_order(tmp_path, monkeypatch):
    dirs = [tmp_path / "a", tmp_path / "b"]
    for directory in dirs:
        directory.mkdir()
    files = [dirs[0] / "worker-0-00002.pt", dirs[0] / "worker-1-00000.pt",
             dirs[1] / "worker-0-00000.pt"]
    for i, path in reversed(list(enumerate(files))):
        torch.save({"index": i}, path)
    (dirs[0] / "worker-0-00000.pt.tmp").write_text("partial")
    (dirs[0] / "other.pt").write_text("not a shard")
    (dirs[0] / "worker-directory.pt").mkdir()

    load = torch.load
    load_calls = []

    def spy(path, **kwargs):
        load_calls.append((path, kwargs))
        return load(path, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    shards = list(iter_shards([*reversed(dirs), dirs[1] / ".." / "a"]))
    assert shards == [(path.resolve(), {"index": i}) for i, path in enumerate(files)]
    assert load_calls == [(path.resolve(), {"map_location": "cpu", "weights_only": True})
                          for path in files]


def test_cli_reads_multiple_data_dirs_and_writes_reloadable_checkpoint(tmp_path, capsys):
    dirs = [tmp_path / name for name in ("first", "second")]
    for directory, games in zip(dirs, (_games(2)[:1], _games(2)[1:]), strict=True):
        directory.mkdir()
        torch.save({"base_games": games}, directory / "worker-0-00000.pt")
    out = tmp_path / "output" / "value.pt"
    main(["--data", *map(str, dirs), "--out", str(out), "--max-epochs", "1"])
    assert "train_games=1 val_games=1" in capsys.readouterr().out
    assert load_value(out)(torch.zeros(2, 24)).shape == (2,)
