import json
from pathlib import Path

import pytest

from training.crforge_rl import human_demo


@pytest.mark.parametrize(
    "command, flags",
    [
        ("train", ("--streams", "--replay-chunk")),
        ("score", ("--streams",)),
    ],
)
def test_parallel_options_are_visible_in_cli_help(command, flags, capsys):
    with pytest.raises(SystemExit) as exit_info:
        human_demo.main([command, "--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert all(flag in help_text for flag in flags)


@pytest.mark.parametrize("flag", ("--streams", "--replay-chunk"))
def test_train_cli_rejects_zero_parallel_width(flag, capsys):
    args = ["train", "--data", "train", "--valid", "valid", "--base", "base", "--out", "out"]
    with pytest.raises(SystemExit) as exit_info:
        human_demo.main([*args, flag, "0"])
    assert exit_info.value.code == 2
    assert "must be a positive integer" in capsys.readouterr().err


def test_score_cli_batches_real_compressed_shards_without_changing_metrics(tmp_path, monkeypatch):
    import torch

    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
    from cr_agent.policy.firstlight_v4.tensors import concatenate_padded_tensor_records
    from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState, UnitState
    from training.crforge_rl.human_demo_convert import _save_shard
    from training.crforge_rl.ppo_core import export_policy
    from training.crforge_rl.rollout import trim_padding
    from training.crforge_rl.sim_policy import BatchedFirstLight

    policy = Path(__file__).resolve().parents[1] / "models/firstlight/everlight.pt"
    bundle = load_catalog_bundle()
    net = load_firstlight_model(policy, bundle=bundle, device="cpu")
    alternate_policy = tmp_path / "alternate.pt"
    with torch.no_grad():
        net.gate_head[-1].bias[1].add_(.75)
        export_policy(net, alternate_policy)
    games = []
    for game_i, lengths in enumerate(((2, 2), (3, 2))):
        adapter = BatchedFirstLight(net, bundle)._new_seat().adapter
        segments, pos = [], 0
        for length in lengths:
            rows, actions, starts, cards = [], [], [], []
            for _ in range(length):
                current = GameState(
                    elapsed_s=147. + game_i * 4. + pos * .25, phase=2,
                    own_elixir=5. + game_i + pos * .125, opponent_elixir=ElixirInterval(3., 4.),
                    opponent_cycle=CycleState((), (), None, (), 8, {}, (), ()),
                    hand=(CardSlot(0, "hog_rider", 4, True), CardSlot(1, "knight", 3, True),
                          CardSlot(2, None, 0, False), CardSlot(3, None, 0, False)),
                    units=(
                        UnitState("valkyrie", "troop", "ally", 9., 11., .90, track_id=1),
                        UnitState("musketeer", "troop", "enemy", 6., 21., .70, track_id=2),
                    ) if game_i else (),
                )
                adapter.note_time(current)
                obs = trim_padding(adapter.encode(current)[0])
                play = pos == game_i
                cell = int(obs.candidates.placement[0, 0].flatten().nonzero()[0, 0])
                if play:
                    adapter.remember_action(bundle["name_to_vocab"]["hog_rider"], 0, cell)
                else:
                    adapter.remember_wait()
                rows.append(obs)
                actions.append([1, 0, cell] if play else [0, 0, 0])
                starts.append(pos == 0)
                cards.append("hog_rider" if play else None)
                pos += 1
            segments.append(dict(obs=concatenate_padded_tensor_records(tuple(rows)),
                                 action=torch.tensor(actions), valid=torch.ones(length, dtype=torch.bool),
                                 start=torch.tensor(starts), cards=cards,
                                 late_lead=torch.full((length,), game_i == 0, dtype=torch.bool),
                                 late_tied=torch.full((length,), game_i == 1, dtype=torch.bool)))
        games.append(dict(match_id=str(game_i), split="held", segments=segments))
    assert [g["segments"][0]["obs"].groups.mask.shape[1] for g in games] == [1, 2]
    data = tmp_path / "dataset"
    data.mkdir()
    _save_shard(data / "part-a.pt", games[:1])
    _save_shard(data / "part-b.pt", games[1:])
    (data / "summary.json").write_text(json.dumps(dict(split="held", shards=["part-a.pt", "part-b.pt"])),
                                      encoding="utf-8")
    model_type = type(net)
    original_encode = model_type.encode_observation
    batch_sizes = []

    def observed_encode(self, obs, **kw):
        batch_sizes.append(obs.batch_size)
        return original_encode(self, obs, **kw)

    monkeypatch.setattr(model_type, "encode_observation", observed_encode)
    reports, max_batches = [], []
    for streams in (1, 2):
        out = tmp_path / f"score-{streams}.json"
        batch_sizes.clear()
        assert human_demo.main(["score", "--data", str(data), "--policies", str(policy), str(alternate_policy),
                                "--device", "cpu", "--out", str(out), "--streams", str(streams)]) == 0
        reports.append(json.loads(out.read_text(encoding="utf-8")))
        max_batches.append(max(batch_sizes))

    assert max_batches[1] > max_batches[0]
    assert [report["hog_plays"] for report in reports] == [2, 2]
    assert [report["hog_eligible_steps"] for report in reports] == [9, 9]
    assert abs(reports[0]["policies"][1]["nll"]["delta"]) > 1e-3
    for serial, parallel in zip(*(report["policies"] for report in reports), strict=True):
        assert serial["valid_steps"] == parallel["valid_steps"] == 9
        for metric in ("nll", "card_accuracy", "near_mass", "hog_auc"):
            for statistic in ("value", "ci95", "delta", "delta_ci95"):
                assert parallel[metric][statistic] == pytest.approx(
                    serial[metric][statistic], abs=1e-3, rel=0,
                )
        for cohort, valid_steps in (("late_lead", 4), ("late_tied", 5)):
            assert parallel[cohort]["valid_steps"] == serial[cohort]["valid_steps"] == valid_steps
            assert parallel[cohort]["plays"] == serial[cohort]["plays"] == 1
            assert parallel[cohort]["actual_play_rate"]["value"] == pytest.approx(1 / valid_steps)
            for metric in ("actual_play_rate", "model_play_probability", "model_to_actual_ratio"):
                for statistic in ("value", "ci95", "delta", "delta_ci95"):
                    assert parallel[cohort][metric][statistic] == pytest.approx(
                        serial[cohort][metric][statistic], abs=1e-3, rel=0,
                    )
