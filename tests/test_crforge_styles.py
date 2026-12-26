"""Opponent styles: parsing, sampling, and an end-to-end CPU collection."""

import os
from pathlib import Path
from random import Random
import subprocess
import sys

import pytest
import torch

from training.crforge_rl.ppo_core import FirstStep
from training.crforge_rl.styles import ELIXIR, PUSHES, REMAINING, SCRIPTED, SELF, draw, parse_mix, restyle

ROOT = Path(__file__).resolve().parents[1]
FLOOR = torch.finfo(torch.float32).min
CELLS = 18 * 32


def _step(rows, *, play=0.5, spell=False, grid=True, legal=True):
    location = torch.zeros(rows, CELLS)
    if not spell:
        location[:, 15 * 18:] = FLOOR
    gate = torch.tensor([[1 - play, play]]).log().repeat(rows, 1)
    action = torch.tensor([[1, 2, 9]]).repeat(rows, 1)
    return FirstStep(action, torch.zeros(rows), gate, torch.zeros(rows, 4), location.log_softmax(-1),
                     torch.full((rows,), grid), torch.full((rows,), legal), torch.zeros(rows), None)


def _scalars(rows, elixir):
    scalars = torch.zeros(rows, ELIXIR + 4)
    scalars[:, ELIXIR] = elixir / 10
    return scalars


def _play(step, name, elixir=5):
    rows = len(step.action)
    return restyle(step, _scalars(rows, elixir), [name] * rows).action


def test_parse_mix():
    assert parse_mix([]) == {}
    assert parse_mix(["self=4", "rush"]) == {"self": 4.0, "rush": 1.0}
    with pytest.raises(ValueError):
        parse_mix(["past=0"])
    for bad in (["nope=1"], ["rush=1", "rush=2"], ["rush=x"], ["rush=-1"], ["rush=0"], ["rush=inf"]):
        with pytest.raises(ValueError):
            parse_mix(bad)


def test_plain_self_play_consumes_no_randomness():
    rng = Random(3)
    before = rng.getstate()
    assert draw(rng, {}) == SELF
    assert rng.getstate() == before


def test_self_and_scripted_rows_are_untouched():
    step = _step(4)
    assert restyle(step, _scalars(4, 5), [SELF, SCRIPTED, SELF, SCRIPTED]) is step


def test_only_named_rows_change_and_input_is_not_mutated():
    torch.manual_seed(0)
    step = _step(400)
    names = [SELF, "turtle"] * 200
    action = restyle(step, _scalars(400, 5), names).action
    assert (action[::2] == step.action[::2]).all()
    assert (action[1::2] != step.action[1::2]).any()
    assert (step.action == torch.tensor([1, 2, 9])).all()
    assert (action[:, 1] == 2).all()


def test_styles_differ_in_tempo_and_depth():
    torch.manual_seed(0)
    step = _step(4000, play=0.3)
    rush, turtle = _play(step, "rush"), _play(step, "turtle")
    assert rush[:, 0].float().mean() > 0.55
    assert turtle[:, 0].float().mean() < 0.25
    rows = lambda action: (action[:, 2] // 18).float()
    assert rows(rush).mean() > 10 and rows(turtle).mean() < 4
    assert rows(rush).max() < 15  # never an illegal tile


def test_push_opens_at_one_bridge_and_then_plays_like_the_policy():
    torch.manual_seed(0)
    assert {draw(Random(i), {"push": 1.0}) for i in range(20)} == set(PUSHES)
    step = _step(4000, play=0.3)

    def at(seconds, name="push_left"):
        scalars = _scalars(4000, 9)
        scalars[:, REMAINING] = 1 - seconds / 300
        return restyle(step, scalars, [name] * 4000).action

    assert not at(5)[:, 0].any()
    early = at(12)
    assert 0.05 < early[:, 0].float().mean() < 0.11
    assert set((early[:, 2] // 18).tolist()) == {14} and set((early[:, 2] % 18).tolist()) == {2, 3, 4}
    assert set((at(12, "push_right")[:, 2] % 18).tolist()) == {13, 14, 15}
    assert (at(40) == step.action).all()


def test_saver_holds_until_enough_elixir():
    torch.manual_seed(0)
    step = _step(1000, play=0.3)
    assert not _play(step, "saver", elixir=7.9)[:, 0].any()
    assert _play(step, "saver", elixir=8)[:, 0].float().mean() > 0.4


def test_spells_gridless_cards_and_illegal_rows():
    torch.manual_seed(0)
    assert (_play(_step(200, spell=True), "rush")[:, 2] == 9).all()
    assert (_play(_step(200, grid=False), "rush")[:, 2] == 9).all()
    assert not _play(_step(200, legal=False), "rush")[:, 0].any()


def test_value_rows_skip_the_styled_seat():
    from training.crforge_rl.value import FEATURE_DIM, _rows

    game = {"features": torch.stack([torch.zeros(3, FEATURE_DIM), torch.ones(3, FEATURE_DIM)]),
            "result": torch.tensor([-1.0, 1.0]), "seat": 1}
    assert len(_rows([game | {"opponent_style": "self"}])[1]) == 6
    x, y = _rows([game | {"opponent_style": "rush"}])
    assert (x == 1).all() and y.tolist() == [1.0] * 3


@pytest.mark.parametrize("style", ["rush", "scripted", "past"])
def test_collector_records_the_style(tmp_path, style):
    from training.crforge_rl.duel import engine_unavailable_reason

    reason = engine_unavailable_reason()
    if reason:
        pytest.skip(reason)
    weights = ROOT / "models/firstlight/everlight.pt"
    if not weights.is_file():
        pytest.skip("local Everlight model is missing")
    out = tmp_path / "data"
    run = subprocess.run(
        [sys.executable, "-m", "training.crforge_rl.lookahead", "--weights", str(weights),
         "--out", str(out), "--workers", "1", "--states", "2", "--device", "cpu", "--envs", "2",
         "--horizon", "6", "--marks", "6", "--branch-prob", "1", "--options", "3", "--repeats", "1",
         "--seed", "5", "--minutes", "3", "--opponent-mix", f"{style}=1",
         "--past-weights", str(weights)],
        cwd=ROOT, capture_output=True, text=True, timeout=220,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert run.returncode == 0, run.stdout + run.stderr
    shards = [torch.load(p, weights_only=True) for p in out.glob("*.pt")]
    states = [s for shard in shards for s in shard["states"]]
    assert len(states) == 2
    assert {s["opponent_style"] for s in states} == {style}
    assert {g["opponent_style"] for shard in shards for g in shard["base_games"]} == {style}
