"""Accepted learner plays use the pre-step gauge and completed-game scope."""

from dataclasses import dataclass
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training.crforge_rl import rollout
from training.crforge_rl.live_conditions import Reaction


@dataclass(frozen=True)
class Tick:
    elixir: int  # Raw simulator units, before this step.
    chosen: int = 0
    delivered: int = 0
    accepted: bool = False
    done: bool = False


class Vector:
    schema = SimpleNamespace(
        field=lambda obs, name: obs[{"elixir": 0, "enemy_play_count": 1}[name]],
        scales={"elixir_scale": 10_000},
        winner_draw=-1,
    )
    max_elixir = 10
    learner = 1

    def __init__(self, episodes):
        self.episodes = iter(episodes)
        self.actions = np.zeros((1, 2), dtype=int)
        self.masks = np.ones((1, 2, 2), dtype=bool)
        self.observations = np.zeros((1, 2, 2), dtype=int)
        self.dones = [False]
        self.failure = None

    def reset(self, *_args, **_kwargs):
        self.script, self.break_with = next(self.episodes)
        self.cursor = 0
        self.dones[0], self.failure = False, None
        self.observations.fill(0)
        self.observations[0, self.learner, 0] = self.tick.elixir

    @property
    def tick(self):
        return self.script[self.cursor]

    def fork_from(self, source, *_args, **_kwargs):
        self.cursor, self.script = source.cursor, source.script
        self.observations[:] = source.observations
        self.dones[0], self.failure, self.break_with = False, None, None

    def info(self, _index):
        return {"fault": self.failure == "fault", "truncated": self.failure == "truncated",
                "winner": self.learner}

    def step(self):
        tick = self.tick
        assert self.actions[0, self.learner] == tick.delivered
        self.observations[0, 1 - self.learner, 1] += tick.accepted
        self.observations[0, self.learner, 1] += 1  # Opponent accepted plays must not contribute.
        self.dones[0] = tick.done
        if tick.done:
            self.failure = self.break_with
        self.cursor += 1
        self.observations[0, self.learner, 0] = (
            self.tick.elixir if self.cursor < len(self.script) else 1000
        )


@pytest.fixture
def setup_rollout(monkeypatch):
    monkeypatch.setattr(rollout, "CleanFeatures", lambda _vector: lambda *_: (torch.zeros(1), 0.))
    monkeypatch.setattr(rollout.Match, "encode", lambda *_: None)
    monkeypatch.setattr(rollout.Match, "_minds", lambda *_: {})
    net = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]), initial_state=lambda _: None)

    def infer(_net, _device, rows, **_kwargs):
        n = len(rows)
        return SimpleNamespace(action=torch.zeros(n, 3, dtype=torch.long), log_prob=torch.zeros(n),
                               gate=torch.zeros(n, 2), entropy=torch.zeros(n), candidate=torch.zeros(n, 1))

    def commands(rows, _step, _stats):
        for m, side, _ in rows:
            m.vector.actions[0, side] = m.vector.tick.chosen if side == m.seat else 1
        return [True] * len(rows), [True] * len(rows)

    def new_game(m, kind, snapshot, seed, _rng, settings, _deck_counts, _extras):
        pair = [Reaction(Random(seed + side), delays=((1, 1.),)) for side in range(2)]
        m.reset(kind, snapshot, m.vector.learner, seed, (), (), settings,
                reactions=pair if settings.get("test_reactions") else None)

    monkeypatch.setattr(rollout, "_infer", infer)
    monkeypatch.setattr(rollout, "_commands", commands)
    monkeypatch.setattr(rollout, "_new_game", new_game)
    monkeypatch.setattr(rollout, "_opponent_kind", lambda *_: "current")

    def build(episodes, **overrides):
        wrapper = SimpleNamespace(net=net, _new_seat=lambda: None)
        match = rollout.Match(Vector(episodes), None, wrapper, deck_cache=lambda _: [])

        def run(quota, iteration=0):
            settings = dict(actors=1, envs=1, decisions_per_actor=quota, league=(), seed=1, bf16=False,
                            sequence_length=16, gamma=.99, draw_reward=0., vision_noise=False) | overrides
            return rollout.collect([match], None, [], settings, {"current": net}, (None, []), Random(1),
                                   0, iteration, SimpleNamespace(poll=lambda: False), False)[0]

        return match, run

    return build


def assert_elixir(payload, total, plays):
    assert isinstance(payload["elixir_at_play_sum"], float)
    assert isinstance(payload["elixir_at_play_count"], int)
    assert payload["elixir_at_play_sum"] == pytest.approx(total)
    assert payload["elixir_at_play_count"] == plays == sum(game[2] for game in payload["games"])


@pytest.mark.parametrize("failure", ["fault", "truncated"])
def test_completed_plays_sample_before_cost_even_when_no_new_choice(setup_rollout, failure):
    episodes = [
        ([Tick(50_000, chosen=1),
          Tick(54_000, delivered=1),  # Reaction delivered on a busy tick, not yet accepted.
          Tick(62_500, accepted=True),  # Engine executes the queued play on WAIT.
          Tick(32_500, chosen=1),
          Tick(36_000, delivered=1),  # This request is never accepted.
          Tick(40_000, done=True)], None),
        ([Tick(90_000, accepted=True, done=True)], failure),
        ([Tick(77_500, accepted=True), Tick(45_000, accepted=True, done=True)], None),
    ]
    _match, run = setup_rollout(episodes, test_reactions=True)
    first = run(6)  # One completed game, one broken game, and one only partly collected.
    assert len(first["games"]) == 1
    assert_elixir(first, 6.25, 1)
    second = run(1, iteration=1)
    assert len(second["games"]) == 1
    assert_elixir(second, 7.75 + 4.5, 2)


def test_kept_fork_includes_prefix_but_not_failed_sibling(setup_rollout, monkeypatch):
    match, run = setup_rollout(
        [([Tick(51_000, accepted=True), Tick(86_000, accepted=True, done=True)], "truncated")],
        late_lead=(1., 0.),
    )
    match.store = Vector([])
    monkeypatch.setattr(rollout.Match, "leads_late", lambda m: m.vector.cursor == 1)
    payload = run(3)
    assert len(payload["games"]) == 1
    assert payload["games"][0][:2] == ("late_lead", "win")
    assert_elixir(payload, 5.1 + 8.6, 2)


def test_no_accepted_plays_returns_typed_zeroes(setup_rollout):
    _match, run = setup_rollout([([Tick(50_000, done=True)], None)])
    assert_elixir(run(1), 0., 0)
