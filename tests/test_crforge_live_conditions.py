"""Reaction delay and uneven levels: timing, legality and an end-to-end CPU collection."""

import os
from pathlib import Path
from random import Random
import subprocess
import sys

import pytest

from training.crforge_rl.live_conditions import Conditions, LevelSampler, Reaction, reactions
from training.crforge_rl.sim_policy import WAIT

ROOT = Path(__file__).resolve().parents[1]
OPEN = [True] * 10


class _Fixed(Random):
    """Always draws the same delay."""

    def __init__(self, delay):
        super().__init__(0)
        self.delay = delay

    def choices(self, *_args, **_kwargs):
        return [self.delay]


@pytest.fixture
def local_engine():
    from training.crforge_rl.duel import engine_unavailable_reason

    if reason := engine_unavailable_reason():
        pytest.skip(reason)


@pytest.mark.parametrize("delay", [1, 2, 3])
def test_card_reaches_the_engine_after_the_delay(delay):
    hand = Reaction(_Fixed(delay))
    assert hand(7, OPEN) == WAIT and hand.busy
    for left in range(delay - 1, -1, -1):
        # A new choice while busy is ignored.
        assert hand(3, OPEN) == (WAIT if left else 7)
        assert hand.busy == bool(left)
    assert hand(WAIT, OPEN) == WAIT and not hand.busy


def test_closed_tile_becomes_a_wait():
    hand = Reaction(_Fixed(1))
    hand(7, OPEN)
    assert hand(WAIT, [True] * 7 + [False] * 3) == WAIT
    assert not hand.busy


def test_waiting_consumes_no_randomness_and_forks_are_independent():
    hand = reactions(5)[0]
    before = hand.rng.getstate()
    hand(WAIT, OPEN)
    assert hand.rng.getstate() == before
    hand(4, OPEN)
    fork = hand.fork(1)
    while fork.busy:
        given = fork(WAIT, OPEN)
    assert given == 4 and hand.busy


def test_off_means_nothing():
    off = Conditions()
    assert off.reactions(1) is None
    assert off.levels(None, 1, (), ()) is None


def test_levels_are_legal_and_uneven(local_engine):
    # The engine itself judges legality, in its own process.
    run = subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])['_exercise_levels']()", str(Path(__file__).resolve())],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def _exercise_levels():
    from collections import Counter

    from training.crforge_rl import duel
    from training.crforge_rl.decks import USER_DECK, sample_matchup

    sampler, rng = LevelSampler(duel.TABLES), Random(0)
    always = Conditions(live_levels=1.)
    with duel.open_engine(1) as vector:
        cache, field = duel.DeckRowCache(vector), vector.schema.field
        gaps = Counter()
        for seed in range(400):
            decks = [cache(d) for d in sample_matchup(rng, (.1, .2, .7), Counter())]
            pair = always.levels(sampler, seed, *decks)
            assert pair == always.levels(sampler, seed, *decks)
            gaps[abs(pair[0].tower - pair[1].tower)] += 1
            if seed < 60:
                vector.reset([seed], *decks, setup0=pair[0].setup(), setup1=pair[1].setup())
                assert not vector.dones[0]
        assert set(gaps) == {0, 1, 2} and gaps[0] > gaps[1] > gaps[2]

        # The user's own deck can be played at the account's level: towers 2, cards 2 to 4.
        user = cache(USER_DECK)
        towers = Counter()
        for seed in range(400):
            own, _ = always.levels(sampler, seed, user, user)
            towers[own.tower] += 1
            if own.tower == 2:
                assert set(own.cards) <= {2, 3, 4}
        assert 150 < towers[2] < 250 and max(towers) >= 14
        pair = next(p for s in range(99) if (p := always.levels(sampler, s, user, user))[0].tower == 2)
        vector.reset([1], user, user, setup0=pair[0].setup(), setup1=pair[1].setup())
        # Read from the live client at the same level on 2026-12-22.
        assert field(vector.observations[0, 0], "own_left_max_hp") == 1512
        assert field(vector.observations[0, 0], "own_king_max_hp") == 2568
