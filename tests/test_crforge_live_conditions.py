"""Reaction delay and uneven levels: timing, legality and an end-to-end CPU collection."""

from dataclasses import replace
import os
from pathlib import Path
from random import Random
import subprocess
import sys

import pytest

from training.crforge_rl.live_conditions import DELAYS, Conditions, LevelSampler, Reaction, reactions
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


def test_delay_mix_replaces_the_default():
    slow = Conditions(live_delay=True, delay_mix=(0., 0., 1.))
    assert Conditions(live_delay=True).delays == DELAYS and slow.delays[-1][0] == 3
    hand = slow.reactions(5)[0]
    hand(4, OPEN)
    assert [hand(WAIT, OPEN) for _ in range(3)] == [WAIT, WAIT, 4]
    assert slow.flags == ["--live-delay", "--delay-mix", 0., 0., 1.]


def test_slow_look_skips_some_decisions_after_waiting():
    slow = Conditions(live_delay=True, slow_look=.28)
    hand, looks = slow.reactions(5)[0], 0
    for _ in range(4000):
        looks += not hand.busy
        assert hand(WAIT, OPEN) == WAIT
    assert 4000 / looks == pytest.approx(1.28, abs=.02)
    while hand.busy:
        hand(WAIT, OPEN)
    hand(4, OPEN)
    assert hand.busy and slow.flags == ["--live-delay", "--slow-look", .28]


def test_units_linger_after_they_are_gone():
    from cr_agent.state.schemas import UnitState
    from training.crforge_rl.vision_noise import NoiseConfig, VisionNoise

    def unit(track, hp=None, x=5.):
        return UnitState(name="giant", category="unit", side="enemy", x=x, y=5., hp_ratio=hp, track_id=track)

    noise = VisionNoise(1, replace(NoiseConfig.disabled(), unit_ghost_s=1.))
    noise._units((unit(1), unit(2, hp=.1)), 0.)
    noise._units((unit(1, x=6.), unit(2, hp=.1)), .25)
    for elapsed in (.5, 1., 1.25):  # the nearly dead one goes at once
        assert [(u.track_id, u.x) for u in noise._units((), elapsed)] == [(1, 6.)]
    assert noise._units((), 1.5) == ()


def test_only_the_named_own_cards_are_hard_to_see():
    from cr_agent.state.schemas import UnitState
    from training.crforge_rl.vision_noise import NoiseConfig, VisionNoise

    units = tuple(UnitState(name=name, category="unit", side=side, x=5., y=5., hp_ratio=1., track_id=i)
                  for i, (name, side) in enumerate([("valkyrie", "ally"), ("valkyrie", "enemy"), ("giant", "ally")] * 300))
    noise = VisionNoise(4, replace(NoiseConfig.disabled(), own_unseen=(("valkyrie", .2, 2.),)))

    def seen(elapsed):
        found = [(u.name, u.side) for u in noise._units(units, elapsed)]
        assert found.count(("valkyrie", "enemy")) == found.count(("giant", "ally")) == 300
        return found.count(("valkyrie", "ally"))

    assert seen(0.) == 0
    assert 125 <= seen(2.) <= 180  # 63% of the 240 that are seen at all
    assert 220 <= seen(60.) <= 260
    assert VisionNoise(4, NoiseConfig.disabled())._units(units, 0.) == units


def test_lasting_errors_stay_with_the_unit():
    from cr_agent.state.schemas import UnitState
    from training.crforge_rl.vision_noise import NoiseConfig, VisionNoise

    units = tuple(UnitState(name="giant", category="unit", side="enemy", x=5., y=5., hp_ratio=1., track_id=i)
                  for i in range(400))
    config = replace(NoiseConfig.disabled(), unit_lost_prob=.1, unit_mistaken_prob=.2)
    noise = VisionNoise(3, config)
    first, second = ({u.track_id: u.name for u in noise._units(units, 0.)} for _ in range(2))
    assert first == second
    assert 20 <= 400 - len(first) <= 60
    assert 50 <= sum(name != "giant" for name in first.values()) <= 110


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


def test_evaluation_seats_look_away_and_pairs_share_their_conditions():
    from types import SimpleNamespace

    import numpy as np

    from training.crforge_rl.duel import _GameSpec
    from training.crforge_rl.evaluate import _ActorView, _DuelVector

    given, seen = [], []
    schema = SimpleNamespace(scales={"elixir_scale": 1}, field=lambda *_: 0, wait=0, first_ability=9)
    vector = SimpleNamespace(
        schema=schema, max_elixir=10, dones=[False, False], observations=np.zeros((2, 2, 1)),
        masks=np.ones((2, 2, 10), bool), actions=np.zeros((2, 2), int), reset=lambda *_, **__: None,
    )
    vector.step = lambda: given.append(vector.actions.copy())
    policy = SimpleNamespace(act=lambda requests, ticks: seen.append(set(requests)) or dict.fromkeys(requests, 5))
    specs = [_GameSpec(leg, 77, 1) for leg in range(2)]
    duel = _DuelVector(vector, specs, [((), ())] * 2, Conditions(live_delay=True))
    view = _ActorView(policy, specs, 0, None, duel.busy)
    duel.reset([77, 77], None, None)
    for _ in range(12):
        actions = view.act({key: (None, None) for key in range(4)}, ticks=dict.fromkeys(range(4), 0))
        busy = {key for key in range(4) if duel.busy(key)}
        assert seen[-1] == set(range(4)) - busy and all(actions[key] == WAIT for key in busy)
        vector.actions[:] = [[actions[0], actions[1]], [actions[2], actions[3]]]
        duel.step()
    given = np.array(given)
    assert (given[:, 0] == given[:, 1]).all()  # Both games of the pair.
    assert not given[0].any() and (given == 5).any()


def test_collection_under_live_conditions(local_engine, tmp_path):
    import torch

    weights = ROOT / "models/firstlight/everlight.pt"
    if not weights.is_file():
        pytest.skip("local Everlight model is missing")
    out = tmp_path / "data"
    run = subprocess.run(
        [sys.executable, "-m", "training.crforge_rl.lookahead", "--weights", str(weights),
         "--out", str(out), "--workers", "1", "--states", "2", "--device", "cpu", "--envs", "2",
         "--horizon", "6", "--marks", "6", "--branch-prob", "1", "--options", "3", "--repeats", "1",
         "--seed", "16", "--minutes", "3", "--deck-mix", "1", "0", "0", "--live-delay", "--live-levels", "1"],
        cwd=ROOT, capture_output=True, text=True, timeout=220,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert run.returncode == 0, run.stdout + run.stderr
    shards = [torch.load(p, weights_only=True) for p in out.glob("*.pt")]
    assert all(s["conditions"] == {"live_delay": True, "live_levels": 1.0, "delay_mix": (), "live_decks": 0.0,
                                "slow_look": 0.0} for s in shards)
    states = [s for shard in shards for s in shard["states"]]
    assert len(states) == 2
    for record in states + [g for shard in shards for g in shard["base_games"]]:
        assert [len(cards) for _, cards in record["levels"]] == [8, 8]
    for state in states:
        assert state["valid"][state["option_mask"]].any()
        assert state["executed"][0] == state["source_actions"][state["seat"]] != WAIT


def test_account_levels_and_opponent_cards():
    from training.crforge_rl.decks import ACCOUNT_DECK, ACCOUNT_KING, ACCOUNT_LEVELS, ACCOUNT_TOWER, sample_opponent_deck

    sampler = LevelSampler.__new__(LevelSampler)
    sampler.lowest = {"Common": 1, "Epic": 6}
    rng, shifts = Random(1), set()
    for _ in range(200):
        own, other = sampler.sample_account(rng, ACCOUNT_LEVELS, ["Common"] * 7 + ["Epic"], tower=ACCOUNT_TOWER,
                                            king=ACCOUNT_KING)
        shift = own.tower - ACCOUNT_TOWER
        shifts.add(shift)
        assert own.cards == tuple(level + shift for level in ACCOUNT_LEVELS)
        assert own.king == ACCOUNT_KING + shift and 1 <= other.tower - own.tower <= 3 and other.cards[7] >= 6
    assert shifts == {0, 1, 2}
    assert sample_opponent_deck(rng, ACCOUNT_DECK, (1, 0, 0)) == ACCOUNT_DECK
    assert sample_opponent_deck(rng, ACCOUNT_DECK, (0, 0, 1)) != ACCOUNT_DECK


def test_live_decks_repeat_the_cards_and_level_lead_of_live_opponents():
    from training.crforge_rl.decks import ACCOUNT_DECK, ACCOUNT_LEVELS, LIVE_CARDS, LIVE_MATCHES, LivePool
    from training.crforge_rl.live_conditions import LIVE_GAPS, LevelSampler

    rng, pool = Random(5), LivePool(LIVE_CARDS)
    decks = [pool.sample(rng) for _ in range(2000)]
    assert all(len(set(deck)) == 8 for deck in decks)
    for card in ("mini_pekka", "bomber", "musketeer", "zap"):
        assert abs(sum(card in deck for deck in decks) / 2000 - LIVE_CARDS[card] / LIVE_MATCHES) < .05
    assert "zap" not in LivePool({"mini_pekka", "minions"}).shares

    sampler = LevelSampler.__new__(LevelSampler)
    sampler.lowest = dict.fromkeys(ACCOUNT_DECK, 1)
    draw = lambda gaps: [b.tower - a.tower for a, b in (sampler.sample_account(
        Random(i), ACCOUNT_LEVELS, ACCOUNT_DECK, tower=2, king=4, **gaps) for i in range(400))]
    assert set(draw({})) == {1, 2, 3} and set(draw({"gaps": LIVE_GAPS})) == {2, 3, 4}


@pytest.mark.parametrize("where", ["cpu", "server", "anchor"])
def test_ppo_collection_with_the_account_deck(local_engine, tmp_path, monkeypatch, where):
    """Every stream gets its quota, and the rewards of delayed plays add up to the change in potential."""
    import torch

    from training.crforge_rl import ppo_core, train_ppo

    base = ROOT / "models/firstlight/everlight.pt"
    if not base.is_file():
        pytest.skip("local Everlight model is missing")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    anchored, where = where == "anchor", "cpu" if where == "cpu" else "server"
    args = train_ppo._parser().parse_args(
        ["--base", str(base), "--out", str(tmp_path), "--actors", "2", "--envs", "2", "--actor-device", where,
         "--no-bf16", "--decisions-per-actor", "320", "--no-vision-noise", "--league", "0.4", "0.3", "0.3", "0",
         "--gamma", "1", "--account-deck", "--live-delay", "--live-levels", "1",
         "--critic", "units" if where == "server" else "plain", *(["--anchor", str(base), "--explore", "2", "3", "--opponent-styles", "rush=1", "push=1", "--see-levels", "--live-decks", "1",
            "--delay-mix", "0.1", "0.6", "0.3"] if anchored else [])])
    settings = train_ppo._build_settings(args)
    bundle, device = train_ppo.load_catalog_bundle(), torch.device("cpu")
    net = train_ppo.load_firstlight_model(base, bundle=bundle, device=device)
    weights = tmp_path / "current.pt"
    torch.save({name: value.clone() for name, value in net.state_dict().items()}, weights)
    actors = train_ppo._spawn_actors(settings, tmp_path)
    try:
        train_ppo._wait_ready(actors, 120)
        snapshot = tmp_path / "snapshot-1.pt"
        torch.save({"model_state_dict": torch.load(weights, weights_only=True)}, snapshot)
        server = train_ppo._policy_server(net, settings, bundle, device) if where == "server" else None
        if anchored:  # Another opponent must not change what the learner is held to.
            with torch.no_grad():
                for weight in server.reference.parameters():
                    weight.mul_(.9)
        if server:
            server.start_iteration(3, [str(snapshot)])
        for actor in actors:
            actor.conn.send((3, str(weights), [str(snapshot)], True))
        artifact = (server.serve(actors, 200) if server else train_ppo._recv_results(actors, 200))[1][0]
    finally:
        train_ppo._shutdown(actors)
    data = torch.load(artifact, map_location="cpu", weights_only=False)
    assert not data["fault_decks"] and len(data["streams"]) == 2
    played = 0
    for stream in data["streams"]:
        segments = stream["segments"]
        assert [len(s["reward"]) for s in segments] == [32] * 5
        assert all(s["initial"] is not None and s["reference"].shape[0] == 32 for s in segments)
        groups = [s["obs"].groups for s in segments]
        assert all(g.mask.shape[1] < 48 and g.mask[:, -1].any() | (g.mask.shape[1] == 1) for g in groups)
        # The trimmed batch replays to the probabilities it was collected with.
        if stream is data["streams"][0]:
            for segment in segments:
                segment["adv"] = torch.zeros(32)
            with torch.no_grad():
                replayed = train_ppo._replay_minibatch(net, segments, settings, torch.device("cpu"))
            assert (replayed["logp"] - replayed["old_logp"]).abs()[replayed["valid"]].max() < 1e-3
            # The reference is the same network here, so its memory must match too.
            assert train_ppo._reference_kl_tensor(segments, replayed, torch.device("cpu")).abs().max() < 1e-3
        played += sum(int((s["action"][:, 0] > 0).sum()) for s in segments)
        if where == "server":
            features = torch.cat([s["features"] for s in segments])
            tokens = features[:, 24:].reshape(len(features), ppo_core.MAX_TOKENS, ppo_core.TOKEN_DIM)
            used, zone, own = tokens[:, :, 0] > 0, tokens[:, :, 1], tokens[:, :, 2]
            hands = [(used & (zone == 2) & (own == side)).sum(1) for side in (1, -1)]
            assert all(3 <= int(h.max()) <= 4 for h in hands)
            # Unit tokens agree with the plain counts, and towers are not among them.
            count = sum(torch.expm1(features[:, i]) for i in (4, 6, 8))
            torch.testing.assert_close((used & (zone == 0) & (own == 1)).sum(1).float(), count, atol=.01, rtol=0)
            assert tokens[:, :, 3:5].min() >= -.05 and tokens[:, :, 3:5].max() <= 1.05  # effects may overlap the edge
            # A decision ends when the card leaves the hand queue or is on its way to the board.
            plays = [i for i, a in enumerate(torch.cat([s["action"] for s in segments])[:-1, 0]) if a > 0]
            shown = [bool((used[i + 1] & (zone[i + 1] != 2) & (own[i + 1] == 1)).any()) for i in plays]
            assert not plays or sum(shown) >= .8 * len(plays)
            critic = ppo_core.UnitCritic()
            values = critic(features)
            assert values.shape == (len(features),) and torch.isfinite(values).all()
        if any(bool(s["done"].any()) for s in segments):
            continue
        end = stream["bootstrap"]
        own, other = end[1:4], end[12:15]
        crowns = int((other == 0).sum()) - int((own == 0).sum())
        potential = settings["hp_shaping"] * float(own.mean() - other.mean()) + settings["crown_shaping"] * crowns / 3
        assert sum(float(s["reward"].sum()) for s in segments) == pytest.approx(potential, abs=1e-4)
    assert played


def test_an_opponents_play_is_charged_late_or_never():
    from training.crforge_rl.vision_noise import NoiseConfig, VisionNoise

    def errors(**settings):
        noise = VisionNoise(1, replace(NoiseConfig.disabled(), **settings))
        elixir, out = 8., []
        for tick in range(200):
            elapsed = tick / 4
            elixir = min(10., elixir + .25 / 2.8) - (4 if tick == 20 else 0)
            out.append(noise._late_charges(elixir, elapsed))
        return out

    late = errors(enemy_play_delay_s=2.)
    assert max(late) == pytest.approx(4, abs=.1)
    assert late[19] == 0 and not any(late[29:])
    never = errors(enemy_play_lapse_prob=1.)
    assert never[60] == pytest.approx(min(4, 10 - (8 + 20 * .25 / 2.8 - 4 + 40 * .25 / 2.8)), abs=.2)
    assert never[-1] == 0  # both stand at ten elixir
