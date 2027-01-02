"""The second focus deck: evolutions, the champion's ability and its own conditions."""

from __future__ import annotations

import random
from collections import Counter
from types import SimpleNamespace

import pytest

from training.crforge_rl import duel
from training.crforge_rl.decks import ACCOUNT_DECK, ACCOUNT_LEVELS, FOCUS_DECKS

FOCUS = FOCUS_DECKS["skeleton_king"]


@pytest.mark.parametrize("share", [0., .2])
def test_guest_opponent_mix(share):
    from training.crforge_rl import rollout
    from training.crforge_rl.live_conditions import Conditions
    from training.crforge_rl.styles import SELF

    hog = FOCUS_DECKS["hog"]
    settings = {"account_deck": True, "focus_deck": "hog", "deck_mix": (1, 0, 0),
                "league": (4, 3, 1, 2), "opponent_styles": {"rush": 1}}
    rng, old_rng = random.Random(23), random.Random(23)
    counts, guest_levels, guests = Counter(), set(), 0
    levels = SimpleNamespace(sample_account=lambda _rng, _own, other, **kw: (("own",), ("live", other, kw["gaps"])),
                             sample=lambda _rng, *decks: (("wide", decks[0]), ("wide", decks[1])))
    match = SimpleNamespace(deck_cache=tuple)

    def reset(kind, _snapshot, seat, _seed, own, other, _settings, *, levels, **_):
        match.deck = own, other
        match.seat, match.levels = seat, levels

    match.reset = reset
    extras = {"conditions": Conditions(live_levels=1.), "levels": levels}
    for seed in range(500):
        kind = rollout._opponent_kind(rng, settings["league"], [], share)
        rollout._new_game(match, kind, None, seed, rng, settings, counts, extras)
        assert match.deck[0] == hog.cards
        if not share:
            # The pre-guest path: the league draw, focus levels, deck draw, seat and style.
            expected = old_rng.choices(("current", "everlight", "everlight", "scripted"),
                                       weights=(4, 3, 1, 2))[0]
            if old_rng.random() < hog.share:
                old_rng.random()
            else:
                old_rng.choices(range(3), weights=(1, 0, 0))
            assert (kind, match.deck, match.seat) == (expected, (hog.cards, hog.cards), old_rng.randrange(2))
            if expected != "scripted":
                old_rng.choices(("rush",), weights=(1,))
            assert rng.getstate() == old_rng.getstate()
        if kind == "guest":
            guests += 1
            guest_levels.add(match.levels[match.seat][0])
            assert match.deck[1] == ACCOUNT_DECK and match.style == SELF
            assert match.levels[1 - match.seat] == (("live", ACCOUNT_DECK, hog.gaps)
                                                   if match.levels[match.seat][0] == "own" else ("wide", ACCOUNT_DECK))
    if share:
        assert .15 < guests / 500 < .25
        assert guest_levels == {"own", "wide"}


@pytest.mark.parametrize("extra, policy, share", [
    (["--account-deck", "--focus-deck", "hog"], "missing", ".2"),
    (["--account-deck", "--focus-deck", "hog"], "present", "0"),
    (["--account-deck", "--focus-deck", "hog"], "present", "1"),
    (["--account-deck", "--focus-deck", "hog"], "present", "nan"),
    (["--account-deck", "--focus-deck", "hog"], "present", "bad"),
    (["--focus-deck", "hog"], "present", ".2"),
    (["--account-deck"], "present", ".2"),
    (["--account-deck", "--focus-deck", "hog", "--actor-device", "cpu"], "present", ".2"),
    (["--account-deck", "--focus-deck", "hog", "--pool", "missing"], "present", ".2"),
])
def test_invalid_guest_flags(tmp_path, capsys, extra, policy, share):
    from training.crforge_rl import train_ppo

    base = tmp_path / "present"
    base.touch()
    with pytest.raises(SystemExit) as exc:
        train_ppo.main(["--base", str(base), "--actor-device", "server", "--live-levels", "1",
                        "--guest", str(tmp_path / policy), share, *extra])
    assert exc.value.code == 2 and "error: --guest" in capsys.readouterr().err


@pytest.fixture(scope="module")
def vector():
    if reason := duel.engine_unavailable_reason():
        pytest.skip(reason)
    from training.crforge_rl.lookahead import JVM_ARGS

    engine = duel._engine_module()
    config = engine.LadderConfig(decision_ticks=duel.DECISION_TICKS, level=11, tower_level=11)
    with engine.VectorBattle(1, 1, install=duel.INSTALL, tables=duel.TABLES, config=config, jvm_args=JVM_ARGS) as v:
        yield v


def test_the_account_deck_keeps_its_conditions():
    account = FOCUS_DECKS["account"]
    assert account.cards == ACCOUNT_DECK and account.levels == ACCOUNT_LEVELS
    assert not account.slotted and account.low_arena and account.gaps is None


def test_slots_and_levels(vector):
    from training.crforge_rl.live_conditions import LevelSampler
    from training.crforge_rl.rollout import deck_slots

    evolution, hero = vector.schema.slot_evolution, vector.schema.slot_hero
    assert deck_slots(FOCUS.cards, FOCUS, vector.schema, 1) == [evolution, hero, evolution, 0, 0, 0, 0, 0]
    other = deck_slots(ACCOUNT_DECK, FOCUS, vector.schema, 1)
    assert set(other) == {0, evolution} and other.count(evolution) == 2
    rows = duel.DeckRowCache(vector)(ACCOUNT_DECK)
    sampler = LevelSampler(duel.TABLES)
    gaps = set()
    for i in range(200):
        own, enemy = sampler.sample_account(random.Random(i), FOCUS.levels, rows, tower=11, king=11, gaps=FOCUS.gaps)
        assert 11 <= own.tower <= 13 and set(own.cards) == {own.tower}
        gaps.add(enemy.tower - own.tower)
    assert gaps == {-1, 0, 1}


def test_the_hog_deck_meets_stronger_opponents():
    from training.crforge_rl.live_conditions import LevelSampler

    if reason := duel.engine_unavailable_reason():
        pytest.skip(reason)
    hog, sampler = FOCUS_DECKS["hog"], LevelSampler(duel.TABLES)
    sampler.lowest = dict.fromkeys(ACCOUNT_DECK, 1)
    pairs = [sampler.sample_account(random.Random(i), hog.levels, ACCOUNT_DECK, tower=hog.tower, king=hog.king,
                                    gaps=hog.gaps) for i in range(300)]
    assert hog.slotted and {own.tower for own, _ in pairs} == {10, 11, 12}
    assert {other.tower - own.tower for own, other in pairs} == {-1, 0, 1, 2}
    assert all(own.king == own.tower for own, _ in pairs)


def test_the_ability_is_offered_and_pressed(vector):
    """Play the champion, then choose its button through the same code as training."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, model_config_from_mapping
    from cr_agent.policy.firstlight_v4.tensors import CANDIDATE_ABILITY, TARGET_NONE
    from cr_agent.state.tables import load_catalog
    from training.crforge_rl.rollout import Match, _commands
    from training.crforge_rl.sim_policy import CachedFirstLightAdapter, MaskStats, encode_play
    from training.crforge_rl.sim_state import NameMap

    bundle = load_catalog_bundle()
    config = model_config_from_mapping({})
    catalog = load_catalog(str(duel.ROOT / "configs/cards.yaml"))

    def seat():
        adapter = CachedFirstLightAdapter(config, dict(bundle["name_to_vocab"]), tuple(bundle["raw_card_ids"]), catalog)
        return SimpleNamespace(adapter=adapter, recurrent=None)

    wrapper = SimpleNamespace(_new_seat=seat, net=SimpleNamespace(initial_state=lambda _: None))
    match, names = Match(vector, None, wrapper), NameMap(vector.metadata)
    match.reset("test", None, 0, 3, FOCUS.cards, ACCOUNT_DECK, {"vision_noise": False, "opponent_noise": False},
                focus=FOCUS)
    schema, seen = vector.schema, set()
    for _ in range(900):
        batch = match.encode(0, names)
        candidates = batch.candidates
        pressed = (candidates.variant[0] == CANDIDATE_ABILITY).nonzero()[:, 0].tolist()
        if pressed:
            index = pressed[0]
            break
        observation = vector.observations[0, 0]
        seen.update(names.resolve(int(card)) for card in schema.field(observation, "hand_card"))
        vector.actions.fill(0)
        hand = [names.resolve(int(card)) for card in schema.field(observation, "hand_card")]
        # Cycle cheap cards until the champion comes up.
        for name in ("skeleton_king", *FOCUS.cards):
            action = encode_play(hand.index(name), 9, 8) if name in hand else 0
            if action and vector.masks[0, 0][action]:
                vector.actions[0, 0] = action
                break
        vector.step()
        assert not vector.dones[0]
    else:
        pytest.fail("the ability never became available")

    assert candidates.ability_vocab_id[0, index] == 20 and candidates.target_mode[0, index] == TARGET_NONE
    assert candidates.cost[0, index] == 2 and candidates.native_hand_slot[0, index] == -1
    row = int(candidates.source_group_index[0, index])
    assert batch.groups.source_card_vocab_id[0, row] == bundle["name_to_vocab"]["skeleton_king"]
    vector.actions.fill(0)
    step = SimpleNamespace(action=torch.tensor([[1, index, 0]]), grid=torch.tensor([False]), legal=torch.tensor([True]))
    valid, _ = _commands([(match, 0, batch)], step, MaskStats())
    assert valid == [True] and vector.actions[0, 0] == schema.first_ability
    vector.step()
    after = match.encode(0, names)
    assert not (after.candidates.variant[0] == CANDIDATE_ABILITY).any()
    assert after.previous_action.ability_vocab_id[0, 0] == 20
    made = 0
    for _ in range(20):
        vector.actions.fill(0)
        vector.step()
        state = match.encode(0, names)
        made = max(made, int((state.groups.source_card_vocab_id[0] == bundle["name_to_vocab"]["skeletons"]).sum()))
    assert made >= 3, "the summoned skeletons should be visible"
    assert np.isfinite(state.groups.features.numpy()).all()


def test_opponents_of_the_hog_decks_have_fewer_evolutions():
    from training.crforge_rl.rollout import deck_slots

    schema = SimpleNamespace(slot_evolution=1, slot_hero=2)
    for name in ("hog", "hog_cycle"):
        focus = FOCUS_DECKS[name]
        own = dict(zip(focus.cards, deck_slots(focus.cards, focus, schema, 1)))
        assert {card: flag for card, flag in own.items() if flag} == {"cannon": 1, "musketeer": 2}
        counts = Counter(sum(deck_slots(ACCOUNT_DECK, focus, schema, seed)) for seed in range(600))
        assert set(counts) == {0, 1, 2} and counts[2] < counts[0] and counts[2] < counts[1]
