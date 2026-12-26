"""The live policy boundary, with synthetic observations and a local-engine smoke test."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from cr_agent.perception.hp_reader import estimate_tower_abs_hp
from training.crforge_rl.sim_policy import BatchedFirstLight, MaskStats, decode_play, encode_play, project_play
from training.crforge_rl.sim_state import NameMap, SeatState, convert_observation


class FixtureSchema:
    """Implement the crforge reader protocol without importing JPype or starting Java."""

    scales = {"tile_units": 1000, "elixir_scale": 10_000, "ms_per_tick": 50}
    kinds = {"character": 1, "tower": 2, "projectile": 3, "area": 4}
    flags = {"alive": 1, "building": 32, "air": 16, "awake": 256}
    play_flags = {"card_shown": 1, "point_shown": 2}
    entity = {
        key: i
        for i, key in enumerate(("id", "kind", "side", "row", "x", "y", "hp", "max_hp", "flags", "state"))
    }
    state_names = ("standing",)
    form_evolved = 1
    slot_evolution = 1
    unknown = -1
    enemy_play_rows = 8

    @staticmethod
    def field(obs, name):
        return obs[name]

    @staticmethod
    def entities(obs):
        return np.asarray(obs["entities"], dtype=np.int32).reshape(-1, len(FixtureSchema.entity))


@pytest.fixture
def observation():
    return dict(
        tick=2401, episode_step=480, seat=1, decision_ticks=5, play_delay_ticks=20,
        result=0, time_ms=120_050, section_left_ms=59_950, full_bar_ms=14_000,
        section=1, section_type=0, overtime=0, play_open_in_ticks=0,
        elixir=57_500, elixir_reserved=30_000, enemy_elixir=42_500,
        hand_card=[0, 1, -1, 2], hand_pending=[0, 1, 0, 0], hand_cost=[2, 3, 0, 4],
        hand_form=[0] * 4, hand_refill_ms=350, next_card=3, queue=[3, 4, -1, -1],
        deck=[0, 1, 2, 3, 4, 5, 6, 7], deck_slot=[0] * 8, deck_evolution=[0] * 8,
        enemy_seen=[4] + [-1] * 7, enemy_seen_evolution=[-1] * 8,
        enemy_seen_evolution_need=[0] * 8, enemy_play_count=1,
        enemy_play_card=[4] + [-1] * 7, enemy_play_ticks=[5] + [0] * 7,
        enemy_play_flags=[1] + [0] * 7, enemy_play_form=[0] + [-1] * 7,
        enemy_play_cast=[4] + [-1] * 7, enemy_play_x=[-1] * 8, enemy_play_y=[-1] * 8,
        enemy_play_kind=[4] + [0] * 7, enemy_play_point_ticks=[-1] * 8,
        pending_count=1, pending_card=[1, -1, -1, -1],
        pending_x=[4500, 0, 0, 0], pending_y=[5500, 0, 0, 0], pending_ticks=[10, 0, 0, 0],
        own_king_hp=5000, own_king_max_hp=5000, own_left_hp=1250, own_left_max_hp=2500,
        own_right_hp=0, own_right_max_hp=2500, enemy_king_hp=2500, enemy_king_max_hp=5000,
        enemy_left_hp=2500, enemy_left_max_hp=2500, enemy_right_hp=2500, enemy_right_max_hp=2500,
        entity_count=6,
        entities=[
            [0, 1, 0, 1, 4500, 5500, 800, 1000, 1, 0],
            [1, 1, 1, 0, 13250, 24500, -1, 300, 1, 0],
            [2, 1, 1, 8, 2500, 19000, 100, 200, 33, 0],
            [3, 2, 1, 9, 2500, 26000, 2000, 2000, 33, 0],
            [4, 3, 1, 10, 3100, 15000, 0, 0, 1, -1],
            [5, 1, 1, 11, 17250, 21500, -1, 250, 1, 0],
        ],
    )


@pytest.fixture
def names():
    return NameMap({"vocabulary": {"names": [
        "Archer", "Knight", "MiniPekka", "Musketeer", "Arrows", "Giant", "Minions", "Fireball",
        "Cannon", "PrincessTower", "ProjectileFixture", "UnmappedFixtureCharacter",
    ]}})


def test_seat_coordinates_and_visible_units_only(observation, names):
    game = convert_observation(observation, FixtureSchema(), names, SeatState())
    units = {u.name: u for u in game.units}
    assert {"knight", "archers", "cannon"} <= units.keys()
    assert units["knight"].side == "ally"
    assert (units["knight"].x, units["knight"].y) == (4.5, 5.5)
    assert units["archers"].side == "enemy"
    assert (units["archers"].x, units["archers"].y) == (13.25, 24.5)
    assert units["archers"].hp_ratio is None
    assert units["cannon"].hp_ratio == 0.5
    assert units["cannon"].category == "building"
    assert all(u.track_id not in {3, 4} for u in game.units)
    assert names.unknown_counts["UnmappedFixtureCharacter"] == 1


def test_hand_pending_empty_and_next_card(observation, names):
    game = convert_observation(observation, FixtureSchema(), names, SeatState())
    assert (game.hand[0].name, game.hand[0].ready) == ("archers", True)
    assert (game.hand[1].name, game.hand[1].ready) == (None, False)
    assert (game.hand[2].name, game.hand[2].ready) == (None, False)
    assert game.hand[3].name == "mini_pekka"
    assert not game.hand[3].ready
    assert game.own_elixir == 2.75
    assert game.next_card.name == "musketeer"
    assert game.next_card.index == -1
    assert game.next_card.ready


@pytest.mark.parametrize(("gross", "reserved", "ready"), [
    (69_999, 30_000, False),
    (70_000, 30_000, True),
    (69_999, 0, True),
    (0, 0, False),
])
def test_hand_readiness_uses_spendable_elixir(observation, names, gross, reserved, ready):
    observation.update(elixir=gross, elixir_reserved=reserved)
    game = convert_observation(observation, FixtureSchema(), names, SeatState())
    assert game.hand[3].cost == 4
    assert game.hand[3].ready is ready
    assert not game.hand[1].ready  # Pending even when affordable.
    assert not game.hand[2].ready  # Empty even at zero cost.
    assert game.next_card.ready   # Preview readiness is independent of elixir.


def test_tower_order_invisible_full_king_and_level_11_hp(observation, names):
    towers = convert_observation(observation, FixtureSchema(), names, SeatState()).towers
    assert towers["ally_king"].hp_ratio is towers["ally_king"].hp is None
    assert towers["ally_left"].hp_ratio == 0.5
    assert towers["ally_left"].hp == estimate_tower_abs_hp(0.5, "ally_left", 11)
    assert towers["ally_right"].hp == towers["ally_right"].hp_ratio == 0.0
    assert towers["enemy_king"].hp == estimate_tower_abs_hp(0.5, "enemy_king", 11)


def test_tower_levels_scale_the_health_but_not_the_ratio(observation, names):
    from training.crforge_rl.live_conditions import Levels
    own, enemy = Levels(2, (5,) * 8), Levels(6, (6,) * 8)
    scales = own.seen_from(own), enemy.seen_from(own)
    assert scales == pytest.approx((1.1 ** -3, 1.1))
    towers = convert_observation(observation, FixtureSchema(), names, SeatState(), scales).towers
    assert towers["ally_left"].hp_ratio == 0.5
    assert towers["ally_left"].hp == pytest.approx(estimate_tower_abs_hp(0.5, "ally_left", 11) * 1.1 ** -3)
    assert towers["enemy_king"].hp == pytest.approx(estimate_tower_abs_hp(0.5, "enemy_king", 11) * 1.1)
    assert towers["ally_right"].hp == 0.0


def test_clock_and_public_opponent_estimate(observation, names):
    state = SeatState()
    game = convert_observation(observation, FixtureSchema(), names, state)
    assert game.elapsed_s == pytest.approx(120.05)
    # Live leaves this unavailable; the model fallback represents the entire
    # 300s timeline, unlike the engine's current-section countdown.
    assert game.time_left_s is None
    assert (game.phase, game.overtime) == (2, False)
    assert game.opponent_elixir.low <= 4.25 <= game.opponent_elixir.high
    assert game.opponent_cycle.known_cards == ("arrows",)
    assert game.opponent_cycle.play_log == ("arrows",)
    assert game.opponent_cycle.unseen_count == 7
    state.reset()
    fresh = convert_observation(
        {**observation, "tick": 0, "time_ms": 0, "enemy_play_count": 0, "enemy_seen": [-1] * 8,
         "enemy_play_card": [-1] * 8, "enemy_play_flags": [0] * 8},
        FixtureSchema(), names, state,
    )
    assert fresh.opponent_cycle.known_cards == fresh.opponent_cycle.play_log == ()
    assert fresh.opponent_cycle.unseen_count == 8


@pytest.mark.parametrize(("elapsed", "phase", "overtime"), [(119.95, 1, False), (180.2, 2, True), (240.2, 3, True)])
def test_phase_and_overtime_at_match_boundaries(observation, names, elapsed, phase, overtime):
    game = convert_observation(
        {**observation, "time_ms": round(elapsed * 1000), "overtime": int(overtime)},
        FixtureSchema(), names, SeatState(),
    )
    assert game.elapsed_s == elapsed
    assert (game.phase, game.overtime) == (phase, overtime)


def test_action_integer_codec_every_tile():
    for slot in range(4):
        for row in range(32):
            for col in range(18):
                action = encode_play(slot, col, row)
                assert action == 1 + slot * 576 + row * 18 + col
                assert decode_play(action) == (slot, col, row)


def test_action_mask_stays_in_slot():
    stats = MaskStats()
    mask = np.zeros(2307, dtype=np.uint8)
    mask[0] = 1
    wanted = encode_play(2, 8, 17)
    mask[encode_play(3, 8, 17)] = 1
    nearest = encode_play(2, 7, 16)
    mask[nearest] = mask[encode_play(2, 8, 19)] = 1
    assert project_play(wanted, mask, stats) == nearest
    assert project_play(nearest, mask, stats) == nearest
    assert project_play(encode_play(0, 8, 17), mask, stats) == 0
    assert (stats.plays, stats.exact, stats.projected, stats.closed_slot) == (3, 1, 1, 1)
    assert stats.mean_displacement == pytest.approx(2**0.5)


def test_reset_isolated_to_one_seat_and_clock_does_not_advance_lstm(observation, names):
    import torch

    from cr_agent.policy.firstlight_v4.config import ModelConfigV4
    from cr_agent.policy.firstlight_v4.tensors import (
        ActionSequenceV4, PolicyOutputV4, RecurrentPolicyStateV4,
    )

    class MemoryProbe(torch.nn.Module):
        """A deterministic net: target column encodes its incoming LSTM and prior action."""

        config = ModelConfigV4()

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def initial_state(self, batch_size, device=None):
            return RecurrentPolicyStateV4(
                hidden=torch.zeros(batch_size, 1, 1, device=device),
                cell=torch.zeros(batch_size, 1, 1, device=device),
            )

        def act(self, batch, state, *, validate=False):
            count = batch.candidates.mask.shape[0]
            ones = torch.ones(count, dtype=torch.long)
            zeros = torch.zeros(count)
            previous = batch.previous_action.gate.reshape(count).long()
            targets = 180 + state.hidden.reshape(count).long() + 2 * state.cell.reshape(count).long() + previous
            return PolicyOutputV4(
                actions=ActionSequenceV4(
                    gate=ones, micro_action_count=ones, candidate_index=zeros.long()[:, None],
                    candidate_uid=ones[:, None], target_cell=targets[:, None], delay_offset_bin=zeros.long()[:, None],
                ),
                log_prob=zeros, entropy=zeros, value=zeros,
                next_state=RecurrentPolicyStateV4(hidden=state.hidden + 1, cell=state.cell + 1),
            )

    game = replace(convert_observation(observation, FixtureSchema(), names, SeatState()), elapsed_s=0.0)
    mask = np.ones(2307, dtype=np.uint8)
    policy = BatchedFirstLight(
        MemoryProbe(), {"raw_card_ids": tuple(range(40)), "name_to_vocab": {"archers": 4}},
    )
    assert policy.act({"a": (game, mask), "b": (game, mask)}) == {
        "a": encode_play(0, 0, 10), "b": encode_play(0, 0, 10),
    }
    assert policy.act({"b": (replace(game, elapsed_s=0.1), mask)}) == {"b": 0}
    policy.reset("a")
    assert policy.act({"b": (replace(game, elapsed_s=0.25), mask), "a": (game, mask)}) == {
        "b": encode_play(0, 4, 10), "a": encode_play(0, 0, 10),
    }
    assert policy.act({"native": (game, mask)}, ticks={"native": 0}) == {"native": encode_play(0, 0, 10)}
    assert policy.act({"native": (replace(game, elapsed_s=0.2), mask)}, ticks={"native": 5}) == {
        "native": encode_play(0, 4, 10),
    }


def test_engine_observation_and_action_roundtrip():
    from training.crforge_rl.duel import engine_unavailable_reason

    reason = engine_unavailable_reason()
    if reason:
        pytest.skip(reason)
    # HotSpot handles its own Windows startup exceptions; pytest's faulthandler
    # would print fatal-looking tracebacks even when all engine assertions pass.
    run = subprocess.run(
        [sys.executable, "-c",
         "import runpy,sys; runpy.run_path(sys.argv[1])['_exercise_engine']()", str(Path(__file__).resolve())],
        capture_output=True, text=True, timeout=60, check=False,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert run.returncode == 0, run.stdout + run.stderr


def _exercise_engine():
    from training.crforge_rl.duel import open_engine

    deck = ["Giant", "Minions", "Musketeer", "Knight", "MiniPekka", "Archer", "Arrows", "Fireball"]
    with open_engine() as vector:
        # Resolve deck spell/card names against this data version's vocabulary.
        metadata_names = NameMap(vector.metadata)
        canonical = ("giant", "minions", "musketeer", "knight", "mini_pekka", "archers", "arrows", "fireball")
        deck = [
            native if native in vector.vocabulary else next(
                name for index, name in enumerate(vector.vocabulary) if metadata_names.resolve(index) == card
            )
            for native, card in zip(deck, canonical, strict=True)
        ]
        vector.reset([17], deck, deck)
        state = SeatState()
        schema = vector.schema
        game = convert_observation(vector.observations[0, 1], schema, metadata_names, state)
        assert game.own_deck == canonical
        assert game.opponent_cycle.known_cards == ()
        assert game.towers["ally_king"].hp is None
        for _ in range(60):
            plays = np.flatnonzero(vector.masks[0, 1, 1:2305]) + 1
            if len(plays):
                break
            vector.actions[:] = 0
            vector.step()
        assert len(plays), "engine never opened an affordable card"
        action = int(plays[len(plays) // 2])
        assert decode_play(action) == schema.decode(action)
        assert encode_play(*schema.decode(action)) == action
        slot = decode_play(action)[0]
        vector.actions[0] = (0, action)
        vector.step()
        current = vector.observations[0, 1]
        assert schema.field(current, "last_refusal") == 0
        assert schema.field(current, "hand_pending")[slot] == 1
        pending = convert_observation(current, schema, metadata_names, state).hand[slot]
        assert pending.name is None and not pending.ready


def test_real_batched_everlight_agrees_with_live_single_seat(observation, names):
    from cr_agent.policy.firstlight_policy import FirstLightPolicy
    from cr_agent.state.tables import load_catalog

    root = Path(__file__).resolve().parents[1]
    weights = root / "models" / "firstlight"
    if not all((weights / name).is_file() for name in ("everlight.pt", "catalog_bundle.pt")):
        pytest.skip("local Everlight model or catalog bundle is missing")
    catalog = load_catalog(str(root / "configs" / "cards.yaml"))
    batched = BatchedFirstLight.load(weights / "everlight.pt", catalog, bundle_path=weights / "catalog_bundle.pt")
    game = convert_observation(observation, FixtureSchema(), names, SeatState())
    games = [game, replace(game, own_elixir=9.0, units=game.units[:1])]
    mask = np.ones(2307, dtype=np.uint8)
    observed = batched.act({i: (g, mask) for i, g in enumerate(games)})
    assert batched._seats[0].adapter.vocab_of("archers") != batched._seats[0].adapter.vocab_of("musketeer")
    assert batched._seats[0].adapter._deck_vocabs(game) is not None
    for i, state in enumerate(games):
        live = FirstLightPolicy(batched.net, {
            "name_to_vocab": batched._names, "raw_card_ids": batched._raw_ids,
        }, catalog)
        # Compare eager inference on both paths; the live CUDA graph is an
        # optimization outside the GameState -> adapter -> model contract.
        live._graphs_disabled = True
        command = live.choose(state)
        expected = (0 if command.kind == "wait" else
                    encode_play(command.card_slot, int(command.target_x), int(command.target_y)))
        assert observed[i] == expected


def test_card_pool_matches_live_engine_inventory():
    from training.crforge_rl.duel import engine_unavailable_reason

    reason = engine_unavailable_reason()
    if reason:
        pytest.skip(reason)
    run = subprocess.run(
        [sys.executable, "-c",
         "import runpy,sys; runpy.run_path(sys.argv[1])['_exercise_card_pool_engine']()",
         str(Path(__file__).resolve())],
        capture_output=True, text=True, timeout=120, check=False,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert run.returncode == 0, run.stdout + run.stderr


def _exercise_card_pool_engine():
    import json

    from cr_agent.policy.firstlight_names import _adapter_names
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle
    from cr_agent.state.tables import load_catalog
    from training.crforge_rl.decks import (
        CARD_POOL_PATH,
        DEFAULT_POOL,
        EVENT_CARDS,
        EVENT_CARD_PREFIXES,
    )
    from training.crforge_rl.duel import ROOT, DeckRowCache, open_engine

    catalog = load_catalog(str(ROOT / "configs/cards.yaml"))
    bundle = load_catalog_bundle()
    vocabulary = {
        name for name, vocab_id in _adapter_names(dict(bundle["name_to_vocab"]), catalog).items()
        if vocab_id >= 2
    }
    with open_engine() as vector:
        names = NameMap(vector.metadata)
        engine_names = set()
        for card in vector.card_types():
            name = names.resolve(card)
            if name is not None:
                engine_names.add(name)
        formal = engine_names & set(catalog.cards) & vocabulary
        excluded = {
            name for name in formal
            if name.startswith(EVENT_CARD_PREFIXES) or name in EVENT_CARDS
        }
        fault_excluded = set(json.loads(CARD_POOL_PATH.read_text(encoding="utf-8")).get("excluded_fault", {}))
        assert set(DEFAULT_POOL.names) == formal - excluded - fault_excluded
        cache = DeckRowCache(vector)
        for name in DEFAULT_POOL.names:
            row = cache.resolve(name)
            assert isinstance(row, str) and row


def test_what_leaves_a_goblin_cage_is_seen_under_its_live_name():
    names = NameMap({"vocabulary": {"names": ("GoblinBrawler", "Giant")}})
    assert names.resolve(0) == "goblin_brawler" and names.resolve(1) == "giant"


@pytest.fixture
def busy_board(observation):
    """Vocabulary ids 12.. are the rows a version without the full view is not told about."""
    observation["entities"] += [
        [20, 3, 1, 12, 9000, 20000, 0, 0, 1, -1],
        [21, 4, 1, 13, 5000, 9000, 0, 0, 1, -1],
        [22, 1, 1, 14, 6000, 21000, 90, 100, 1, 0],
        *[[30 + i, 3, 1, 15, 8000 + 500 * i, 25000 + 3000 * (i // 5), 0, 0, 1, -1] for i in range(10)],
    ]
    names = NameMap({"vocabulary": {"names": [
        "Archer", "Knight", "MiniPekka", "Musketeer", "Arrows", "Giant", "Minions", "Fireball",
        "Cannon", "PrincessTower", "ProjectileFixture", "UnmappedFixtureCharacter",
        "LogProjectileRolling", "Poison", "RascalBoy", "ArrowsSpell",
    ]}})
    return observation, names


def test_spells_and_unnamed_units_stay_out_unless_asked_for(busy_board):
    observation, names = busy_board
    plain = convert_observation(observation, FixtureSchema(), names, SeatState())
    assert {u.name for u in plain.units} == {"knight", "archers", "cannon"}
    full = convert_observation(observation, FixtureSchema(), names, SeatState(), full_view=True)
    assert full.units[:2] == plain.units[:2]
    assert replace(full, units=plain.units, full_view=False) == plain


def test_full_view_shows_a_rolling_log_with_its_direction(busy_board):
    observation, names = busy_board
    seat = SeatState()
    first = {u.name: u for u in convert_observation(observation, FixtureSchema(), names, seat, full_view=True).units}
    assert first["the_log"].category == "spell_projectile" and first["the_log"].velocity is None
    assert first["poison"].category == "spell_area" and first["rascals"].category == "unit"
    assert first["arrows"].y == 25  # one unit for the first wave, not ten
    observation["entities"][6][5] -= 1000
    observation["tick"] += 5
    observation["time_ms"] += 250
    second = {u.name: u for u in convert_observation(observation, FixtureSchema(), names, seat, full_view=True).units}
    assert second["the_log"].velocity == pytest.approx((0, -4))


def test_both_encoders_describe_spells_alike(busy_board):
    import torch
    from cr_agent.policy.firstlight_adapter import FirstLightAdapter
    from training.crforge_rl import sim_policy

    observation, names = busy_board
    seat = SeatState()
    convert_observation(observation, FixtureSchema(), names, seat, full_view=True)
    observation["entities"][6][5] -= 1000
    observation["time_ms"] += 250
    game = convert_observation(observation, FixtureSchema(), names, seat, full_view=True)
    weights = Path(__file__).resolve().parents[1] / "models" / "firstlight"
    if not all((weights / name).is_file() for name in ("everlight.pt", "catalog_bundle.pt")):
        pytest.skip("local Everlight model or catalog bundle is missing")
    from cr_agent.state.tables import load_catalog
    catalog = load_catalog(str(weights.parents[1] / "configs" / "cards.yaml"))
    policy = BatchedFirstLight.load(weights / "everlight.pt", catalog, bundle_path=weights / "catalog_bundle.pt")
    fast = policy._new_seat().adapter
    groups, plain = fast._groups(game), FirstLightAdapter._groups(fast, game)
    count = len(game.units)
    assert type(fast)._groups is not FirstLightAdapter._groups
    for name in vars(plain) if hasattr(plain, "__dict__") else plain.__slots__:
        a, b = getattr(groups, name), getattr(plain, name)
        assert torch.equal(a[:, :count], b[:, :count]), name
    assert torch.equal(fast._planes(game), FirstLightAdapter._planes(fast, game))
    kinds = dict(zip((u.name for u in game.units), plain.child_type[0].tolist()))
    assert (kinds["the_log"], kinds["poison"], kinds["knight"]) == (3, 4, 0)


def test_full_view_tells_the_king_state_and_the_opponents_order(busy_board):
    from cr_agent.policy.firstlight_adapter import FirstLightAdapter
    from cr_agent.policy.firstlight_v4.config import CARD_RUNTIME_FEATURE_NAMES, TOWER_FEATURE_NAMES
    from cr_agent.state.schemas import CycleState, TowerState

    observation, names = busy_board
    weights = Path(__file__).resolve().parents[1] / "models" / "firstlight"
    if not all((weights / name).is_file() for name in ("everlight.pt", "catalog_bundle.pt")):
        pytest.skip("local Everlight model or catalog bundle is missing")
    from cr_agent.state.tables import load_catalog
    catalog = load_catalog(str(weights.parents[1] / "configs" / "cards.yaml"))
    policy = BatchedFirstLight.load(weights / "everlight.pt", catalog, bundle_path=weights / "catalog_bundle.pt")
    adapter = policy._new_seat().adapter
    played = ("knight", "archers", "giant", "minions", "knight", "fireball")
    cycle = CycleState(tuple(dict.fromkeys(played)), played, None, (), 3, {}, (), ())
    towers = {f"{side}_{lane}": TowerState(None, 1., "king" if lane == "king" else "princess")
              for side in ("ally", "enemy") for lane in ("left", "right", "king")}
    towers["enemy_left"] = TowerState(0., 0., "princess")
    game = replace(convert_observation(observation, FixtureSchema(), names, SeatState(), full_view=True),
                   opponent_cycle=cycle, towers=towers)
    distance, awake = CARD_RUNTIME_FEATURE_NAMES.index("public_cycle_distance_over_4"), TOWER_FEATURE_NAMES.index("king_activated")
    for full in (True, False):
        batch = adapter.encode(replace(game, full_view=full))[0]
        cards = dict(zip(batch.opponent_cards.card_vocab_id[0].tolist(),
                         batch.opponent_cards.runtime_features[0, :, distance].tolist()))
        found = [cards[adapter.vocab_of(name)] for name in ("fireball", "knight", "minions", "giant", "archers")]
        assert found == ([1, .75, .5, .25, 0] if full else [0] * 5)
        assert batch.towers.features[0, :, awake].tolist() == [0, 0, 0, float(full), 0, 0]
