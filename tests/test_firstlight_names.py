"""Regression coverage for FirstLight's shared live/simulator vocabulary."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cr_agent.estimator.card_cycle import empty_cycle
from cr_agent.policy import firstlight_adapter
from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_v4 import build
from cr_agent.policy.firstlight_v4.config import ModelConfigV4
from cr_agent.state import tables
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, UnitState
from training.crforge_rl.sim_policy import BatchedFirstLight
from training.crforge_rl.sim_state import NameMap, SeatState, convert_observation


ROOT = Path(__file__).resolve().parents[1]
DECK = ("giant", "minions", "musketeer", "knight", "mini_pekka", "archers", "arrows", "fireball")
DECK_IDS = [5, 7, 16, 2, 20, 3, 102, 101]
NATIVE_NAMES = {
    "archers": "archer",
    "bandit": "assassin",
    "cannon_cart": "moving_cannon",
    "dart_goblin": "blowdart_goblin",
    "elite_barbarians": "angry_barbarians",
    "executioner": "axe_man",
    "fire_spirit": "fire_spirits",
    "flying_machine": "dart_barrell",
    "furnace": "firespirit_hut",
    "giant_snowball": "snowball",
    "guards": "skeleton_warriors",
    "ice_golem": "ice_golemite",
    "ice_spirit": "ice_spirits",
    "lumberjack": "rage_barbarian",
    "magic_archer": "elite_archer",
    "mother_witch": "witch_mother",
    "night_witch": "dark_witch",
    "royal_ghost": "ghost",
    "skeleton_barrel": "skeleton_balloon",
    "sparky": "zap_machine",
    "wall_breakers": "wallbreakers",
    "x_bow": "xbow",
    "zappies": "mini_sparkys",
}


@pytest.fixture(scope="module")
def bundle():
    path = ROOT / "models" / "firstlight" / "catalog_bundle.pt"
    if not path.is_file():
        pytest.skip("local FirstLight catalog bundle is missing")
    return build.load_catalog_bundle(path)


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.setattr(tables, "_ALIASES", {})
    return tables.load_catalog(str(ROOT / "configs" / "cards.yaml"))


@pytest.fixture
def adapter(bundle, catalog):
    return FirstLightAdapter(ModelConfigV4(), bundle["name_to_vocab"], bundle["raw_card_ids"], catalog)


def _deck_state():
    return GameState(
        elapsed_s=10.0, phase=1, own_elixir=5.0,
        hand=tuple(CardSlot(index, None, 0, False) for index in range(4)),
        opponent_elixir=ElixirInterval(0.0, 10.0), opponent_cycle=empty_cycle(), own_deck=DECK, screen="battle",
        units=(
            UnitState(name="archers", category="unit", side="enemy", x=6.0, y=22.0),
            UnitState(name="furnace", category="building", side="enemy", x=8.0, y=20.0),
        ),
    )


def test_full_user_deck_keeps_eight_distinct_bundle_ids(adapter):
    assert adapter._deck_vocabs(_deck_state()) == DECK_IDS


def test_existing_bundle_cards_never_use_prototype(adapter, bundle, monkeypatch):
    def unexpected_prototype(name, catalog):
        pytest.fail(f"bundle already contains {name}")

    monkeypatch.setattr(firstlight_adapter, "prototype_for", unexpected_prototype)
    raw = bundle["name_to_vocab"]
    for canonical, native in NATIVE_NAMES.items():
        assert canonical not in raw
        assert adapter.vocab_of(canonical) == raw[native]


def test_missing_card_still_uses_prototype(adapter, bundle, monkeypatch):
    calls = []

    def prototype(name, catalog):
        calls.append(name)
        return "knight"

    monkeypatch.setattr(firstlight_adapter, "prototype_for", prototype)
    assert adapter.vocab_of("card_absent_from_bundle") == bundle["name_to_vocab"]["knight"]
    assert calls == ["card_absent_from_bundle"]


def test_enemy_unit_and_building_share_card_vocab(adapter, bundle):
    groups = adapter._groups(_deck_state())
    raw = bundle["name_to_vocab"]
    assert groups.source_card_vocab_id[0, :2].tolist() == [raw["archer"], raw["firespirit_hut"]]
    assert groups.owner_type[0, :2].tolist() == [1, 1]


def test_legacy_names_reproduces_old_live_lookup(bundle, catalog):
    raw = bundle["name_to_vocab"]
    legacy = FirstLightAdapter(ModelConfigV4(), raw, bundle["raw_card_ids"], catalog, legacy_names=True)
    assert legacy.names == raw
    assert legacy.vocab_of("archers") == raw["musketeer"] == 16
    assert legacy._deck_vocabs(_deck_state()) is None
    assert legacy._groups(_deck_state()).source_card_vocab_id[0, :2].tolist() == [
        raw["musketeer"], raw["cannon"],
    ]


def test_batched_legacy_uses_raw_bundle_on_load(bundle, catalog, monkeypatch):
    import torch

    net = torch.nn.Linear(1, 1)
    net.config = ModelConfigV4()
    net.initial_state = lambda count, *, device: None
    monkeypatch.setattr(build, "load_catalog_bundle", lambda path: bundle)
    monkeypatch.setattr(build, "load_firstlight_model", lambda *args, **kwargs: net)

    fixed = BatchedFirstLight(net, bundle, catalog)
    legacy = BatchedFirstLight.load("unused.pt", catalog, legacy_names=True)
    assert fixed.bundle is legacy.bundle is bundle
    assert fixed._new_seat().adapter._deck_vocabs(_deck_state()) == DECK_IDS
    assert legacy._new_seat().adapter._deck_vocabs(_deck_state()) is None


def test_simulator_ready_and_candidates_follow_spendable_elixir(adapter):
    names = NameMap({"vocabulary": {"names": ("Giant", "Archer")}})
    schema = SimpleNamespace(scales={}, flags={}, kinds={}, play_flags={"card_shown": 1})
    memory = SeatState()
    observation = {"hand_card": (0, 1), "hand_cost": (5, 3), "elixir_reserved": 10_000}
    for elixir, expected in ((39_999, (False, False)), (40_000, (False, True)), (60_000, (True, True))):
        state = convert_observation({**observation, "elixir": elixir}, schema, names, memory)
        assert tuple(slot.ready for slot in state.hand) == (*expected, False, False)
        assert tuple(row["legal"] for row in adapter._candidates(state)) == (*expected, False, False)
