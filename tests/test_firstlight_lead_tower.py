from dataclasses import fields, is_dataclass
from types import SimpleNamespace

import pytest
import torch

from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_v4.config import ModelConfigV4, TOWER_FEATURE_NAMES
from cr_agent.state.schemas import TowerState, wait_action
from test_decision_trace import _FakeNet, _load_run_live, _state


HP_FIELDS = [
    TOWER_FEATURE_NAMES.index(name)
    for name in ("hitpoints_ratio", "active", "hitpoints_over_5000", "max_hitpoints_over_5000")
]
KING_ACTIVE = TOWER_FEATURE_NAMES.index("king_activated")
DOWN = TowerState(0.0, 0.0)


def _adapter():
    return FirstLightAdapter(ModelConfigV4(), {"knight": 4}, tuple(range(30)))


def _battle(elapsed=160.0, towers=None):
    return _state(elapsed_s=elapsed, full_view=True, towers=towers or {"enemy_left": DOWN})


def _assert_same(actual, expected):
    if isinstance(actual, torch.Tensor):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.numpy().tobytes() == expected.numpy().tobytes()
    elif is_dataclass(actual):
        for field in fields(actual):
            _assert_same(getattr(actual, field.name), getattr(expected, field.name))
    else:
        assert actual == expected


def test_default_keeps_the_destroyed_tower_row():
    adapter = _adapter()
    batch, _ = adapter.encode(_battle())
    assert adapter.lead_tower_up is False
    assert adapter.shown_up is None
    assert batch.towers.features[0, 4, HP_FIELDS].tolist() == [0.0] * 4
    assert batch.towers.features[0, 3, KING_ACTIVE].item() == 1


@pytest.mark.parametrize(
    "lane,row,other,full_hp,elapsed",
    [
        ("left", 4, TowerState(1800.0, 0.5), 3600, 160.0),
        ("right", 5, TowerState(3400.0, None), 3400, 145.0),
        ("left", 4, TowerState(), 3052, 160.0),
    ],
)
def test_only_the_selected_row_changes(lane, row, other, full_hp, elapsed):
    other_lane = "right" if lane == "left" else "left"
    key = f"enemy_{lane}"
    state = _battle(elapsed, {key: DOWN, f"enemy_{other_lane}": other})
    expected, expected_plan = _adapter().encode(state)
    adapter = _adapter()
    adapter.lead_tower_up = True
    actual, plan = adapter.encode(state)
    assert adapter.shown_up == key
    assert plan == expected_plan
    x = 4 if lane == "left" else 13
    assert plan[0]["placement_rows"][20][x]
    assert not plan[0]["placement_rows"][20][17 - x]
    assert actual.towers.features[0, 3, KING_ACTIVE].item() == 1
    assert expected.towers.features[0, row, HP_FIELDS].tolist() == [0.0] * 4
    expected.towers.features[0, row, HP_FIELDS] = torch.tensor(
        [1.0, 1.0, full_hp / 5000, full_hp / 5000]
    )
    _assert_same(actual, expected)


@pytest.mark.parametrize(
    "elapsed,down_keys",
    [
        (144.9, ("enemy_left",)),
        (180.0, ("enemy_left",)),
        (160.0, ("enemy_left", "ally_right")),
        (160.0, ("ally_left",)),
        (160.0, ("enemy_left", "enemy_right")),
        (160.0, ("enemy_king",)),
    ],
)
def test_ineligible_states_match_disabled(elapsed, down_keys):
    state = _battle(elapsed, {key: DOWN for key in down_keys})
    adapter = _adapter()
    adapter.lead_tower_up = True
    _assert_same(adapter.encode(state)[0], _adapter().encode(state)[0])
    assert adapter.shown_up is None


def test_two_to_one_uses_left_and_falls_back_to_estimated_hp():
    state = _battle(towers={"enemy_left": DOWN, "enemy_right": DOWN, "ally_right": DOWN})
    adapter = _adapter()
    adapter.lead_tower_up = True
    actual, _ = adapter.encode(state)
    expected, _ = _adapter().encode(state)
    assert adapter.shown_up == "enemy_left"
    expected.towers.features[0, 4, HP_FIELDS] = torch.tensor([1.0, 1.0, 3052 / 5000, 3052 / 5000])
    _assert_same(actual, expected)


def test_successive_encodes_preserve_real_tower_history_and_reset():
    adapter, baseline = _adapter(), _adapter()
    adapter.lead_tower_up = True
    for state, shown in (
        (_battle(159.0, {"enemy_left": TowerState(1000.0, 0.5)}), None),
        (_battle(), "enemy_left"),
        (_battle(161.0, {"enemy_left": DOWN, "ally_left": DOWN}), None),
    ):
        actual, _ = adapter.encode(state)
        expected, _ = baseline.encode(state)
        assert adapter.shown_up == shown
        assert adapter._tower_ratios == baseline._tower_ratios
        assert adapter._tower_down == baseline._tower_down
        assert adapter._tower_hurt == baseline._tower_hurt
        if shown is None:
            _assert_same(actual, expected)
    adapter.encode(_battle(162.0, {"enemy_right": DOWN, "enemy_left": DOWN, "ally_left": DOWN}))
    assert adapter.shown_up == "enemy_left"
    adapter.reset()
    assert adapter.shown_up is None
    assert adapter.lead_tower_up is True


def test_live_loader_preserves_option_through_warmup(monkeypatch):
    from cr_agent.policy.firstlight_v4 import build

    monkeypatch.setattr(build, "load_catalog_bundle", lambda _: {
        "name_to_vocab": {"knight": 4}, "raw_card_ids": tuple(range(30)),
    })
    monkeypatch.setattr(build, "load_firstlight_model", lambda *args, **kwargs: _FakeNet())
    live = _load_run_live()
    assert live.load_firstlight("unused", SimpleNamespace(temperature=0), None).adapter.lead_tower_up is False
    args = live.build_parser().parse_args(["--lead-tower-up"])
    for path in ("initial.pt", "replacement.pt"):
        policy = live.load_firstlight(path, args, None)
        assert policy.adapter.lead_tower_up is True
        assert policy.adapter.shown_up is None
        policy.choose(_battle())
        assert policy.adapter.shown_up == "enemy_left"


def test_trace_logs_override_only_when_enabled_and_inferred():
    live = _load_run_live()
    adapter = _adapter()
    adapter.shown_up = "enemy_left"
    policy = SimpleNamespace(adapter=adapter, last_trace={"inferred": True})

    def row():
        return live.decision_trace_row(1, 0.0, _battle(), wait_action(), None, policy, driver_called=False)

    baseline = row()
    assert "lead_tower_up" not in baseline
    adapter.lead_tower_up = True
    assert row() == {**baseline, "lead_tower_up": "enemy_left"}
    for trace in ({}, {"inferred": False}):
        policy.last_trace = trace
        assert row()["lead_tower_up"] is None


def test_a_model_that_never_saw_evolved_cards_is_shown_the_plain_card(monkeypatch):
    """實戰 6 次進化加農砲有 3 次在手上留了 100 秒以上：沒學過進化的模型不會出它。"""
    from dataclasses import replace

    from cr_agent.policy.firstlight_policy import FirstLightPolicy
    from cr_agent.state.schemas import CardSlot

    live = _load_run_live()
    seen = {}
    monkeypatch.setattr(live.FirstLightPolicy, "load", lambda path, **kw: seen.update(kw))
    for command, wanted in (([], False), (["--plain-own-hand"], True)):
        live.load_firstlight("unused", live.build_parser().parse_args(command), None)
        assert seen["plain_own_hand"] is wanted

    card = CardSlot(0, "knight", 3, True, evolution_ready=True)
    state = replace(_battle(), hand=(card, *_battle().hand[1:]), next_card=replace(card, index=-1))
    policy = FirstLightPolicy(_FakeNet(), {"name_to_vocab": {"knight": 4}, "raw_card_ids": tuple(range(30))})
    given = []
    encode = policy.adapter.encode
    monkeypatch.setattr(policy.adapter, "encode", lambda state: given.append(state) or encode(state))
    for policy.plain_own_hand in (False, True):
        policy.reset_match()
        policy.choose(state)
    assert [(s.hand[0].evolution_ready, s.next_card.evolution_ready) for s in given] == [(True, True), (False, False)]
    assert given[1].hand[0].name == "knight" and state.hand[0].evolution_ready
