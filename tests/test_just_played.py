"""出牌後畫面還沒更新的那一小段時間，模型要看到已經扣掉的聖水和空出來的那一格。"""

import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Humanizer
from cr_agent.exec.input_driver import RecordingDriver
from cr_agent.loop.engine import Engine, Observation
from cr_agent.loop.just_played import SHOWS_BY_S, JustPlayed
from cr_agent.state.schemas import CardSlot, UnitState, play_action, wait_action
from cr_agent.state.tables import load_arena, load_catalog

REGEN = 1 / 2.8
HAND = (
    CardSlot(0, "giant", 5, True),
    CardSlot(1, "musketeer", 4, True),
    CardSlot(2, "skeletons", 1, True),
    CardSlot(3, "fireball", 4, False),
)


def names(hand):
    return [card.name for card in hand]


def ready(hand):
    return [card.ready for card in hand]


def test_the_card_is_paid_for_before_the_screen_shows_it():
    played = JustPlayed()
    played.note(10.0, HAND[0], 7.0)
    elixir, hand = played.correct(10.1, 7.0, HAND, REGEN)
    assert elixir == pytest.approx(2.0, abs=0.1)
    assert names(hand) == [None, "musketeer", "skeletons", "fireball"]
    assert ready(hand) == [False, False, True, False]


def test_the_screen_is_trusted_again_once_it_has_caught_up():
    played = JustPlayed()
    played.note(10.0, HAND[0], 7.0)
    emptied = (CardSlot(0, None, 0, False), *HAND[1:])
    assert played.correct(10.3, 2.1, emptied, REGEN) == (2.1, emptied)
    refilled = (CardSlot(0, "arrows", 3, True), *HAND[1:])
    assert played.correct(10.6, 5.0, refilled, REGEN) == (5.0, refilled)


def test_a_white_flash_on_the_bar_is_not_read_as_no_elixir():
    played = JustPlayed()
    played.note(10.0, HAND[0], 7.0)
    assert played.correct(10.2, 0.0, HAND, REGEN)[0] == pytest.approx(2.0, abs=0.1)


def test_a_card_the_game_did_not_take_comes_back():
    played = JustPlayed()
    played.note(10.0, HAND[0], 7.0)
    late = 10.0 + SHOWS_BY_S + 0.01
    assert played.correct(late, 7.4, HAND, REGEN) == (7.4, HAND)


def test_two_quick_plays_are_both_paid_for():
    played = JustPlayed()
    played.note(10.0, HAND[1], 7.0)
    played.note(10.5, HAND[2], 3.1)
    elixir, hand = played.correct(10.6, 3.2, HAND, REGEN)  # 畫面只扣了第一張
    assert elixir == pytest.approx(2.1, abs=0.1)
    assert names(hand) == ["giant", None, None, "fireball"]


class PlaysGiant:
    def __init__(self):
        self.seen = []

    def choose(self, state):
        self.seen.append(state)
        return play_action(0, 3.5, 12.0, reason="test")


def engine_with(policy, driver):
    return Engine(
        BeliefEngine({}), policy, calibration=load_arena("configs/arena_calibration.yaml"), detector=object(),
        humanizer=Humanizer(), driver=driver, execute=True, pace=True, bc_weights=None, pure_model=True,
    )


def test_the_next_decision_sees_the_card_already_paid_for():
    policy = PlaysGiant()
    engine = engine_with(policy, RecordingDriver())
    engine.tick_observation(Observation(10.0, 7.0, HAND))
    engine.tick_observation(Observation(10.3, 7.1, HAND))
    assert policy.seen[0].own_elixir == 7.0
    assert policy.seen[1].own_elixir == pytest.approx(2.1, abs=0.1)
    assert policy.seen[1].hand[0].name is None


def test_a_play_the_game_refused_is_still_noticed():
    """扣聖水是推算的，判斷遊戲有沒有收這張牌要看畫面。"""
    policy = PlaysGiant()
    engine = engine_with(policy, RecordingDriver())
    engine.tick_observation(Observation(10.0, 7.0, HAND))
    assert engine.tick_observation(Observation(11.5, 7.5, HAND)).action.reason == "rejected"


def test_the_time_spent_deciding_counts_towards_the_reaction():
    driver = RecordingDriver()
    engine = engine_with(PlaysGiant(), driver)
    engine._seen_at = time.perf_counter() - 5.0
    engine.tick_observation(Observation(10.0, 7.0, HAND))
    assert driver.sent[0].samples[0].t_s == pytest.approx(0.0)


def giant_at(x=3.5, y=12.5, name="giant", category="unit"):
    return UnitState(name, category, "ally", x, y, hp_ratio=1.0)


def play(units, *, taken=True, at=10.0):
    played = JustPlayed()
    played.note(at, HAND[0], 7.0, units)
    played.correct(at + 0.2, 2.1 if taken else 7.0, HAND, REGEN)
    played.correct(at + 0.9, 2.3 if taken else 7.3, HAND, REGEN)
    return played


def test_our_card_is_on_the_field_as_soon_as_it_lands():
    played = play((giant_at(),))
    assert played.unseen(10.9, ()) == ()
    assert played.unseen(11.0, ()) == (giant_at(),)
    assert played.landed(11.0) == [giant_at()]
    assert played.unseen(13.4, ()) == (giant_at(),)  # 剛開始走，偵測器常漏看
    assert played.unseen(13.6, ()) == ()
    trio = play(tuple(giant_at(x, name="minions") for x in (3.0, 3.5, 4.0)))
    assert len(trio.unseen(11.9, ())) == 3
    assert trio.unseen(12.1, ()) == ()  # 成群的小兵可能已經死了，交給偵測器


def test_a_unit_the_detector_sees_is_not_added_twice():
    played = play((giant_at(),))
    assert played.unseen(11.2, (giant_at(3.7, 12.1),)) == ()
    far, enemy = giant_at(14.5, 12.5), replace(giant_at(), side="enemy")
    assert played.unseen(11.2, (far, enemy)) == (giant_at(3.7, 12.1),)


def test_a_unit_that_walked_off_is_missed_where_it_was_last_seen():
    played = play((giant_at(),))
    assert played.unseen(13.0, (giant_at(3.5, 15.5),)) == ()
    assert played.unseen(13.3, ()) == (giant_at(3.5, 15.5),)


def test_only_the_missing_ones_of_a_group_are_added():
    trio = tuple(giant_at(x, y, "minions") for x, y in ((3.5, 13.1), (3.0, 12.2), (4.0, 12.2)))
    played = play(trio)
    assert played.unseen(11.2, (giant_at(3.1, 12.3, "minions"),)) == (trio[0], trio[2])


def test_a_card_the_game_refused_never_lands():
    played = play((giant_at(),), taken=False)
    assert played.unseen(11.2, ()) == ()
    assert played.landed(11.2) == []


def test_our_building_stays_until_it_no_longer_looks_the_same():
    cage = giant_at(name="goblin_cage", category="building")
    played = play((cage,))
    rng = np.random.default_rng(0)
    ground = rng.integers(60, 90, (1280, 720, 3), np.uint8)
    standing = ground.copy()
    standing[560:660, 320:400] = cv2.resize(rng.integers(0, 255, (10, 8, 3), np.uint8), (80, 100))
    where = lambda x, y: (360.0, 660.0)
    for t in (11.4, 11.8, 14.0, 20.0):
        assert played.unseen(t, (), standing, where) == (cage,)
    assert played.unseen(20.5, (cage,), standing, where) == ()
    played.unseen(21.0, (), ground, where)
    assert played.unseen(21.6, (), ground, where) == ()
    assert played.unseen(22.0, (), standing, where) == ()  # 拆掉就不會再回來


def test_the_engine_shows_the_card_it_just_played():
    class Once(PlaysGiant):
        def choose(self, state):
            action = super().choose(state)
            return action if len(self.seen) == 1 else wait_action()

    engine = engine_with(Once(), RecordingDriver())
    engine.catalog = load_catalog("configs/cards.yaml")
    engine.tick_observation(Observation(10.0, 7.0, HAND))
    engine.tick_observation(Observation(10.4, 2.1, (CardSlot(0, "arrows", 3, False), *HAND[1:])))
    shown = engine._on_field(11.2, [], None)
    assert [(unit.name, unit.side, unit.x, unit.y) for unit in shown] == [("giant", "ally", 3.5, 12.0)]
    assert [round(unit.y, 2) for unit in engine._landing("minions", 3.5, 12.0)] == [12.58, 11.71, 11.71]
    assert engine._landing("fireball", 3.5, 12.0) == engine._landing("three_musketeers", 3.5, 12.0) == ()
    assert [(unit.x, unit.y) for unit in engine._landing("goblin_cage", 17.5, 1.5)] == [(16.5, 1.5)]


def test_the_engine_knows_where_to_look_for_our_valkyrie():
    """剛落地的，和偵測器這一幀漏看、但還在追的，都要在那附近放寬條件找。"""
    engine = engine_with(PlaysGiant(), RecordingDriver())
    engine.catalog = load_catalog("configs/cards.yaml")
    assert engine._own_valkyries(10.0) == []
    engine.just_played.note(10.0, CardSlot(0, "valkyrie", 4, True), 7.0, engine._landing("valkyrie", 3.5, 12.0))
    engine.just_played.correct(10.3, 3.1, HAND, REGEN)
    px, py = engine.calibration.arena_to_screen(3.5, 12.0)
    assert engine._own_valkyries(11.2) == [(px, py - 54)]
    tracked = replace(giant_at(name="valkyrie"), bbox=(0.2, 0.4, 0.05, 0.04))
    enemy = replace(tracked, side="enemy", x=14.0)
    engine.unit_tracker.update([tracked, enemy])
    assert engine._own_valkyries(20.0) == [pytest.approx((162.0, 512.0))]
