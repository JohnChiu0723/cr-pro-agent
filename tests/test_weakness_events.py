"""弱點程式：2027-01-01 對錄影抓到的三個算錯，加上排名的基本算法。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import find_weaknesses as table
import weakness_events as events


def frames(ratios, units=(), step=.25):
    return [{"elapsed_s": i * step, "units": list(units), "towers": {"ally_left": {"hp_ratio": r}}} for i, r in enumerate(ratios)]


def enemy(name, x=3.5, y=8.0):
    return {"name": name, "side": "enemy", "x": x, "y": y}


def test_a_bar_covered_for_a_moment_is_not_damage():
    assert events._drops(frames([1.0] * 8 + [.91] * 6 + [1.0] * 20), events.OWN_TOWERS) == []


def test_real_damage_keeps_its_time_and_size():
    drops = events._drops(frames([1.0] * 8 + [.8] * 8 + [.5] * 20), events.OWN_TOWERS)
    assert [(d["i"], round(d["drop"], 2)) for d in drops] == [(8, .2), (16, .3)]


def test_slow_damage_and_the_fall_are_all_counted():
    ratios = [1 - .02 * i for i in range(40)] + [0] * 20
    drops = events._drops(frames(ratios), events.OWN_TOWERS)
    assert sum(d["drop"] for d in drops) == pytest.approx(1) and drops[-1]["left"] == 0


def test_a_tower_destroyed_on_the_last_look_is_counted():
    assert events._drops(frames([.4, .4, 0]), events.OWN_TOWERS)[0]["left"] == 0


@pytest.mark.parametrize("name,seen", [("x_bow", True), ("mortar", True), ("musketeer", False)])
def test_only_long_range_units_reach_the_tower_from_the_river(name, seen):
    look = frames([1.0], [enemy(name, 3.5, 17.0)])
    near = events._near(look, 0, events.OWN_TOWERS["ally_left"], "enemy", events.NEAR_TILES, 2)
    assert (name in near) is seen


def test_units_released_by_another_card_are_charged_to_that_card():
    plays = [(10.0, "goblin_barrel"), (50.0, "goblins")]
    assert events._released_by("goblins", 14.0, plays) == "goblin_barrel"
    assert events._released_by("goblins", 52.0, plays) == "goblins"
    assert events._released_by("goblins", 45.0, plays) == "goblins"
    assert events._released_by("knight", 14.0, plays) == "knight"


def test_ranking_separates_a_real_gap_from_too_few_matches():
    def match(won, *found):
        return events.Match("x", "live", won, seen={"deck.any_air": events.Seen(False)} | {k: events.Seen(True, 1) for k in found})
    games = [match(i < 4, "deck.a") for i in range(20)] + [match(i < 16) for i in range(20)] + [match(True, "deck.b")]
    rows = {r["id"]: r for r in table.rank(games, {}, {})}
    assert rows["deck.a"]["confidence"] == "確定有關" and rows["deck.a"]["loses"] > .25
    assert "loses" not in rows["deck.b"]


def cast(card, target, enemies):
    """enemies: {秒: 位置}，法術在第 0 秒放下。"""
    looks = [{"elapsed_s": i * .25, "units": [enemy("knight", *enemies(i * .25))]} for i in range(24)]
    return events._spell_effect(looks, {"i": 0, "t": 0.0, "card": card, "target": target})


def test_spells_are_judged_when_they_arrive():
    # 滾木從橋頭滾到 5 格外的敵人；火球要飛約 2.5 秒，瞄走過來的兵的前面。
    assert cast("the_log", (3.5, 15.0), lambda t: (3.5, 20.0)) == "unit"
    assert cast("fireball", (9.0, 21.0), lambda t: (9.0, 27.0 - 2.4 * t)) == "unit"
    assert cast("fireball", (9.0, 21.0), lambda t: (9.0, 21.0 - 4 * t)) == "nothing"
    assert cast("the_log", (9.0, 12.0), lambda t: (15.0, 12.0)) == "nothing"


@pytest.mark.parametrize("after,failed", [("cannon", True), ("zap", False), (None, False)])
def test_a_play_failed_only_if_the_card_stayed_in_hand(after, failed):
    looks = [{"elapsed_s": i * .25, "engine": {"slot": 0}, "hand": [{"name": "cannon" if i < 3 else after}]} for i in range(12)]
    assert events._still_in_hand(looks, [{"i": 0, "t": 0.0, "card": "cannon"}], "cannon", .1) is failed


def test_opponent_with_no_elixir_at_all_is_low():
    assert events._opponent_high({"opponent_elixir": {"high": 0.0}}) == 0
    assert events._opponent_high({"opponent_elixir": None}) == 10
