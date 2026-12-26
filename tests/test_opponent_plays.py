from pathlib import Path

import cv2
import numpy as np

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.perception.deploy_clock import find_enemy_clocks
from cr_agent.perception.opponent_plays import OpponentPlays
from cr_agent.state.schemas import UnitState

FIXTURES = Path(__file__).parent / "fixtures"
TICK = 0.21


def unit(name, track, x=300, y=500, side="enemy"):
    return UnitState(name=name, category="unit", side=side, x=9.0, y=18.0, hp_ratio=None, track_id=track,
                     bbox=((x - 15) / 720, (y - 40) / 1280, 30 / 720, 40 / 1280))


def play(scene, seconds=6.0):
    """scene(t) 回傳 (時鐘, 單位)；回傳整段記到的牌名。"""
    counter, found = OpponentPlays(), []
    for step in range(int(seconds / TICK)):
        t = step * TICK
        found += [name for name, _ in counter.update(t, *scene(t))]
    return found


def clock_at(t, start, x=300.0, y=505.0, building=None):
    return [(x, y, building)] if start <= t < start + 1.4 else []


def test_red_clock_is_found_where_it_is_and_the_blue_one_is_not():
    image = np.full((1280, 720, 3), (222, 170, 95), dtype=np.uint8)
    patch = cv2.cvtColor(cv2.imread(str(FIXTURES / "enemy_clock.png")), cv2.COLOR_BGR2RGB)
    image[600:720, 300:420] = patch
    ((x, y, building),) = find_enemy_clocks(image)
    assert building == "mini_pekka"
    assert abs(x - 360) <= 2 and abs(y - 660) <= 2
    red = (image[:, :, 0].astype(int) - image[:, :, 1] > 110) & (image[:, :, 0] > 170)
    image[red] = (110, 200, 255)
    assert find_enemy_clocks(image) == []


def test_plain_ground_has_no_clock():
    assert find_enemy_clocks(np.full((1280, 720, 3), (222, 170, 95), dtype=np.uint8)) == []


def test_four_goblins_seen_at_different_times_are_one_card():
    def scene(t):
        goblins = [unit("goblins", i, 280 + 15 * i) for i in range(4) if t >= 1.0 + 0.3 * i]
        return clock_at(t, 1.0), goblins

    assert play(scene) == ["goblins"]


def test_units_without_a_clock_cost_nothing():
    """小屋生的兵，或被擋住後換了軌的兵。"""
    assert play(lambda t: ([], [unit("spear_goblins", int(t), 200)])) == []


def test_new_card_dropped_next_to_an_old_unit_gets_its_own_name():
    def scene(t):
        units = [unit("giant", 1, 290)]
        if t >= 3.0:
            units += [unit("minions", 2 + i, 285 + 12 * i) for i in range(3)]
        return clock_at(t, 3.0), units

    assert play(scene) == ["minions"]


def test_two_cards_at_once_are_two_cards():
    def scene(t):
        clocks = clock_at(t, 1.0) + clock_at(t, 1.2, x=500.0)
        return clocks, [unit("giant", 1, 300), unit("archers", 2, 490), unit("archers", 3, 515)] if t >= 1.2 else []

    assert sorted(play(scene)) == ["archers", "giant"]


def test_gang_and_army_are_told_from_the_small_cards():
    def gang(t):
        units = [unit("goblins", i, 270 + 10 * i) for i in range(3)] + [unit("spear_goblins", 9 + i, 300 + 10 * i) for i in range(3)]
        return clock_at(t, 1.0), units if t >= 1.0 else []

    def army(t):
        return clock_at(t, 1.0), [unit("skeletons", i, 260 + 8 * i) for i in range(10)] if t >= 1.0 else []

    assert play(gang) == ["goblin_gang"]
    assert play(army) == ["skeleton_army"]


def test_unrecognised_card_widens_the_range_without_resetting_it():
    assert play(lambda t: (clock_at(t, 1.0), [])) == [None]
    belief = BeliefEngine({"giant": 5})
    belief.observe_unnamed(2.8 * 3)  # 6 + 3 = 9
    interval = belief.elixir_interval()
    assert (round(interval.low, 2), round(interval.high, 2)) == (4.0, 7.0)
    assert belief.cycle_state().play_log == ()


def test_flicker_beside_a_clock_is_not_trusted_for_the_name():
    def scene(t):
        return clock_at(t, 1.0), [unit("electro_dragon", 5, 300)] if 1.0 <= t < 1.2 else []

    assert play(scene) == [None]


def test_pekka_the_opponent_cannot_afford_is_a_mini_pekka():
    counter, found = OpponentPlays(), []
    for step in range(12):
        t = 1.0 + step * TICK
        found += counter.update(t, clock_at(t, 1.0), [unit("pekka", 1)], most_elixir=5.0)
    assert [name for name, _ in found] == ["mini_pekka"]


def spell(name, y, side, category="spell_projectile"):
    return UnitState(name=name, category=category, side=side, x=9.0, y=y, hp_ratio=None, track_id=1)


def test_only_spells_flying_down_from_the_opponent_count():
    def fly(name, ys, side="ally", category="spell_projectile"):
        counter = OpponentPlays()
        return [n for i, y in enumerate(ys) for n in counter.spells(i * TICK, [spell(name, y, side, category)])]

    assert fly("arrows", [25, 22, 18, 12, 9]) == ["arrows"]
    assert fly("arrows", [9, 14, 20, 24]) == []
    assert fly("rocket", [13, 13, 12.5, 13], side="enemy") == []  # 塔倒時飛出的皇冠
    # 偵測器把這幾種標成 unit，而且多半標成我方。
    for name in ("goblin_barrel", "giant_snowball", "the_log", "barbarian_barrel"):
        assert fly(name, [25, 21, 17, 12], category="unit") == [name]
        assert fly(name, [17, 17, 17.2, 17], category="unit") == []


def test_barrel_and_its_goblins_do_not_name_the_card_played_beside_them():
    counter = OpponentPlays()
    for i, y in enumerate([25, 21, 17, 12]):
        assert counter.spells(i * TICK, [spell("goblin_barrel", y, "ally", "unit")]) == (["goblin_barrel"] if i == 1 else [])
    assert "goblins" in counter._released


def test_hut_behind_the_clock_is_named_even_when_only_its_goblins_are_detected():
    image = np.full((1280, 720, 3), (222, 170, 95), dtype=np.uint8)
    image[500:640, 300:440] = cv2.cvtColor(cv2.imread(str(FIXTURES / "enemy_goblin_hut.png")), cv2.COLOR_BGR2RGB)
    ((x, y, building),) = find_enemy_clocks(image)
    assert building == "goblin_hut"

    def scene(t):
        return clock_at(t, 1.0, x, y, building), [unit("spear_goblins", 7, x + 40, y)] if t >= 1.2 else []

    assert play(scene) == ["goblin_hut"]


def test_skeletons_from_a_tombstone_do_not_name_the_bomber_played_beside_it():
    def scene(t):
        units = [unit("tombstone", 1, 340, 505)]
        if t >= 1.0:
            units += [unit("skeletons", 10 + i, 300 + 8 * i, 505) for i in range(4)]
        if t >= 1.2:
            units.append(unit("bomber", 20, 300, 505))
        return clock_at(t, 1.0) if t >= 1.0 else [], units

    assert play(scene) == ["bomber"]


def test_skeletons_played_alone_still_count_after_a_tombstone():
    def scene(t):
        units = [unit("tombstone", 1, 340, 505)]
        if t >= 1.0:
            units += [unit("skeletons", 10 + i, 300 + 8 * i, 505) for i in range(3)]
        return clock_at(t, 1.0) if t >= 1.0 else [], units

    assert play(scene) == ["skeletons"]


def test_mini_pekka_behind_the_clock_is_named_when_the_detector_misses_it():
    image = np.full((1280, 720, 3), (222, 170, 95), dtype=np.uint8)
    image[500:640, 300:440] = cv2.cvtColor(cv2.imread(str(FIXTURES / "enemy_mini_pekka.png")), cv2.COLOR_BGR2RGB)
    ((x, y, behind),) = find_enemy_clocks(image)
    assert behind == "mini_pekka"
    assert play(lambda t: (clock_at(t, 1.0, x, y, behind), [])) == ["mini_pekka"]


def test_unit_of_a_pictured_card_does_not_name_the_next_card_beside_it():
    def scene(t):
        clocks = clock_at(t, 1.0, 335.0, 505.0, "mini_pekka") + clock_at(t, 2.5)
        units = [unit("mini_pekka", 1, 330, 505)] if t >= 1.9 else []
        return clocks, units + ([unit("giant", 2, 300, 505)] if t >= 3.0 else [])

    assert play(scene) == ["mini_pekka", "giant"]


def test_the_brawler_from_a_broken_cage_is_not_a_new_card():
    def scene(t):
        units = [unit("goblin_brawler", 1, x=310)] if t >= 1.0 else []
        return clock_at(t, 1.0), units + ([unit("archers", 2, x=280)] if t >= 1.3 else [])

    assert play(scene) == ["archers"]
    counter = OpponentPlays()
    counter.update(0.0, [], [unit("goblin_brawler", 1)])
    assert counter.has_cage


def test_units_already_on_the_field_do_not_name_a_card_dropped_among_them():
    # 女巫放在走過來的骷髏軍團裡，偵測器只認到骷髏，而且一直換追蹤編號。
    def witch_in_army(t):
        return clock_at(t, 4.0), [unit("skeletons", int(t / 0.5) * 20 + i, 260 + 8 * i, 440 + 15 * t) for i in range(10)]

    # 皮卡超人放在三隻亡靈旁邊，其中一隻斷軌重認。
    def pekka_by_minions(t):
        return clock_at(t, 4.0), [unit("minions", i if i or t < 4.0 else 9, 280 + 20 * i) for i in range(3)]

    assert play(witch_in_army, 8.0) == play(pekka_by_minions, 8.0) == [None]


def test_the_same_card_played_beside_its_older_units_is_still_named():
    def more(t):
        old = [unit("archers", i, 290 + 20 * i) for i in range(2)]
        return clock_at(t, 4.0), old + ([unit("archers", 5 + i, 290 + 20 * i, 505) for i in range(2)] if t >= 4.0 else [])

    def after_the_first_died(t):
        return clock_at(t, 4.0), [unit("valkyrie", 1, 600, 900)] if t < 3.9 else [unit("valkyrie", 2)]

    assert play(more) == ["archers"]
    assert play(after_the_first_died) == ["valkyrie"]


def test_an_army_is_not_mistaken_for_what_a_witch_raises():
    def scene(t):
        units = [unit("witch", 1, 310, 480)] + ([unit("skeletons", 10 + i, 260 + 8 * i) for i in range(12)] if t >= 5.0 else [])
        return clock_at(t, 1.0) + clock_at(t, 5.0, 300.0, 520.0), units if t >= 1.0 else []

    assert play(scene, 8.0) == ["witch", "skeleton_army"]


def test_a_card_dropped_behind_the_king_is_named_when_it_walks_into_view():
    def scene(t):
        return clock_at(t, 1.0), [unit("musketeer", 1, 290, 540)] if t >= 3.0 else []

    assert play(scene) == ["musketeer"]


def test_skeletons_that_come_into_view_first_wait_for_their_witch():
    def with_witch(t):
        units = [unit("skeletons", i, 270 + 20 * i, 540) for i in range(3)] if t >= 2.6 else []
        return clock_at(t, 1.0), units + ([unit("witch", 9, 300, 530)] if t >= 3.2 else [])

    def alone(t):
        return clock_at(t, 1.0), [unit("skeletons", i, 270 + 20 * i, 540) for i in range(3)] if t >= 2.6 else []

    assert play(with_witch) == ["witch"]
    assert play(alone) == [None]


def test_clock_of_a_card_dropped_behind_the_king_is_found():
    image = np.full((1280, 720, 3), (222, 170, 95), dtype=np.uint8)
    patch = cv2.cvtColor(cv2.imread(str(FIXTURES / "enemy_clock.png")), cv2.COLOR_BGR2RGB)
    image[64:184, 300:420] = patch
    ((_x, y, _building),) = find_enemy_clocks(image)
    assert abs(y - 124) <= 2
