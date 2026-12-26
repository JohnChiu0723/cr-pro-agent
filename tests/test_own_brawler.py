"""牢籠打破後跑出來的硬漢哥布林：偵測模型沒有這個類別，靠顏色在牢籠附近找。"""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Humanizer
from cr_agent.exec.input_driver import RecordingDriver
from cr_agent.loop.engine import BUILDING_FRONT, Engine
from cr_agent.loop.just_played import JustPlayed
from cr_agent.perception.detector import Detection
from cr_agent.perception.own_brawler import CAGE, CAGE_LASTS_S, CAGE_MIDDLE, find_own_brawlers, with_own_brawlers
from cr_agent.perception.badge import Badge
from cr_agent.perception.own_units import with_own_buildings
from cr_agent.perception.unit_tracker import trust_badges
from cr_agent.state.schemas import CardSlot, UnitState
from cr_agent.state.tables import load_arena, load_catalog

TEAL, GRASS = (62, 130, 115), (150, 160, 75)
SKIN, BLUE, RED = (105, 165, 35), (60, 95, 165), (175, 45, 40)
DECK = ("arrows", "fireball", "giant", "goblin_cage", "minions", "musketeer", "skeletons", "valkyrie")


def draw(ground, x=300, y=800, skin=SKIN, strap=BLUE):
    """和實機差不多大的綠色身體，加上兩條吊帶。"""
    image = np.zeros((1280, 720, 3), np.uint8)
    image[:] = ground
    cv2.ellipse(image, (x, y), (22, 24), 0, 0, 360, skin, -1)
    if strap is not None:
        for dx in (-9, 9):
            cv2.line(image, (x + dx, y - 14), (x + dx, y + 14), strap, 4)
    return image


def box(name, side, x, y, w=40, h=50):
    return Detection(name, "unit", side, 0.6, x / 720, (y + h / 2) / 1280, ((x - w / 2) / 720, (y - h / 2) / 1280, w / 720, h / 1280))


@pytest.mark.parametrize("ground", (TEAL, GRASS))
def test_finds_him_near_where_he_should_be(ground):
    (found,) = find_own_brawlers(draw(ground), [(312, 786)])
    assert (found.name, found.side, found.category) == ("goblin_brawler", "ally", "unit")
    left, top, width, height = found.bbox
    assert abs((left + width / 2) * 720 - 300) < 6 and abs((top + height / 2) * 1280 - 800) < 6


def test_only_him_and_only_nearby():
    him = draw(TEAL)
    assert find_own_brawlers(him, []) == []
    assert find_own_brawlers(him, [(420, 800)]) == []
    assert find_own_brawlers(draw(TEAL, strap=None), [(300, 800)]) == []  # 對手的哥布林沒有藍色吊帶
    assert find_own_brawlers(draw(TEAL, strap=RED), [(300, 800)]) == []  # 對手的硬漢哥布林
    assert find_own_brawlers(draw(GRASS, skin=(90, 120, 170)), [(300, 800)]) == []  # 草地上的藍色小兵
    # 兩個預期位置指到同一隻，只算一隻。
    assert len(find_own_brawlers(him, [(300, 800), (315, 810)])) == 1


def test_he_replaces_whatever_the_detector_called_him():
    found = find_own_brawlers(draw(TEAL), [(300, 800)])
    seen = [box("goblins", "ally", 296, 806), box("rocket", "enemy", 305, 790, 77, 86), box("goblins", "enemy", 300, 800),
            box("goblin_cage", "ally", 500, 800, 81, 96), box("giant", "ally", 300, 790)]
    names = [(d.name, d.side) for d in with_own_brawlers(seen, found)]
    assert names == [("goblins", "enemy"), ("goblin_cage", "ally"), ("giant", "ally"), ("goblin_brawler", "ally")]
    assert with_own_brawlers(seen, []) == seen
    # 牢籠還立著，牠就還在裡面。
    standing = [box("goblin_cage", "ally", 305, 790, 81, 96)]
    assert with_own_brawlers(standing, found) == standing


def test_the_badge_of_the_enemy_he_is_fighting_does_not_make_him_an_enemy():
    his = UnitState("goblin_brawler", "unit", "ally", 8.5, 12.0, bbox=(0.4, 0.5, 0.05, 0.04))
    other = Badge("enemy", (0.4 + 0.025) * 720 - 8, 0.5 * 1280 - 8)
    (kept,), _ = trust_badges([his], [], [other])
    assert kept.side == "ally"
    rocket = UnitState("rocket", "spell_projectile", "ally", 8.5, 12.0, bbox=his.bbox)
    (theirs,), _ = trust_badges([rocket], [], [other])
    assert (theirs.name, theirs.side) == ("goblin_brawler", "enemy")


def test_the_broken_cage_is_no_longer_shown():
    played = JustPlayed()
    cage = UnitState(CAGE, "building", "ally", 8.5, 9.5, hp_ratio=1.0)
    played.note(10.0, CardSlot(0, CAGE, 4, True), 7.0, (cage,))
    played.correct(10.3, 3.1, (CardSlot(0, None, 0, False),), 1 / 2.8)
    assert played.built(10.5, CAGE, CAGE_LASTS_S) == []
    assert played.unseen(11.2, ()) == (cage,)
    played.broke(CAGE, 14.0, 9.5)  # 別處的
    assert played.unseen(11.3, ()) == (cage,)
    played.broke(CAGE, 8.7, 9.0)
    assert played.unseen(11.4, ()) == ()
    # 牢籠時間到也會跑出一隻，所以位置要記到那時候。
    assert played.built(31.0, CAGE, CAGE_LASTS_S) == [cage]
    assert played.built(37.0, CAGE, CAGE_LASTS_S) == []


def test_our_cage_stands_as_long_as_its_badge_is_there():
    """偵測模型認不出角落的牢籠；它頭上的等級牌位置固定，看牌就知道還在不在。"""
    arena = load_arena("configs/arena_calibration.yaml")

    def badge(x, y, side="ally"):
        px, py = arena.arena_to_screen(x, y)
        return Badge(side, px - 19, py - 70)

    played = JustPlayed()
    cage = UnitState(CAGE, "building", "ally", 3.5, 8.5, hp_ratio=1.0)
    played.note(10.0, CardSlot(0, CAGE, 4, True), 7.0, (cage,))
    played.check_badges(11.0, [badge(3.5, 9.5)], arena)
    assert played.standing(11.0, arena) == []  # 遊戲還沒收下這張牌
    played.correct(11.0, 3.4, (CardSlot(0, "giant", 5, False),), 1 / 2.8)
    # 別隻的牌：敵方的、離太遠的、沒對齊格子的。
    others = [badge(3.5, 8.5, "enemy"), badge(5.5, 8.5), Badge("ally", *(v + 12 for v in arena.arena_to_screen(3.5, 5.9)))]
    played.check_badges(11.3, others, arena)
    assert played.standing(11.3, arena) == []
    # 落點被公主塔擋住，遊戲往前移了 1 格。
    for now in (11.6, 11.9, 12.2):
        played.check_badges(now, [*others, badge(3.5, 9.5)], arena)
    (seen,) = played.standing(12.2, arena)
    assert (seen.name, seen.side) == (CAGE, "ally")
    assert [(unit.x, unit.y) for unit in played.built(12.2, CAGE, CAGE_LASTS_S)] == [(3.5, 9.5)]
    # 被擋住一下還算在，偵測器有認到就不重複補。
    played.check_badges(12.6, [], arena)
    assert played.standing(12.6, arena) == [seen] and played.standing(12.6, arena, hidden_s=0.0) == []
    assert with_own_buildings([], [seen]) == [seen]
    px, py = arena.arena_to_screen(3.5, 9.5)
    assert len(with_own_buildings([box(CAGE, "ally", px + 2, py - 18, 80, 95)], [seen])) == 1
    # 牌一直沒回來就是沒了，之後同一處再有別隻的牌也不算。
    played.check_badges(13.0, [], arena)
    assert played.standing(13.0, arena) == []
    played.check_badges(13.8, [], arena)
    played.check_badges(14.1, [badge(3.5, 9.5)], arena)
    assert played.standing(14.1, arena) == []


def test_he_cannot_be_out_while_the_badge_is_still_over_the_cage():
    arena = load_arena("configs/arena_calibration.yaml")
    played = JustPlayed()
    played.note(10.0, CardSlot(0, CAGE, 4, True), 7.0, (UnitState(CAGE, "building", "ally", 6.5, 9.5, hp_ratio=1.0),))
    played.correct(11.0, 3.4, (CardSlot(0, "giant", 5, False),), 1 / 2.8)
    px, py = arena.arena_to_screen(6.5, 9.5)
    played.check_badges(11.3, [Badge("ally", px - 19, py - 70)], arena)
    him = find_own_brawlers(draw(TEAL, int(px), int(py) - 20), [(px, py - CAGE_MIDDLE)])
    assert len(him) == 1
    assert with_own_brawlers([], him, played.standing(11.3, arena, hidden_s=0.0)) == []
    assert with_own_brawlers([], him, played.standing(11.6, arena, hidden_s=0.0)) == him
    played.broke(CAGE, 6.5, 9.0)
    assert played.standing(11.6, arena) == []


def test_the_engine_looks_at_the_cage_and_then_follows_him():
    catalog = load_catalog("configs/cards.yaml")
    engine = Engine(
        BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table()), None, catalog,
        load_arena("configs/arena_calibration.yaml"), humanizer=Humanizer(), driver=RecordingDriver(), own_deck=DECK,
    )
    assert engine._own_brawlers(5.0) == []
    engine.just_played.note(10.0, CardSlot(0, CAGE, 4, True), 7.0, engine._landing(CAGE, 8.5, 9.5))
    engine.just_played.correct(10.3, 3.1, (CardSlot(0, None, 0, False),), 1 / 2.8)
    px, py = engine.calibration.arena_to_screen(8.5, 9.5)
    assert engine._own_brawlers(12.0) == [(px, py - CAGE_MIDDLE)]
    his = UnitState("goblin_brawler", "unit", "ally", 8.5, 12.0, bbox=(0.4, 0.5, 0.05, 0.04))
    engine.unit_tracker.update([his, UnitState(CAGE, "unit", "ally", 8.5, 9.4), UnitState(CAGE, "unit", "ally", 14.5, 9.4)])
    engine.unit_tracker.forget(CAGE, 8.6, 11.0)
    assert [(unit.name, unit.x) for unit in engine.unit_tracker.units] == [("goblin_brawler", 8.5), (CAGE, 14.5)]
    assert engine._own_brawlers(50.0) == [pytest.approx((306.0, 665.6))]


def test_buildings_are_read_at_the_middle_of_their_tiles():
    """偵測框的下緣是占地的前緣。放在 (9.5, 9.5) 的牢籠，實機的框是 (377, 703)、81x96。"""
    catalog = load_catalog("configs/cards.yaml")
    engine = Engine(
        BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table()), None, catalog,
        load_arena("configs/arena_calibration.yaml"), humanizer=Humanizer(), driver=RecordingDriver(), own_deck=DECK,
    )
    frame = SimpleNamespace(width=720, height=1280, image=None)
    cage = engine._unit_from_detection(frame, box("goblin_cage", "ally", 377, 702.5, 81, 96))
    assert (cage.x, cage.y) == (pytest.approx(9.5, abs=0.05), pytest.approx(9.5, abs=0.05))
    # 對手的加農砲放在 (8.5, 20.5)。
    cannon = engine._unit_from_detection(frame, box("cannon", "enemy", 342, 408, 75, 80))
    assert (cannon.x, cannon.y) == (pytest.approx(8.5, abs=0.05), pytest.approx(20.5, abs=0.3))
    # 部隊照舊用腳的位置。
    engine.full_view = True
    ours, his = (engine._unit_from_detection(frame, box("hog_rider", side, 342, 408, 40, 80)) for side in ("ally", "enemy"))
    assert round(ours.y - his.y, 2) == 0.77  # 背對鏡頭的野豬，框底比所在的格子低
    knight = engine._unit_from_detection(frame, box("knight", "enemy", 342, 408, 40, 80))
    assert cannon.y - knight.y == pytest.approx(BUILDING_FRONT)
