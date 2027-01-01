"""等級牌：整個場地找牌，並用牌決定偵測器漏看的單位是死是活。"""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cr_agent.perception.badge import Badge, find_badges
from cr_agent.perception.unit_tracker import BADGE_ONLY_FRAMES, BADGES_PROVED, DISPUTE_FRAMES, UnitTracker
from cr_agent.state.schemas import UnitState

STRIP = Path(__file__).resolve().parent / "fixtures" / "level_badges.png"


def field(index, top):
    """三張實機畫面的一角，貼回原本的位置。"""
    strip = cv2.imread(str(STRIP))[:, :, ::-1]
    image = np.zeros((1280, 720, 3), np.uint8)
    image[top : top + 300, 340:720] = strip[:, index * 380 : (index + 1) * 380]
    return image


def spots(image):
    return sorted((badge.side, round(badge.x), round(badge.y)) for badge in find_badges(image))


def near(found, expected):
    return len(found) == len(expected) and all(
        side == other and abs(x - u) <= 3 and abs(y - v) <= 3
        for (side, x, y), (other, u, v) in zip(found, sorted(expected))
    )


def test_every_badge_in_a_crowded_fight_is_found_with_its_side():
    # 5 塊疊在一起：三隻野蠻人（其中一塊被別人的血條蓋住下半）、我方瓦基麗和哥布林鬥士。
    assert near(spots(field(0, 560)), [
        ("enemy", 508, 607), ("enemy", 541, 601), ("enemy", 558, 624), ("ally", 531, 637), ("ally", 518, 658),
    ])
    assert near(spots(field(1, 560)), [("enemy", 536, 714), ("ally", 498, 655), ("ally", 579, 679)])


def test_tower_health_and_the_crown_badge_are_not_unit_badges():
    assert spots(field(2, 140)) == []
    assert spots(np.zeros((1280, 720, 3), np.uint8)) == []


def unit(name="barbarians", side="enemy", px=300, py=600, hp=1.0, category="unit"):
    """框的左上角在畫面 (px, py)，寬 50 高 60。"""
    return UnitState(
        name=name, category=category, side=side, x=px / 40, y=(1280 - py) / 40, hp_ratio=hp,
        bbox=(px / 720, py / 1280, 50 / 720, 60 / 1280),
    )


def over(seen, across=0):
    """頭上的牌。受傷後血條接在右邊，牌往左移（across 是負的）。"""
    return Badge(seen.side, (seen.bbox[0] + seen.bbox[2] / 2) * 720 + across, seen.bbox[1] * 1280 - 7)


def moved(seen, dx, dy):
    left, top, width, height = seen.bbox
    return replace(seen, x=seen.x + dx / 40, y=seen.y - dy / 40, bbox=(left + dx / 720, top + dy / 1280, width, height))


def look(tracker, seen, badges):
    tracker.update(seen)
    tracker.follow(badges, moved)
    gone = {id(item) for item in tracker.gone}
    return [item for item in tracker.units if id(item) not in gone]


def names(units):
    return [item.name for item in units]


def test_a_missed_unit_stays_and_moves_as_long_as_its_badge_does():
    tracker, seen = UnitTracker(), unit()
    look(tracker, [seen], [over(seen)])
    for step in range(1, 15):
        shown = look(tracker, [], [Badge("enemy", over(seen).x, over(seen).y + 8 * step)])
        assert names(shown) == ["barbarians"]
    assert abs(shown[0].y - (seen.y - 8 * 14 / 40)) < 1e-6
    # 再認到時接得回同一隻。
    track = shown[0].track_id
    assert look(tracker, [unit(py=600 + 8 * 15)], [over(unit(py=600 + 8 * 15))])[0].track_id == track


def test_a_missed_unit_without_its_badge_is_dead_at_once():
    tracker, seen = UnitTracker(), unit()
    look(tracker, [seen], [over(seen)])
    look(tracker, [seen], [over(seen)])
    assert look(tracker, [], []) == []
    # 別人的牌、太遠的牌都不算。
    assert look(tracker, [], [Badge("ally", over(seen).x, over(seen).y)]) == []
    assert look(tracker, [], [Badge("enemy", over(seen).x + 90, over(seen).y)]) == []


def test_a_badge_hidden_for_a_moment_brings_the_unit_back():
    tracker, seen = UnitTracker(), unit()
    look(tracker, [seen], [over(seen)])
    look(tracker, [seen], [over(seen)])
    assert look(tracker, [], []) == []
    assert names(look(tracker, [], [Badge("enemy", over(seen).x + 12, over(seen).y)])) == ["barbarians"]


def test_a_nearly_dead_unit_is_kept_while_its_badge_is_there():
    tracker, seen = UnitTracker(), unit(hp=0.1)
    look(tracker, [seen], [over(seen)])
    assert names(look(tracker, [], [over(seen)])) == ["barbarians"]


def test_an_unhurt_ally_has_no_badge_and_keeps_the_old_rule():
    tracker, seen = UnitTracker(), unit("musketeer", "ally")
    look(tracker, [seen], [])
    look(tracker, [seen], [])
    assert names(look(tracker, [], [])) == ["musketeer"]
    assert look(tracker, [], []) == []


def test_two_missed_units_cannot_share_one_badge():
    tracker, left, right = UnitTracker(), unit(px=300), unit(px=320)
    look(tracker, [left, right], [over(left), over(right)])
    shown = look(tracker, [], [over(right)])
    assert len(shown) == 1 and abs(shown[0].x - right.x) < 1e-6


def test_an_enemy_without_a_badge_is_scenery_once_badges_are_known_to_work():
    tracker, tower = UnitTracker(), unit("x_bow", py=200, category="building")
    # 還沒看過任何牌：可能是牌子換了樣式，不能把敵人全藏起來。
    for _ in range(5):
        assert names(look(tracker, [tower], [])) == ["x_bow"]
    army = [unit(px=100 + 120 * index) for index in range(BADGES_PROVED)]
    assert names(look(tracker, [tower, *army], [over(one) for one in army])) == ["barbarians"] * BADGES_PROVED
    rocket = unit("rocket", py=400, category="spell_projectile")
    assert names(look(tracker, [tower, rocket], [])) == ["rocket"]
    # 這場確認過的兵，認到第二次就算數，不用等牌露出來。
    for _ in range(2):
        look(tracker, army, [over(one) for one in army])
    late = unit(px=600, py=300)
    assert len(look(tracker, [*army, late], [over(one) for one in army])) == BADGES_PROVED
    assert len(look(tracker, [*army, late], [over(one) for one in army])) == BADGES_PROVED + 1
    # 新的一場重新確認。
    tracker.reset()
    assert names(look(tracker, [tower], [])) == ["x_bow"]


def test_a_seen_unit_whose_badge_is_covered_keeps_the_old_rule():
    tracker, seen = UnitTracker(), unit()
    look(tracker, [seen], [over(seen)])
    look(tracker, [seen], [])
    assert names(look(tracker, [], [])) == ["barbarians"]
    assert look(tracker, [], []) == []


def test_a_faint_detection_counts_only_under_a_badge_nobody_claimed():
    def shown(tracker, seen, badges, faint):
        tracker.update(seen)
        tracker.follow(badges, moved, faint=faint)
        gone = {id(item) for item in tracker.gone}
        return [item for item in tracker.units if id(item) not in gone]

    giant, hidden = unit("giant", "ally", px=300), unit("musketeer", "ally", px=460)
    assert names(shown(UnitTracker(), [giant], [over(giant)], [hidden])) == ["giant"]
    assert names(shown(UnitTracker(), [giant], [over(giant)], [unit("valkyrie", "ally", px=304)])) == ["giant"]
    tracker = UnitTracker()
    assert names(shown(tracker, [giant], [over(giant), over(hidden)], [hidden])) == ["giant", "musketeer"]
    # 下一幀還是認不清楚：牌還在就留著，不會再多出一隻。
    assert names(shown(tracker, [giant], [over(giant), over(hidden)], [hidden])) == ["giant", "musketeer"]
    # 法術頭上不會有牌。
    fireball = unit("fireball", "ally", px=460, category="spell_projectile")
    assert names(shown(UnitTracker(), [giant], [over(giant), over(hidden)], [fireball])) == ["giant"]
    # 同一塊牌有兩個沒把握的框時，用比較有把握的那個。
    assert names(shown(UnitTracker(), [], [over(hidden)], [hidden, unit("minions", "ally", px=462)])) == ["musketeer"]


def test_a_faint_enemy_must_have_been_seen_clearly_in_this_match():
    tracker, first, second = UnitTracker(), unit("minions", px=300), unit("minions", px=460)
    tracker.update([])
    assert names(tracker.follow([over(second)], moved, faint=[second])) == []
    for _ in range(3):
        look(tracker, [first], [over(first)])
    tracker.update([first])
    strange = unit("boss_bandit", px=460)
    assert names(tracker.follow([over(first), over(second)], moved, faint=[strange, second])) == ["minions", "minions"]


def test_one_wrong_name_does_not_make_a_new_unit():
    tracker, seen, wrong = UnitTracker(), unit("barbarians"), unit("elite_barbarians")
    for _ in range(3):
        shown = look(tracker, [seen], [over(seen)])
    track = shown[0].track_id
    shown = look(tracker, [wrong], [over(wrong)])
    assert names(shown) == ["barbarians"] and shown[0].track_id == track
    assert names(look(tracker, [seen], [over(seen)])) == ["barbarians"]
    # 一直被認成別的，就是原本認錯，改過來。
    for _ in range(DISPUTE_FRAMES):
        assert names(look(tracker, [wrong], [over(wrong)])) == ["barbarians"]
    assert names(look(tracker, [wrong], [over(wrong)])) == ["elite_barbarians"]


def test_a_card_already_seen_in_this_match_is_named_at_once():
    tracker, minion, far, knight = UnitTracker(), unit("minions"), unit("knight", px=560), unit("knight")
    for _ in range(3):
        look(tracker, [minion, far], [over(minion), over(far)])
    # 飛行小兵死了，同一個位置放下騎士。
    assert names(look(tracker, [knight, far], [over(knight), over(far)])) == ["knight", "knight"]
    # 我方只可能是牌組裡的名字：牢籠一破，同一塊牌馬上變成硬漢哥布林。
    tracker, cage, brawler = UnitTracker(), unit("goblin_cage", "ally"), unit("goblin_brawler", "ally")
    for _ in range(3):
        look(tracker, [cage], [over(cage)])
    assert names(look(tracker, [brawler], [over(brawler)])) == ["goblin_brawler"]


def test_a_new_card_where_a_unit_died_gets_its_own_name():
    tracker, minion, knight = UnitTracker(), unit("minions"), unit("knight")
    for _ in range(3):
        look(tracker, [minion], [over(minion)])
    # 飛行小兵死了，牌斷了一幀；同一個位置再放下這場第一次出現的騎士。
    assert names(look(tracker, [], [])) == []
    look(tracker, [], [over(knight)])
    assert names(look(tracker, [knight], [over(knight)])) == ["knight"]


def test_our_skeletons_do_not_take_a_hurt_units_badge():
    tracker = UnitTracker()
    hurt, skeleton = unit("valkyrie", "ally"), unit("skeletons", "ally", px=315, py=635)
    for _ in range(3):
        look(tracker, [hurt, skeleton], [over(hurt, -24)])
    # 瓦基麗漏看，骷髏就在旁邊：牌還是瓦基麗的，她還活著。
    for _ in range(4):
        assert sorted(names(look(tracker, [skeleton], [over(hurt, -24)]))) == ["skeletons", "valkyrie"]


def test_a_kept_name_also_keeps_its_badge():
    tracker, seen, wrong = UnitTracker(), unit("barbarians"), unit("elite_barbarians")
    for _ in range(3):
        look(tracker, [seen], [over(seen)])
    look(tracker, [wrong], [over(wrong)])
    # 下一幀整隻漏看，牌還在：還活著，名字也沒變。
    assert names(look(tracker, [], [over(seen)])) == ["barbarians"]


def test_a_spell_on_top_of_a_unit_does_not_take_its_badge():
    tracker, seen, spell = UnitTracker(), unit("minions"), unit("arrows", category="spell_projectile")
    look(tracker, [seen], [over(seen)])
    look(tracker, [seen], [over(seen)])
    assert "minions" in names(look(tracker, [spell], [over(seen)]))


def test_a_badge_alone_cannot_hold_a_unit_forever():
    tracker, seen = UnitTracker(), unit()
    look(tracker, [seen], [over(seen)])
    shown = [bool(look(tracker, [], [over(seen)])) for _ in range(BADGE_ONLY_FRAMES + 2)]
    assert shown[: BADGE_ONLY_FRAMES] == [True] * BADGE_ONLY_FRAMES and not shown[-1]


def draw_ten(image, x, y, side="enemy"):
    """照實機的尺寸畫一塊「10」：兩個字把 17 像素寬的牌子幾乎填滿，底色只剩上下兩條和 0 的中間。"""
    fill, edge = ((210, 35, 90), (110, 15, 40)) if side == "enemy" else ((80, 170, 235), (25, 80, 160))
    image[y - 11 : y + 12, x - 11 : x + 12] = edge
    image[y - 8 : y + 9, x - 8 : x + 9] = fill
    image[y - 7 : y + 8, x - 8 : x + 9] = (235, 150, 180) if side == "enemy" else (170, 215, 250)  # 字邊的暈色
    image[y - 5 : y + 6, x - 7 : x - 3] = 255
    image[y - 5 : y + 6, x - 2 : x + 9] = 255
    image[y - 2 : y + 3, x + 2 : x + 5] = fill


def test_a_level_ten_badge_is_found_once_on_either_side():
    """2027-01-01：對手整場都是 10 級時，幾乎一塊牌都沒找到。"""
    image = np.full((1280, 720, 3), 120, np.uint8)
    draw_ten(image, 300, 500)
    draw_ten(image, 450, 600, "ally")
    assert near(spots(image), [("enemy", 300, 500), ("ally", 450, 600)])


def test_a_white_one_and_zero_without_a_badge_are_not_a_unit():
    image = np.full((1280, 720, 3), 120, np.uint8)
    draw_ten(image, 300, 500)
    image[(image == (110, 15, 40)).all(-1)] = 120
    assert spots(image) == []
