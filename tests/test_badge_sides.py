"""偵測器的敵我和頭上的牌不同時以牌為準；硬漢哥布林沒有自己的類別，靠牌補認。"""
from cr_agent.perception.badge import Badge
from cr_agent.perception.own_units import keep_possible
from cr_agent.perception.unit_tracker import trust_badges
from cr_agent.state.schemas import UnitState

DECK = ("arrows", "fireball", "giant", "goblin_cage", "minions", "musketeer", "skeletons", "valkyrie")


def unit(name, side, px=300, py=600, category="unit"):
    return UnitState(
        name=name, category=category, side=side, x=px / 40, y=(1280 - py) / 40, hp_ratio=1.0,
        bbox=(px / 720, py / 1280, 40 / 720, 45 / 1280),
    )


def over(seen, side, dx=0):
    return Badge(side, (seen.bbox[0] + seen.bbox[2] / 2) * 720 + dx, seen.bbox[1] * 1280 - 7)


def sides(units):
    return [(item.side, item.name) for item in units]


def test_a_red_badge_makes_a_misread_ally_an_enemy():
    ours, theirs = unit("minions", "ally", px=200), unit("minions", "ally", px=400)
    seen, _ = trust_badges([ours, theirs], [], [over(ours, "ally"), over(theirs, "enemy")])
    assert sides(seen) == [("ally", "minions"), ("enemy", "minions")]
    # 沒受傷的我方沒有牌，照偵測器的。
    assert sides(trust_badges([ours], [], [])[0]) == [("ally", "minions")]


def test_a_neighbours_badge_does_not_change_sides():
    ours, enemy = unit("minions", "ally"), unit("barbarians", "enemy", px=305)
    # 旁邊的敵人自己認領。
    assert sides(trust_badges([ours, enemy], [], [over(enemy, "enemy")])[0]) == [("ally", "minions"), ("enemy", "barbarians")]
    # 敵人這一幀沒認到，但那塊牌上一幀就是它的。
    badge = over(enemy, "enemy")
    owners = [("enemy", "barbarians", badge.x - 5, badge.y)]
    assert sides(trust_badges([ours], [], [badge], owners)[0]) == [("ally", "minions")]
    # 自己頭上有藍牌、隔壁又有紅牌。
    assert sides(trust_badges([ours], [], [over(ours, "enemy"), over(ours, "ally", dx=-20)])[0]) == [("ally", "minions")]
    # 牌不在正上方。
    assert sides(trust_badges([ours], [], [over(ours, "enemy", dx=25)])[0]) == [("ally", "minions")]


def test_faint_boxes_get_sides_too_but_never_take_a_clear_units_badge():
    clear, faint = unit("minions", "ally"), unit("barbarians", "ally", px=302)
    seen, guesses = trust_badges([clear], [faint], [over(clear, "enemy")])
    assert sides(seen) == [("enemy", "minions")] and sides(guesses) == [("ally", "barbarians")]
    seen, guesses = trust_badges([], [faint], [over(faint, "enemy")])
    assert seen == [] and sides(guesses) == [("enemy", "barbarians")]


def test_the_opponents_brawler_is_a_unit_not_a_rocket():
    brawler, rocket = (unit("rocket", "enemy", px=px, category="spell_projectile") for px in (200, 400))
    seen, _ = trust_badges([brawler, rocket], [], [over(brawler, "enemy")])
    assert [(item.name, item.category) for item in seen] == [("goblin_brawler", "unit"), ("rocket", "spell_projectile")]


def test_two_boxes_on_our_brawler_are_one_unit():
    boxes = [unit("goblins", "ally", px=300), unit("goblins", "ally", px=312), unit("rocket", "ally", px=306)]
    assert sides(keep_possible(boxes, DECK)) == [("ally", "goblin_brawler")]
    # 兩個牢籠各跑出一隻，離得遠就都算。
    far = [unit("goblins", "ally", px=100), unit("goblins", "ally", px=500)]
    assert sides(keep_possible(far, DECK)) == [("ally", "goblin_brawler")] * 2


def test_our_brawler_is_read_as_goblins():
    seen = unit("goblins", "ally")
    assert sides(keep_possible([seen], DECK)) == [("ally", "goblin_brawler")]
    # 被認成敵方哥布林、頭上卻是藍牌。
    wrong = unit("goblins", "enemy")
    assert sides(keep_possible(trust_badges([wrong], [], [over(wrong, "ally")])[0], DECK)) == [("ally", "goblin_brawler")]
    # 牌組真的有哥布林，或那裡本來就是對手的哥布林，就不改名。
    assert sides(keep_possible([seen], (*DECK[:7], "goblins"))) == [("ally", "goblins")]
    assert sides(keep_possible([seen], DECK, [unit("goblins", "enemy", px=310)])) == [("ally", "goblins")]
    assert keep_possible([seen], ("goblin_barrel", *DECK[4:], "archers", "knight", "giant")) == [seen]
    assert keep_possible([seen], ("archers", "knight", "giant", *DECK[4:], "bats")) == []
