from cr_agent.perception.own_units import SPAWNS, keep_possible
from cr_agent.perception.unit_tracker import UnitTracker
from cr_agent.state.schemas import UnitState

DECK = ("archers", "arrows", "fireball", "giant", "knight", "mini_pekka", "goblin_barrel", "musketeer")


def unit(name, side="ally", x=9.0, y=16.0, hp=1.0):
    return UnitState(name=name, category="unit", side=side, x=x, y=y, hp_ratio=hp)


def names(units):
    return [(u.side, u.name) for u in units]


def test_only_the_deck_and_what_it_spawns_can_be_ours():
    seen = [unit("giant"), unit("goblins"), unit("electro_giant", y=31.0), unit("electro_giant", "enemy")]
    assert names(keep_possible(seen, DECK)) == [("ally", "giant"), ("ally", "goblins"), ("enemy", "electro_giant")]


def test_an_unknown_deck_filters_nothing():
    seen = [unit("electro_giant")]
    assert keep_possible(seen, ()) == seen
    assert keep_possible(seen, DECK[:7]) == seen


def test_an_enemy_misread_as_ours_stays_with_its_enemy_track():
    tracker = UnitTracker()
    tracker.update([unit("skeletons", "enemy")])
    seen = keep_possible([unit("skeletons", x=9.3)], DECK, tracker.units)
    assert names(tracker.update(seen)) == [("enemy", "skeletons")]
    assert keep_possible([unit("skeletons", x=15.0)], DECK, tracker.units) == []


def lifetime(first, **options):
    tracker, frames = UnitTracker(), 0
    for seen in first:
        tracker.update(seen, **options)
    while tracker.update([], **options):
        frames += 1
    return frames


def test_a_single_flicker_is_not_held_as_long_as_a_confirmed_unit():
    enemy = [unit("bats", "enemy")]
    assert lifetime([enemy]) == 2
    assert lifetime([enemy, enemy]) == 8
    assert lifetime([[unit("giant")]], trust_ally=True) == 8


def test_a_unit_that_stays_missing_is_no_longer_shown():
    giant, once = unit("giant"), unit("bats", "enemy", x=3.0)
    tracker = UnitTracker()
    tracker.update([giant])
    tracker.update([giant, once])
    assert tracker.gone == []
    tracker.update([])
    assert names(tracker.gone) == [("enemy", "bats")]
    tracker.update([])
    assert ("ally", "giant") in names(tracker.gone)
    assert len(tracker.units) == 2  # 軌還在，再出現時接得回同一隻


def test_a_spell_that_landed_is_gone_at_once():
    from dataclasses import replace

    tracker, rocket = UnitTracker(), replace(unit("fireball", "enemy"), category="spell_projectile")
    tracker.update([rocket])
    tracker.update([rocket])
    tracker.update([])
    assert names(tracker.gone) == [("enemy", "fireball")]


def test_spawn_names_are_detector_classes():
    from cr_agent.state.tables import load_catalog

    catalog = load_catalog("configs/cards.yaml")
    assert all(catalog.get(name) for name in set(SPAWNS).union(*SPAWNS.values()) - {"elixir_golemite", "goblin_brawler"})


def test_the_brawler_from_our_cage_is_not_dropped_as_a_rocket():
    cage = DECK[:6] + ("goblin_cage", "musketeer")
    seen = [unit("rocket"), unit("rocket", "enemy")]
    assert names(keep_possible(seen, cage)) == [("ally", "goblin_brawler"), ("enemy", "rocket")]
    assert names(keep_possible(seen, DECK)) == [("enemy", "rocket")]
    with_rocket = DECK[:5] + ("rocket", "goblin_cage", "musketeer")
    assert names(keep_possible(seen, with_rocket)) == [("ally", "rocket"), ("enemy", "rocket")]
