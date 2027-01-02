import pytest

from cr_agent.perception.field_spells import FieldSpells
from cr_agent.state.schemas import UnitState


def seen(name, x, y, side="ally"):
    return UnitState(name=name, category="unit", side=side, x=x, y=y, hp_ratio=None)


def test_flying_spells_are_shown_once_they_move_with_the_side_they_come_from():
    spells = FieldSpells()
    assert spells.update(0.0, [seen("goblin_barrel", 9, 28)]) == ()
    (barrel,) = spells.update(0.2, [seen("goblin_barrel", 8.5, 26)])
    assert (barrel.category, barrel.side, barrel.air) == ("spell_projectile", "enemy", True)
    assert [round(v, 2) for v in barrel.velocity] == [-2.5, -10.0]
    (again,) = spells.update(0.4, [seen("goblin_barrel", 8, 24)])
    assert again.track_id == barrel.track_id < 0
    spells.reset()
    spells.update(0.0, [seen("the_log", 4, 14, "enemy")])
    assert spells.update(0.2, [seen("the_log", 4, 14.7, "enemy")]) == ()  # 往上滾的是自己的，另外算


def arena():
    from cr_agent.state.tables import load_arena

    return load_arena("configs/arena_calibration.yaml")


def on_screen(name, target, since):
    """對手的法術起飛 since 秒後，看起來在哪一格。"""
    from math import hypot

    from cr_agent.perception.spell_flight import ARC, SPEED

    (rise, fall), far = ARC[name], hypot(target[0] - 9, target[1] - 29)
    lasts = far / SPEED[name]
    part = since / lasts
    ground = 9 + (target[0] - 9) * part, 29 + (target[1] - 29) * part
    px, py = arena().arena_to_screen(*ground)
    return ground, arena().screen_to_arena(px, py - rise * (1 - part) - fall / 2 * since * (lasts - since))


@pytest.mark.parametrize("name", ["goblin_barrel", "fireball"])
@pytest.mark.parametrize("target", [(3.5, 6.5), (14.5, 5.5), (11.5, 11.5)])
def test_a_flight_is_shown_on_the_ground_below_it(name, target):
    spells, at = FieldSpells(), 0.15
    ground, seen_at = on_screen(name, target, at)
    assert abs(seen_at[1] - ground[1]) > 2
    assert spells.update(at, [seen(name, *seen_at)], calibration=arena()) == ()
    for at in (0.4, 0.65, 0.9, 1.15):
        ground, seen_at = on_screen(name, target, at)
        (spell,) = spells.update(at, [seen(name, *seen_at)], calibration=arena())
        assert spell.side == "enemy" and spell.velocity[1] < 0
    assert abs(spell.x - ground[0]) < 0.6 and abs(spell.y - ground[1]) < (1.2 if target[1] < 9 else 1.8)


def test_an_explosion_is_not_a_flight_and_our_own_is_left_to_the_play():
    spells = FieldSpells()
    for i in range(4):
        assert spells.update(i * 0.25, [seen("fireball", 4, 8)], calibration=arena()) == ()
    spells.reset()
    for i in range(4):
        assert spells.update(i * 0.25, [seen("fireball", 5, 12 + 2 * i)], lambda name: True, arena()) == ()


def test_our_own_flight_follows_the_simulator():
    from cr_agent.perception.spell_flight import own_flight

    # 放下幾秒後的位置，12/27 從模擬器抄下來。
    for name, target, looks in (
        ("fireball", (3.5, 22.5), {1.5: (7.38, 8.77), 2.5: (4.12, 20.31)}),
        ("rocket", (3.5, 25.5), {1.5: (8.17, 6.39), 4.25: (3.6, 25.08)}),
        ("giant_snowball", (9.5, 12.5), {1.5: (9.42, 10.98)}),
        ("goblin_barrel", (14.5, 22.5), {2.5: (12.24, 14.52)}),
        ("the_log", (3.5, 13.5), {1.75: (3.5, 14.7), 3.75: (3.5, 22.7)}),
        ("barbarian_barrel", (3.5, 13.5), {2.5: (3.5, 17.7)}),
        ("arrows", (3.5, 22.5), {1.5: (6.25, 15.62)}),
    ):
        for age, (x, y) in looks.items():
            spell = own_flight(name, *target, age)
            assert (spell.side, spell.category) == ("ally", "spell_projectile")
            slack = 0.8 if name == "arrows" else 0.35  # 箭雨是散開的一片，只求差不多
            assert abs(spell.x - x) < slack and abs(spell.y - y) < slack, (name, age, spell.x, spell.y)
        assert own_flight(name, *target, 1.3) is None and own_flight(name, *target, 6.0) is None
    assert own_flight("fireball", 3.5, 22.5, 2.75) is None  # 模擬裡這時已經落地
    assert own_flight("zap", 3.5, 22.5, 1.5) is None


def test_the_engine_shows_our_fireball_once_and_only_if_the_game_took_it():
    from cr_agent.state.schemas import CardSlot
    from test_just_played import HAND, REGEN, PlaysGiant, RecordingDriver, engine_with

    for taken in (True, False):
        engine = engine_with(PlaysGiant(), RecordingDriver())
        engine.full_view = True
        card = CardSlot(0, "fireball", 4, True)
        engine.claims.remember(10.0, "ally", "fireball", 3.5, 22.5, counted=True)
        engine.just_played.note(10.0, card, 7.0)
        engine.just_played.cast(10.0, card, 3.5, 22.5)
        hand = (CardSlot(0, "zap", 2, True) if taken else card, *HAND[1:])
        engine.just_played.correct(10.3, 3.1 if taken else 7.0, hand, REGEN)
        engine.just_played.correct(11.4, 3.3 if taken else 7.5, hand, REGEN)
        shown = [engine._spells_on_field(11.4 + i / 4, [seen("fireball", 7 - i, 12 + 3 * i)]) for i in range(5)]
        assert [len(look) for look in shown] == ([0, 1, 1, 1, 1] if taken else [0] * 5)


def test_a_walking_or_still_look_alike_is_not_a_spell():
    spells = FieldSpells()
    for i in range(6):
        assert spells.update(i * 0.2, [seen("rocket", 9, 20 - i * 0.3), seen("fireball", 3, 8)]) == ()


def test_area_spells_belong_to_whoever_just_played_them():
    spells = FieldSpells()
    assert spells.update(0.0, [seen("poison", 9, 20)]) == ()
    (his,) = spells.update(0.2, [seen("poison", 9.2, 20)])
    assert (his.category, his.side, his.velocity) == ("spell_area", "enemy", None)
    (ours,) = spells.update(0.4, [seen("poison", 9.2, 20)], lambda name: name == "poison")
    assert ours.side == "ally"
    assert spells.update(3.0, [seen("poison", 9.2, 20)]) == ()  # 中間沒看到，要重新確認


def test_the_engine_shows_spells_only_when_asked():
    from test_just_played import PlaysGiant, RecordingDriver, engine_with

    engine = engine_with(PlaysGiant(), RecordingDriver())
    fly = lambda t, y: engine._spells_on_field(t, [seen("fireball", 9, y)])  # noqa: E731
    assert fly(0.0, 28) == fly(0.2, 25) == ()
    engine.full_view = True
    assert fly(0.4, 22) == ()
    assert fly(0.6, 19)[0].name == "fireball"


def test_the_engine_tells_the_model_whether_it_gets_the_full_view():
    from cr_agent.loop.engine import Observation
    from test_just_played import PlaysGiant, RecordingDriver, engine_with

    engine = engine_with(PlaysGiant(), RecordingDriver())
    look = Observation(elapsed_s=1.0, own_elixir=5.0, hand=engine_hand())
    assert engine._state_from(look).full_view is False
    engine.full_view = True
    assert engine._state_from(look).full_view is True


def engine_hand():
    from cr_agent.state.schemas import CardSlot

    return tuple(CardSlot(i, None, 0, False) for i in range(4))
