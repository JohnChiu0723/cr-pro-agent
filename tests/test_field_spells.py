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
    assert spells.update(0.2, [seen("the_log", 4, 14.7, "enemy")])[0].side == "ally"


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
