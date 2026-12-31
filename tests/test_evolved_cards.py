"""進化卡：看卡面知道下一張是不是進化版，放下後場上的那一個也標成進化版。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cr_agent.loop.just_played import JustPlayed
from cr_agent.perception.hud_reader import CardClassifier, HudReader, shows_evolution
from cr_agent.state.schemas import CardSlot, UnitState

ART = Path("assets/live_cards")


def art(name):
    import cv2

    return cv2.cvtColor(cv2.imread(str(ART / f"{name}.png")), cv2.COLOR_BGR2RGB)


class SaysCannon(CardClassifier):
    def identify(self, image):
        return "cannon"


@pytest.mark.parametrize("shade", [1.0, 0.45])
def test_the_card_art_tells_which_version_comes_next(shade):
    plain, evolved = ((art(name) * shade).astype("uint8") for name in ("cannon", "cannon__evo"))
    reader = HudReader(classifier=SaysCannon())
    assert reader.read_slot(evolved, 0).evolution_ready
    assert not reader.read_slot(plain, 0).evolution_ready


def test_a_card_without_two_looks_is_left_to_the_counter():
    assert shows_evolution(art("zap"), "zap") is None


CARD = CardSlot(0, "cannon", 3, True, evolution_ready=True)


def cannon(x=9.0, y=10.0, track=None, side="ally"):
    return UnitState("cannon", "building", side, x, y, hp_ratio=1.0, track_id=track)


def test_our_evolved_building_is_marked_and_others_are_not():
    played = JustPlayed()
    played.note(10.0, CARD, 7.0, (cannon(),))
    seen = played.mark_evolved(13.0, (cannon(9.3, 10.4, 5), cannon(3.0, 10.0, 6), cannon(9.0, 10.0, 7, "enemy")))
    assert [unit.evolved for unit in seen] == [True, False, False]
    # 後來在同一處放的普通版不是進化版。
    played.note(45.0, replace(CARD, evolution_ready=False), 7.0, (cannon(),))
    assert not played.mark_evolved(48.0, (cannon(track=9),))[0].evolved


def test_an_evolved_troop_is_followed_by_its_track():
    card, unit = replace(CARD, name="valkyrie"), UnitState("valkyrie", "unit", "ally", 5.0, 9.0, track_id=3)
    played = JustPlayed()
    played.note(10.0, card, 7.0, (unit,))
    assert played.mark_evolved(12.0, (unit,))[0].evolved
    assert played.mark_evolved(20.0, (replace(unit, y=18.0),))[0].evolved
    assert not played.mark_evolved(20.0, (replace(unit, track_id=4),))[0].evolved


def valkyrie(track, x=5.0):
    return UnitState("valkyrie", "unit", "ally", x, 9.0, track_id=track)


def test_units_already_there_are_not_the_new_evolved_one():
    played = JustPlayed()
    played.mark_evolved(9.8, (valkyrie(1),))
    played.note(10.0, replace(CARD, name="valkyrie"), 7.0, (valkyrie(None),))
    assert not played.mark_evolved(10.3, (valkyrie(1),))[0].evolved
    seen = played.mark_evolved(11.5, (valkyrie(1), valkyrie(2)))
    assert [unit.evolved for unit in seen] == [False, True]


def test_a_building_seen_right_after_the_play_is_marked():
    """實戰 168 次加農砲有 98% 在放下 0.5 秒內就看到，不能因為太早看到就當成舊的。"""
    played = JustPlayed()
    played.mark_evolved(9.8, ())
    played.note(10.0, CARD, 7.0, (cannon(),))
    assert played.mark_evolved(10.1, (cannon(track=58),))[0].evolved
    assert played.mark_evolved(35.0, (cannon(track=58),))[0].evolved


def test_a_new_plain_building_does_not_inherit_the_mark():
    """實戰第 24、25 場：編號被新的那座沿用，或新的離舊落點不到 2 格，都被標成進化。"""
    played = JustPlayed()
    played.mark_evolved(145.2, ())
    played.note(145.5, CARD, 7.0, (cannon(11.5, 8.5),))
    assert played.mark_evolved(150.0, (cannon(11.6, 8.8, 135),))[0].evolved
    played.mark_evolved(176.0, ())
    played.note(176.4, replace(CARD, evolution_ready=False), 7.0, (cannon(10.5, 9.5),))
    assert not played.mark_evolved(177.0, (cannon(10.4, 9.7, 135),))[0].evolved

    played = JustPlayed()
    played.mark_evolved(115.2, ())
    played.note(115.5, CARD, 7.0, (cannon(6.5, 8.5),))
    assert played.mark_evolved(120.0, (cannon(6.6, 8.6, 130),))[0].evolved
    played.note(121.0, replace(CARD, evolution_ready=False), 7.0, (cannon(7.5, 6.5),))
    seen = played.mark_evolved(122.0, (cannon(6.6, 8.6, 130), cannon(7.5, 6.8, 214)))
    assert [unit.evolved for unit in seen] == [True, False]
    # 舊的那座被擋住一下、換了編號，還是進化的。
    assert played.mark_evolved(123.0, (cannon(6.4, 8.6, 131),))[0].evolved


def test_a_later_plain_card_does_not_unmark_the_living_evolved_one():
    card = replace(CARD, name="valkyrie")
    played = JustPlayed()
    played.note(10.0, card, 7.0, (valkyrie(None),))
    played.mark_evolved(12.0, (valkyrie(1),))
    played.note(13.0, replace(card, evolution_ready=False), 7.0, (valkyrie(None),))
    seen = played.mark_evolved(14.5, (valkyrie(1, x=9.0), valkyrie(2)))
    assert [unit.evolved for unit in seen] == [True, False]


def test_blurred_card_is_not_called_evolved():
    """牌還沒亮清楚時兩種圖都不像，不能猜成進化。"""
    import numpy as np
    from cr_agent.perception.hud_reader import shows_evolution

    rng = np.random.default_rng(0)
    for _ in range(20):
        assert shows_evolution(rng.integers(90, 130, (132, 108, 3), dtype=np.uint8), "skeletons") is None
