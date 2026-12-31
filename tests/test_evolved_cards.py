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
