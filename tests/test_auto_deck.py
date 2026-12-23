import numpy as np

from cr_agent.perception import auto_deck
from cr_agent.perception.hud_reader import CardClassifier


def test_no_deck_is_learned_outside_a_battle(monkeypatch, tmp_path):
    monkeypatch.setattr(auto_deck, "is_ready", lambda image: True)
    reader = auto_deck.AutoDeckClassifier(CardClassifier(), tmp_path)
    monkeypatch.setattr(reader, "_read", lambda image: f"card{image[0, 0, 0]}")
    hand = [np.full((120, 110, 3), i, np.uint8) for i in range(8)] * auto_deck.VOTES
    reader.learning = False
    for image in hand:
        reader.identify(image)
    assert reader.deck == ()
    reader.learning = True
    for image in hand:
        reader.identify(image)
    assert len(reader.deck) == 8
