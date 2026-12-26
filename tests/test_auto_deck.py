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


def test_the_last_deck_is_assumed_until_another_card_shows_up(monkeypatch, tmp_path):
    monkeypatch.setattr(auto_deck, "is_ready", lambda image: True)
    last = tuple(f"card{i}" for i in range(8))
    reader = auto_deck.AutoDeckClassifier(CardClassifier(), tmp_path, last_deck=last)
    monkeypatch.setattr(reader, "_read", lambda image: f"card{image[0, 0, 0]}")
    assert reader.deck == last
    same, other = np.full((120, 110, 3), 3, np.uint8), np.full((120, 110, 3), 9, np.uint8)
    for _ in range(auto_deck.VOTES):
        reader.identify(same)
    assert reader.deck == last
    for _ in range(auto_deck.VOTES - 1):
        reader.identify(other)
    assert reader.deck == last
    reader.identify(other)
    assert reader.deck == ()


def test_a_card_still_sliding_in_is_not_kept_as_the_picture_to_compare_with(monkeypatch, tmp_path):
    reader = auto_deck.AutoDeckClassifier(CardClassifier(), tmp_path)
    monkeypatch.setattr(auto_deck, "is_ready", lambda image: True)
    monkeypatch.setattr(reader, "_read", lambda image: "hog_rider")
    card = np.random.default_rng(1).integers(0, 255, (12, 11, 3), np.uint8).repeat(10, 0).repeat(10, 1)
    for step in range(auto_deck.VOTES + 4):
        reader.identify(np.roll(card, 15 * (step + 1), axis=0))
    assert reader._crops == {}
    for _ in range(auto_deck.VOTES + 1):
        reader.identify(card)
    assert (reader._crops["hog_rider"] == card).all()
