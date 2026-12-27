"""實機卡面比對與 --deck。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cr_agent.perception.hud_reader import CardClassifier, LiveCardClassifier  # noqa: E402
from cr_agent.state.tables import load_catalog  # noqa: E402
from scripts.run_live import parse_deck  # noqa: E402

DECK = ("giant", "minions", "musketeer", "knight", "mini_pekka", "archers", "arrows", "fireball")


class Wrong(CardClassifier):
    def identify(self, image):
        return "rage"


def _card(name):
    return cv2.cvtColor(cv2.imread(str(ROOT / "assets" / "live_cards" / f"{name}.png")), cv2.COLOR_BGR2RGB)


class LiveCardTests(unittest.TestCase):
    def setUp(self):
        self.reader = LiveCardClassifier(DECK, Wrong())

    def test_every_card_colour_grey_and_next_size(self):
        for name in DECK:
            image = _card(name)
            grey = np.repeat(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2) // 2 + 100
            small = cv2.resize(image, (48, 54), interpolation=cv2.INTER_AREA)
            for kind, view in (("colour", image), ("grey", grey.astype(np.uint8)), ("next", small)):
                with self.subTest(name=name, kind=kind):
                    self.assertEqual(self.reader.identify(view), name)

    def test_empty_slot_is_not_guessed(self):
        self.assertIsNone(self.reader.identify(np.full((118, 108, 3), (10, 80, 170), np.uint8)))
        noise = np.random.default_rng(3).integers(0, 255, (118, 108, 3), dtype=np.uint8)
        self.assertIsNone(self.reader.identify(noise))

    def test_deck_with_missing_template_uses_fallback(self):
        reader = LiveCardClassifier(DECK[:7] + ("no_picture_card",), Wrong())
        self.assertEqual(reader.identify(np.full((118, 108, 3), 90, np.uint8)), "rage")

    def test_a_card_half_covered_by_the_elixir_shade_is_still_read(self):
        deck = ("hog_rider", "skeletons", "cannon", "zap", "electro_spirit", "valkyrie", "fireball", "musketeer")
        reader = LiveCardClassifier(deck, Wrong())
        for name in deck:
            card = cv2.imread(str(ROOT / "assets" / "live_cards" / f"{name}.png"))
            gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray[:, : gray.shape[1] // 2] = 150 + gray[:, : gray.shape[1] // 2] * 0.35
            view = np.repeat(gray.clip(0, 255).astype(np.uint8)[..., None], 3, 2)
            self.assertEqual(reader.identify(view), name)

    def test_deck_argument(self):
        catalog = load_catalog(ROOT / "configs" / "cards.yaml")
        self.assertEqual(parse_deck(",".join(DECK), catalog), DECK)
        self.assertEqual(parse_deck(None, catalog), ())
        for bad in (",".join(DECK[:7]), ",".join(DECK[:7] + ("nope",)), ",".join(DECK[:7] + ("giant",))):
            with self.assertRaises(SystemExit):
                parse_deck(bad, catalog)


if __name__ == "__main__":
    unittest.main()


def test_the_hog_deck_is_read_in_every_look_it_can_have():
    """進化版和英雄版的卡面也要讀成同一張牌。"""
    from pathlib import Path

    import cv2
    from cr_agent.perception.hud_reader import CardClassifier, LiveCardClassifier

    folder = Path(__file__).resolve().parents[1] / "assets" / "live_cards"
    deck = ("hog_rider", "musketeer", "cannon", "fireball", "the_log", "skeletons", "ice_golem", "ice_spirit")
    reader = LiveCardClassifier(deck, CardClassifier())
    assert len(reader.templates) == 8
    paths = [path for path in folder.glob("*.png") if path.stem.split("__")[0] in deck]
    assert len(paths) == 11
    for path in paths:
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        assert reader.identify(image) == path.stem.split("__")[0]


def test_only_the_named_cards_charge_an_evolution():
    from run_live import evolution_slots
    from cr_agent.state.tables import load_catalog

    catalog = load_catalog("configs/cards.yaml")
    assert evolution_slots("cannon,skeletons", catalog) == {"cannon": 2, "skeletons": 2}
    assert evolution_slots(None, catalog) == {}
