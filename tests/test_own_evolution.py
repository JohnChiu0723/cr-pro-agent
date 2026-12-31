"""手牌的覺醒狀態只跟著真的裝備的覺醒格走，不跟著「這張卡有覺醒版」走。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.perception.hud_reader import CardClassifier, HudReader  # noqa: E402
from cr_agent.state.tables import load_catalog  # noqa: E402


class _Knight(CardClassifier):
    def identify(self, image) -> str | None:
        return "knight"


class OwnEvolutionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_catalog(str(ROOT / "configs/cards.yaml"))
        self.required = self.catalog.evo_map()["knight"]
        self.image = np.zeros((64, 54, 3), np.uint8)

    def _after_plays(self, **kwargs):
        hud = HudReader(self.catalog, _Knight(), **kwargs)
        for _ in range(self.required):
            hud.note_play("knight")
        return hud.read_slot(self.image, 0)

    def test_unequipped_card_never_becomes_ready(self) -> None:
        for kwargs in ({}, {"evo_cycles": {}}):
            slot = self._after_plays(**kwargs)
            self.assertFalse(slot.evolution_ready)
            self.assertEqual(slot.evolution_charges, 0)
            self.assertIsNone(slot.evolution_required)

    def test_equipped_card_charges(self) -> None:
        slot = self._after_plays(evo_cycles={"knight": self.required})
        self.assertTrue(slot.evolution_ready)
        self.assertEqual(slot.evolution_required, self.required)

    def test_the_card_art_decides_when_it_can_be_seen(self) -> None:
        import cv2

        from cr_agent.perception.auto_deck import LIVE_FOLDER, AutoDeckClassifier
        from cr_agent.perception.hud_reader import LiveCardClassifier

        def art(name):
            return cv2.cvtColor(cv2.imread(str(LIVE_FOLDER / f"{name}.png")), cv2.COLOR_BGR2RGB)

        def grey(image):
            return np.repeat(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2) // 2 + 60

        for reader in (LiveCardClassifier(("cannon", "zap"), CardClassifier()), AutoDeckClassifier(CardClassifier())):
            hud = HudReader(self.catalog, reader, {"cannon": 2})
            for plain, evolved in ((art("cannon"), art("cannon__evo")), (grey(art("cannon")), grey(art("cannon__evo")))):
                # 場上的進化加農砲會被認成普通加農砲，只數出牌次數就永遠不會歸零。
                for _ in range(3):
                    hud.note_play("cannon", False)
                slot = hud.read_slot(plain, 0)
                self.assertEqual((slot.name, slot.evolution_ready, slot.evolution_charges), ("cannon", False, 0))
                slot = hud.read_slot(evolved, 0)
                self.assertEqual((slot.name, slot.evolution_ready, slot.evolution_charges), ("cannon", True, 2))
            self.assertFalse(HudReader(self.catalog, reader).read_slot(art("cannon__evo"), 0).evolution_ready)


if __name__ == "__main__":
    unittest.main()
