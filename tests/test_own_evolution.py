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


if __name__ == "__main__":
    unittest.main()
