import unittest

from cr_agent.policy.firstlight_adapter import _physical_mask_for


def mask(card, *destroyed, kind="building"):
    return _physical_mask_for(card_name=card, card_kind=kind, ready=True, state=None, destroyed=frozenset(destroyed))


class BuildingFootprintTest(unittest.TestCase):
    """Cannon placements of 86 live matches: which cells the game accepted and which it moved away from."""

    def test_cells_the_game_kept(self):
        for x, y in ((8, 9), (9, 9), (8, 10), (7, 9), (11, 8), (6, 8), (9, 11), (8, 13), (1, 2)):
            self.assertTrue(mask("cannon")[y][x], (x, y))

    def test_cells_the_game_moved(self):
        for x, y in ((1, 8), (17, 1), (8, 14), (1, 14), (16, 14), (0, 8), (9, 5), (12, 8), (14, 8), (17, 8)):
            self.assertFalse(mask("cannon")[y][x], (x, y))

    def test_a_fallen_tower_opens_its_side_but_not_the_edge_of_it(self):
        cells = mask("cannon", "left")
        self.assertTrue(cells[19][4])
        self.assertFalse(cells[19][8])  # Its right column would stand in the closed half.
        self.assertFalse(cells[19][12])

    def test_small_buildings_and_troops_keep_their_cells(self):
        self.assertTrue(mask("tesla")[14][8])
        self.assertTrue(mask("knight", kind="troop")[14][8])


if __name__ == "__main__":
    unittest.main()
