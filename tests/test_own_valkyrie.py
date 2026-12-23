from pathlib import Path

import cv2
import numpy as np
import pytest

from cr_agent.perception.own_valkyrie import add_own_valkyries, find_own_valkyries

FIXTURES = Path(__file__).parent / "fixtures"
DECK = ("minions", "skeletons", "goblin_cage", "arrows", "fireball", "giant", "musketeer", "valkyrie")


def screen(name: str) -> np.ndarray:
    """實機截圖切片貼到沙地色的整張畫面上，中心在 (165, 455)。"""
    patch = cv2.cvtColor(cv2.imread(str(FIXTURES / name)), cv2.COLOR_BGR2RGB)
    image = np.full((1280, 720, 3), (222, 170, 95), dtype=np.uint8)
    image[405:505, 115:215] = patch
    return image


def test_our_blue_valkyrie_is_found():
    (found,) = find_own_valkyries(screen("own_valkyrie.png"))
    assert (found.name, found.side, found.category) == ("valkyrie", "ally", "unit")
    assert found.foot_x_norm * 720 == pytest.approx(165, abs=6)
    assert found.foot_y_norm * 1280 == pytest.approx(482, abs=10)


def test_enemy_red_valkyrie_is_not_ours():
    assert find_own_valkyries(screen("enemy_valkyrie.png")) == []


def test_only_added_when_the_deck_has_her_and_not_twice():
    image = screen("own_valkyrie.png")
    once = add_own_valkyries([], image, DECK)
    assert len(once) == 1
    assert add_own_valkyries(once, image, DECK) == once
    assert add_own_valkyries([], image, DECK[:-1] + ("knight",)) == []
    assert add_own_valkyries([], image, ()) == []
