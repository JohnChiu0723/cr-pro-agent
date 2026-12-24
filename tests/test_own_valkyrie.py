from pathlib import Path

import cv2
import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.loop import engine
from cr_agent.perception.capture import Frame
from cr_agent.perception.detector import MockDetector
from cr_agent.perception.own_valkyrie import find_own_valkyries, with_own_valkyries
from cr_agent.state.schemas import wait_action
from cr_agent.state.tables import load_arena

FIXTURES = Path(__file__).parent / "fixtures"
DECK = ("minions", "skeletons", "goblin_cage", "arrows", "fireball", "giant", "musketeer", "valkyrie")


class Waits:
    def choose(self, state):
        return wait_action()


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


def test_half_hidden_she_is_found_only_where_she_should_be():
    """部署時鐘蓋住裙子時，單看畫面分不出來；剛在這裡放下她，就認得出來。"""
    image = screen("own_valkyrie_clock.png")
    assert find_own_valkyries(image) == find_own_valkyries(image, [(400, 430)]) == []
    (found,) = find_own_valkyries(image, [(175, 440)])
    assert found.foot_x_norm * 720 == pytest.approx(165, abs=6)
    assert found.foot_y_norm * 1280 == pytest.approx(484, abs=10)
    assert find_own_valkyries(screen("enemy_valkyrie.png"), [(165, 430)]) == []
    assert len(find_own_valkyries(screen("own_valkyrie.png"), [(165, 430)])) == 1


def test_she_is_not_added_twice():
    found = find_own_valkyries(screen("own_valkyrie.png"))
    assert with_own_valkyries([], found) == found
    assert with_own_valkyries(found, found) == found


@pytest.mark.parametrize(("deck", "expected"), [(DECK, 1), (DECK[:-1] + ("knight",), 0), ((), 0)])
def test_the_engine_adds_her_only_when_the_deck_has_her(deck, expected, monkeypatch):
    monkeypatch.setattr(engine, "is_settlement_screen", lambda image: False)
    monkeypatch.setattr(engine, "detect_screen_state", lambda image, settlement: "battle")
    playing = engine.Engine(
        BeliefEngine({}), Waits(), calibration=load_arena("configs/arena_calibration.yaml"), detector=MockDetector(),
        execute=False, bc_weights=None, pure_model=True, own_deck=deck,
    )
    state = playing.tick_frame(Frame(screen("own_valkyrie.png"), 720, 1280, 0.0), 10.0).state
    assert [unit.name for unit in state.units] == ["valkyrie"] * expected
