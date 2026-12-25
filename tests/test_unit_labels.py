"""給模型看的單位要和訓練時同一套標法：會飛的、建築、覺醒的各自分開，飛行中的法術不算單位。"""

import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Humanizer
from cr_agent.exec.input_driver import RecordingDriver
from cr_agent.loop.engine import BUILDING_FRONT, Engine
from cr_agent.perception.capture import Frame
from cr_agent.perception.detector import Detection, specs_from_names
from cr_agent.policy.base import WaitPolicy
from cr_agent.state.tables import load_arena, load_catalog


class Shows:
    """每一幀依序看到這些類別，都在同一處。"""

    faint = ()

    def __init__(self, *frames):
        self.frames = iter(frames)

    def detect(self, _frame):
        found = []
        for spec in specs_from_names(next(self.frames)):
            name, evolved = spec.name.removeprefix("enemy_").removeprefix("evo_"), spec.category == "evolution"
            found.append(Detection(name, spec.category, "enemy", 0.8, 205 / 720, 600 / 1280,
                                   (185 / 720, 547 / 1280, 40 / 720, 53 / 1280), evolved=evolved, air=spec.air))
        return found


def seen_by_the_policy(*frames):
    catalog = load_catalog("configs/cards.yaml")
    engine = Engine(
        BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table()), WaitPolicy(), catalog,
        load_arena("configs/arena_calibration.yaml"), detector=Shows(*frames), humanizer=Humanizer(), driver=RecordingDriver(),
    )
    engine._hold_battle = lambda *_args, **_kwargs: "battle"
    image = np.full((1280, 720, 3), 60, np.uint8)
    for number in range(len(frames)):
        elapsed = 10.0 + 0.3 * number
        yield engine.tick_frame(Frame(image, 720, 1280, elapsed), elapsed).state.units


def labels(*frames):
    return [[(unit.name, unit.category, unit.air) for unit in look] for look in seen_by_the_policy(*frames)]


@pytest.mark.parametrize("name, category, air", (
    ("knight", "unit", False), ("minions", "unit", True), ("bats", "unit", True), ("skeleton_dragons", "unit", True),
    ("goblin_cage", "building", False), ("inferno_tower", "building", False), ("tesla", "building", False),
))
def test_flying_units_and_buildings(name, category, air):
    assert labels([f"enemy_{name}"]) == [[(name, category, air)]]


@pytest.mark.parametrize("name", ("fireball", "arrows", "rocket", "poison", "barbarian_barrel"))
def test_spells_are_not_units(name):
    assert labels([f"enemy_{name}"], ["enemy_knight"]) == [[], [("knight", "unit", False)]]


def test_evolution_needs_most_of_the_frames():
    normal, evolved = ["enemy_tesla"], ["enemy_evo_tesla"]
    looks = labels(normal, evolved, normal, evolved, evolved, evolved)
    assert [look[0][1] for look in looks] == ["building"] * 4 + ["evolution"] * 2


def test_evolved_flying_unit_still_flies():
    assert labels(["enemy_evo_minions"]) == [[("minions", "evolution", True)]]


@pytest.mark.parametrize("name, higher", (
    ("goblin_cage", BUILDING_FRONT), ("minions", -0.7), ("mega_minion", 0.0), ("baby_dragon", -1.0), ("evo_minions", -0.7),
))
def test_tile_under_the_same_box(name, higher):
    """同一個框：建築的中心在框底後方，飛行單位則在框底下方的地面上。"""
    [[knight]], [[other]] = seen_by_the_policy(["enemy_knight"]), seen_by_the_policy([f"enemy_{name}"])
    assert (other.x, other.y) == pytest.approx((knight.x, knight.y + higher))
