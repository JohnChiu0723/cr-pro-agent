"""英雄技能：讀得到按鈕、聖水夠才給模型選、按在按鈕上、按過先扣聖水。時機由模型決定。"""

from __future__ import annotations

import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Humanizer
from cr_agent.exec.input_driver import RecordingDriver
from cr_agent.loop.engine import ABILITY_SHOWS_BY_S, Engine, Observation
from cr_agent.perception.ability_button import CENTRE, FOLDER, ability_ready
from cr_agent.state.schemas import ActionCommand, CardSlot, UnitState, ability_action, wait_action
from cr_agent.state.tables import load_arena

HAND = tuple(CardSlot(i, name, cost, True) for i, (name, cost) in enumerate(
    (("zap", 2), ("skeletons", 1), ("cannon", 3), ("hog_rider", 4))))
MUSKETEER = UnitState("musketeer", "unit", "ally", 9.0, 9.0, hp_ratio=1.0, track_id=7)


def screen(look=None, shade=1.0):
    import cv2

    image = np.full((1280, 720, 3), 90, np.uint8)
    if look is not None:
        button = cv2.imread(str(FOLDER / f"musketeer_{look}.png"))[:, :, ::-1] * shade
        x, y = CENTRE
        image[y - 35:y + 35, x - 35:x + 35] = button.astype(np.uint8)
    return image


def test_only_the_lit_button_counts():
    assert ability_ready(screen("ready"), "musketeer")
    assert not ability_ready(screen("grey"), "musketeer")
    assert not ability_ready(screen(), "musketeer")
    assert not ability_ready(screen("ready", shade=0.4), "musketeer")  # 正在淡出
    assert not ability_ready(None, "musketeer")
    assert not ability_ready(np.zeros((900, 500, 3), np.uint8), "musketeer")


class PressesWhenOffered:
    def __init__(self):
        self.seen = []

    def choose(self, state):
        self.seen.append(state)
        return ability_action("musketeer") if state.abilities else wait_action()


def engine_with(policy, driver):
    return Engine(
        BeliefEngine({}), policy, calibration=load_arena("configs/arena_calibration.yaml"), detector=object(),
        humanizer=Humanizer(), driver=driver, execute=True, pace=False, bc_weights=None, pure_model=True,
    )


def seen_at(t, elixir, ability="musketeer"):
    return Observation(t, elixir, HAND, units=(MUSKETEER,), ability=ability)


def test_the_press_lands_on_the_button_and_is_paid_for():
    policy, driver = PressesWhenOffered(), RecordingDriver()
    engine = engine_with(policy, driver)
    result = engine.tick_observation(seen_at(10.0, 6.0))
    assert result.action.kind == "ability" and result.gesture is not None
    button = policy.seen[0].abilities[0]
    assert (button.name, button.slot, button.ready, button.track_id) == ("musketeer", 0, True, 7)
    down, up = driver.sent[0].samples
    assert down.pressed and not up.pressed
    assert abs(down.x - CENTRE[0]) <= 4 and abs(down.y - CENTRE[1]) <= 4
    # 畫面還沒跟上：聖水先扣 3，按鈕還亮著也不重複按。
    engine.tick_observation(seen_at(10.2, 6.0))
    assert policy.seen[1].own_elixir == pytest.approx(3.1, abs=0.1)
    assert policy.seen[1].abilities == () and len(driver.sent) == 1


def test_a_press_that_did_not_register_can_be_chosen_again():
    policy = PressesWhenOffered()
    driver = RecordingDriver()
    engine = engine_with(policy, driver)
    engine.tick_observation(seen_at(10.0, 6.0))
    engine.tick_observation(seen_at(10.2 + ABILITY_SHOWS_BY_S, 6.4))
    assert len(driver.sent) == 2


def test_not_offered_without_elixir_or_button():
    policy, driver = PressesWhenOffered(), RecordingDriver()
    engine = engine_with(policy, driver)
    engine.tick_observation(seen_at(10.0, 2.0))
    engine.tick_observation(seen_at(10.3, 6.0, ability=None))
    assert [state.abilities for state in policy.seen] == [(), ()] and driver.sent == []


def test_an_ability_command_needs_its_hero():
    with pytest.raises(ValueError):
        ActionCommand("ability")
