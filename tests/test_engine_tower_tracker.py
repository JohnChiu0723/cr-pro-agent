from types import SimpleNamespace

import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.loop.engine import Engine
from cr_agent.perception.hp_reader import estimate_tower_abs_hp
from cr_agent.perception.tower_bar import _BARS
from cr_agent.state.tables import ArenaCalibration


def _engine():
    calibration = ArenaCalibration(
        roi=(0, 0, 720, 1280),
        slots=((0, 0),) * 4,
        next_slot=(0, 0),
        anchors={},
        tower_rois={"ally_left": (146, 793, 223, 796)},
        tower_level=11,
    )
    return Engine(BeliefEngine({}), object(), calibration=calibration, detector=object(), pace=False)


def _half_ally_left():
    image = np.full((1280, 720, 3), 30, dtype=np.uint8)
    x0, x1, y0, y1 = _BARS["ally_left"]
    width = x1 - x0
    image[y0:y1, x0:x1] = (58, 62, 113)
    image[y0:y1, x0 : x0 + width // 2] = (45, 101, 230)
    return image


def test_engine_reads_synthetic_half_health_tower_and_reset_clears_tracker():
    engine = _engine()
    towers = engine._read_towers(SimpleNamespace(image=_half_ally_left()), 1.0)
    ratio = towers["ally_left"].hp_ratio
    assert ratio == pytest.approx(41 / 80)
    assert towers["ally_left"].hp == estimate_tower_abs_hp(ratio, "ally_left", 11)

    engine.tower_bar_tracker.update(1.0, _half_ally_left())
    engine.reset_match()
    assert engine.tower_bar_tracker.update(1.1, np.full((1280, 720, 3), 30, dtype=np.uint8))["ally_left"] is None
