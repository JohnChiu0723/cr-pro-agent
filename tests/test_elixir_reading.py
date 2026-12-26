"""聖水條讀數：刻度要對準 0 到 10，選中手牌時的費用白框不能讓讀數停在費用。"""

from pathlib import Path

import numpy as np
import pytest

from cr_agent.perception.hud_reader import elixir_from_image
from cr_agent.perception.hp_reader import crop
from cr_agent.state.tables import load_arena

ROOT = Path(__file__).resolve().parents[1]
PINK, TROUGH, WHITE = (210, 35, 215), (5, 45, 110), (250, 250, 250)
START, SEGMENT = 195, 50  # 720×1280 畫面上，聖水條的 0 與每一格的寬度


def _read(elixir, selected_cost=None):
    image = np.zeros((1280, 720, 3), np.uint8)
    image[1236:1268, START:START + 10 * SEGMENT] = TROUGH
    image[1230:1270, 145:190] = PINK  # 左邊的聖水滴不算在條內
    image[1236:1268, START:START + elixir * SEGMENT] = PINK
    if selected_cost is not None:
        edge = START + selected_cost * SEGMENT
        image[1236:1268, edge - 4:edge] = WHITE
    return elixir_from_image(crop(image, load_arena(str(ROOT / "configs/arena_calibration.yaml")).elixir_roi)) or 0.0


@pytest.mark.parametrize("elixir", range(11))
def test_whole_elixir_reads_as_itself(elixir):
    assert _read(elixir) == elixir


@pytest.mark.parametrize("elixir, cost", [(5, 3), (9, 3), (10, 5), (7, 1)])
def test_the_selected_cards_cost_outline_is_not_the_elixir(elixir, cost):
    assert _read(elixir, cost) == elixir
