"""單位的血量：等級牌右邊的血條。"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Humanizer
from cr_agent.exec.input_driver import RecordingDriver
from cr_agent.loop.engine import Engine
from cr_agent.perception.badge import Badge, find_badges
from cr_agent.perception.capture import Frame
from cr_agent.perception.detector import Detection
from cr_agent.perception.unit_tracker import UnitTracker
from cr_agent.policy.base import WaitPolicy
from cr_agent.state.schemas import UnitState
from cr_agent.state.tables import load_arena, load_catalog

BARS = Path(__file__).resolve().parent / "fixtures" / "unit_health_bars.png"
# 實機畫面剪下來的血條，由上往下。數字是用眼睛量的。
SEEN = (
    ("enemy", 0.70),  # 法師
    ("ally", 0.47),  # 巨人，血條比較長，畫面被爆炸染紅
    ("enemy", 0.80),  # 亡靈，血條最短，位置比牌子中心高
    ("enemy", 0.86),  # 迷你皮卡，受傷時閃成粉紅色
    ("ally", 0.19),  # 瓦基麗，右邊是河上的影子，顏色和血條的暗底很像
    ("enemy", 0.64),  # 巨人
    ("ally", 0.03),  # 瓦基麗，快沒血了
    ("enemy", 0.86),  # 火槍手，受傷時閃成白色
    ("ally", 1.0),  # 哥布林牢籠，滿血也有血條
    ("enemy", 1.0),  # 沒受過傷，只有牌
    ("enemy", None),  # 右端被別人的牌擋住，分不出血條多長
)


def crop(index):
    """牌子中心在剪圖的 (20, 20)。"""
    strip = cv2.imread(str(BARS))[:, :, ::-1]
    return strip[index * 40 : index * 40 + 40]


def screen(index, x=200, y=600):
    image = np.zeros((1280, 720, 3), np.uint8)
    image[y - 20 : y + 20, x - 20 : x + 80] = crop(index)
    return image


@pytest.mark.parametrize("index", range(len(SEEN)))
def test_health_is_read_from_the_bar_beside_the_badge(index):
    side, health = SEEN[index]
    badge = min(find_badges(screen(index)), key=lambda one: abs(one.x - 200) + abs(one.y - 600))
    assert (badge.side, abs(badge.x - 200) <= 3, abs(badge.y - 600) <= 3) == (side, True, True)
    if health is None:
        assert badge.health is None
    else:
        assert badge.health == pytest.approx(health, abs=0.03)


def test_a_bar_cut_off_by_the_edge_of_the_screen_is_not_guessed():
    image = np.zeros((1280, 720, 3), np.uint8)
    image[580:620, 678:720] = crop(1)[:, :42]
    for badge in find_badges(image):
        assert badge.health is None or badge.health == 1.0


def unit(hp=None, x=5.0):
    return UnitState("knight", "unit", "enemy", x, 15.0, hp_ratio=hp, bbox=(0.3, 0.5, 0.06, 0.05))


def test_the_last_reading_stays_while_the_bar_is_covered():
    tracker = UnitTracker()

    def look(*badges):
        tracker.update([unit()])
        return tracker.follow(badges, lambda seen, dx, dy: seen)[0].hp_ratio

    assert look() is None
    assert look(Badge("enemy", 230.0, 632.0, 1.0)) == 1.0
    assert look(Badge("enemy", 220.0, 632.0, 0.4)) == 0.4
    assert look(Badge("enemy", 220.0, 632.0, None)) == 0.4
    assert look() == 0.4
    assert look(Badge("enemy", 220.0, 632.0, 0.1)) == 0.1


def test_health_does_not_jump_back_up_for_a_moment():
    tracker = UnitTracker()

    def look(health):
        tracker.update([unit()])
        return tracker.follow([Badge("enemy", 220.0, 632.0, health)], lambda seen, dx, dy: seen)[0].hp_ratio

    assert [look(health) for health in (0.5, 1.0, 1.0, 0.45, 1.0, None, 0.45, 0.47)] == [
        0.5, 0.5, 0.5, 0.45, 0.45, 0.45, 0.45, 0.47,
    ]
    # 一直都是滿的，就是舊的死了、同一處又放下一隻。
    assert [look(1.0) for _ in range(3)] == [0.47, 0.47, 1.0]


def test_a_nearly_dead_unit_keeps_its_health_after_being_covered():
    tracker = UnitTracker()

    def look(seen, *badges):
        tracker.update(seen)
        return [one.hp_ratio for one in tracker.follow(badges, lambda one, dx, dy: one)]

    assert look([unit()], Badge("enemy", 220.0, 632.0, 0.1)) == [0.1]
    assert look([unit()]) == [0.1]  # 牌先被擋住
    look([])  # 接著整隻被擋住
    assert look([unit()]) == [0.1]


class OneKnight:
    faint = ()

    def detect(self, frame):
        # 牌在框的正上方。
        return [Detection("knight", "unit", "enemy", 0.8, 205 / 720, 660 / 1280, (185 / 720, 607 / 1280, 40 / 720, 53 / 1280))]


@pytest.mark.parametrize("index, health", ((0, 0.70), (9, 1.0), (None, 1.0)))
def test_the_policy_always_gets_a_number(index, health):
    """模型把「沒有血量」當成快死了；看不到血條的單位要當成沒受過傷。"""
    catalog = load_catalog("configs/cards.yaml")
    engine = Engine(
        BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table()), WaitPolicy(), catalog,
        load_arena("configs/arena_calibration.yaml"), detector=OneKnight(), humanizer=Humanizer(), driver=RecordingDriver(),
    )
    image = np.full((1280, 720, 3), 60, np.uint8) if index is None else screen(index)
    engine._hold_battle = lambda *_args, **_kwargs: "battle"
    for elapsed in (10.0, 10.3):
        seen = engine.tick_frame(Frame(image, 720, 1280, elapsed), elapsed).state.units
    assert [one.name for one in seen] == ["knight"] and seen[0].hp_ratio == pytest.approx(health, abs=0.03)
