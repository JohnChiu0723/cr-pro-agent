"""固定考題：辨識模型有把握的敵方單位，不管牌子認不認得出來，都要送到模型手上。每一張卡都考。"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Humanizer
from cr_agent.exec.input_driver import RecordingDriver
from cr_agent.loop.engine import Engine
from cr_agent.perception.badge import find_badges
from cr_agent.perception.capture import Frame
from cr_agent.perception.detector import Detection
from cr_agent.perception.unit_tracker import SURE_CONFIDENCE
from cr_agent.policy.base import WaitPolicy
from cr_agent.state.tables import load_arena, load_catalog

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_catalog(ROOT / "configs" / "cards.yaml")
CARDS = sorted(
    name for name in yaml.safe_load((ROOT / "configs" / "cards.yaml").read_text(encoding="utf-8"))["cards"]
    if CATALOG.get(name) is not None and CATALOG.get(name).kind in ("troop", "building")
)
DECK = ("arrows", "fireball", "giant", "goblin_cage", "minions", "musketeer", "skeletons", "valkyrie")
GOLD = cv2.imread(str(FIXTURES / "gold_badges.png"))[:, :, ::-1]
WHITE = cv2.imread(str(FIXTURES / "unit_health_bars.png"))[:, :, ::-1]


def enemy(name, x, y, confidence=0.9, evolved=False):
    return Detection(name, "unit", "enemy", confidence, x / 720, y / 1280,
                     ((x - 25) / 720, (y - 60) / 1280, 50 / 720, 60 / 1280), evolved=evolved)


class Shows:
    faint = ()

    def detect(self, _frame):
        return self.now


@pytest.fixture(scope="module")
def play():
    def run(*looks):
        """每一幀給（偵測結果, 畫面），回傳模型每一幀看到的敵方單位名稱。"""
        shows = Shows()
        engine = Engine(
            BeliefEngine(CATALOG.costs(), CATALOG.evo_map(), CATALOG.crown_table()), WaitPolicy(), CATALOG,
            load_arena(ROOT / "configs" / "arena_calibration.yaml"), detector=shows, humanizer=Humanizer(),
            driver=RecordingDriver(), own_deck=DECK,
        )
        engine._hold_battle = lambda *_args, **_kwargs: "battle"
        out = []
        for number, (found, image) in enumerate(looks):
            shows.now, elapsed = found, 10.0 + 0.3 * number
            state = engine.tick_frame(Frame(image, 720, 1280, elapsed), elapsed).state
            out.append([unit.name for unit in state.units if unit.side == "enemy"])
        return out
    return run


def field():
    return np.full((1280, 720, 3), 60, np.uint8)


def army():
    """四隻牌子清楚的敵人，讓程式開始相信「敵人都有牌」。"""
    image, units = field(), []
    for x in (100, 250, 400, 550):
        image[300 - 20 : 300 + 20, x - 20 : x + 80] = WHITE[9 * 40 : 10 * 40]
        units.append(enemy("knight", x + 6, 367))
    return units, image


def test_the_army_has_badges():
    assert len([badge for badge in find_badges(army()[1]) if badge.side == "enemy"]) == 4


@pytest.mark.parametrize("evolved", (False, True))
@pytest.mark.parametrize("name", CARDS)
def test_a_confident_unit_without_a_readable_badge_reaches_the_policy(play, name, evolved):
    units, image = army()
    late = [*units, enemy(name, 360, 700, SURE_CONFIDENCE + 0.05, evolved)]
    looks = play((units, image), (units, image), (late, image), (late, image))
    assert name in looks[2] and name in looks[3]


def test_faint_scenery_without_a_badge_is_still_dropped(play):
    # 開場「敵方」字幕底下的皇冠，曾以 0.4 到 0.6 的信心被認成炸彈塔。
    units, image = army()
    late = [*units, enemy("bomb_tower", 360, 380 + 320, 0.55)]
    assert "bomb_tower" not in play((units, image), (units, image), (late, image))[2]


def test_a_walking_unit_is_not_scenery_even_when_unsure(play):
    units, image = army()
    steps = [([*units, enemy("prince", 360, 600 + 40 * step, 0.5)], image) for step in range(5)]
    assert "prince" in play((units, image), (units, image), *steps)[-1]


@pytest.mark.parametrize("index", range(6))
def test_gold_digits_are_badges(index):
    image = field()
    image[580:620, 180:280] = GOLD[index * 40 : index * 40 + 40]
    found = [badge for badge in find_badges(image) if abs(badge.x - 200) <= 3 and abs(badge.y - 600) <= 3]
    assert [badge.side for badge in found] == ["enemy"]
