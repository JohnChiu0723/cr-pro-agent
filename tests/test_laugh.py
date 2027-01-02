"""隨機發大笑：挑不忙的時候、選單開著不出牌、沒看到大笑不點第二下、出錯只關表情。"""

from __future__ import annotations

import random
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.exec.humanizer import Humanizer
from cr_agent.loop import engine as engine_module
from cr_agent.loop.engine import Engine
from cr_agent.loop.laugh import (
    BUBBLE, BUTTON, BUTTON_LOOK_AT, CALM_S, CLOSE_TAPS, COVERED, FIRST_S, GAP_S, MAX_FAILS, Laugh, button_shown, find_face, load_face, quiet, words_shown,
)
from cr_agent.perception.capture import Frame
from cr_agent.state.schemas import CardSlot, UnitState, play_action, wait_action
from cr_agent.state.tables import load_arena
from scripts.auto_battle import child_command
from scripts.run_live import build_parser, laugh_sender

LAUGH_AT = (576, 949)
FIXTURES = Path(__file__).parent / "fixtures"
FACE = np.random.default_rng(3).integers(0, 255, (60, 70, 3), np.uint8)


class Game:
    """會打開、關上選單的假遊戲；兼當觸控。"""

    def __init__(self, opens=True, face=True, broken=False, closes=True, camp=False):
        import cv2

        self.bubble = None if camp else cv2.imread(str(BUBBLE))[:, :, ::-1]
        self.opens, self.face, self.broken, self.closes = opens, face, broken, closes
        self.open, self.taps, self.laughs, self.cards_hit = False, [], 0, 0

    def send(self, gesture, pace=True):
        if self.broken:
            raise OSError("touch")
        x, y = gesture.samples[0].x, gesture.samples[0].y
        self.taps.append((x, y))
        if abs(x - BUTTON[0]) < 30 and abs(y - BUTTON[1]) < 30:
            self.open = self.opens and not (self.open and self.closes)
        elif self.open and self.face and abs(x - LAUGH_AT[0]) < 30 and abs(y - LAUGH_AT[1]) < 30:
            self.open, self.laughs = False, self.laughs + 1
        elif y > 1060:
            self.cards_hit += 1

    def screen(self, shade=90):
        image = np.full((1280, 720, 3), shade, np.uint8)
        if self.open:
            for x in (150, 340, 530):
                for y in (1081, 1149):
                    image[y:y + 50, x:x + 180] = 255
            if self.face:
                x, y = LAUGH_AT[0] - 35, LAUGH_AT[1] - 30
                image[y:y + 60, x:x + 70] = FACE
        elif self.bubble is not None:
            high, wide = self.bubble.shape[:2]
            x, y = BUTTON_LOOK_AT
            image[y:y + high, x:x + wide] = self.bubble
        return image


def sender(face=FACE, **options):
    return Laugh(face, random.Random(1), log=lambda text: None, **options)


def ready(laugh):
    """時間到了，也已經平靜夠久。"""
    laugh._due, laugh._calm_since = 0.0, -CALM_S


def run(laugh, game, start=0.0, seconds=200.0, calm=lambda t: True):
    """照實機約每 0.13 秒一張畫面跑；回傳每次點的時間。"""
    times, t = [], start
    while t < start + seconds:
        spot = laugh.next_tap(t, game.screen(), calm(t))
        if spot is not None:
            times.append(t)
            game.send(Humanizer(random.Random(0)).tap(spot, reaction_s=0.0))
        t += 0.13
    return times


def test_laughs_at_random_times_with_two_taps_each():
    laugh, game = sender(), Game()
    times = run(laugh, game)
    assert game.laughs == laugh.sent >= 3 and len(times) == 2 * game.laughs
    assert FIRST_S[0] <= times[0] <= FIRST_S[1] + 0.2
    gaps = np.diff(times[::2])
    assert (gaps >= GAP_S[0]).all() and (gaps <= GAP_S[1] + 1).all() and np.ptp(gaps) > 1
    assert not game.open and not laugh.busy


def corner(name):
    """真實畫面的左下角（x 0 到 130、y 1030 到 1150），放回原來的位置。"""
    import cv2

    image = np.zeros((1280, 720, 3), np.uint8)
    image[1030:1150, :130] = cv2.imread(str(FIXTURES / f"emote_button_{name}.png"))[:, :, ::-1]
    return image


def test_the_button_is_recognised_where_a_real_match_shows_it():
    real = corner("battle")
    assert button_shown(real)
    assert not button_shown(np.roll(real, 2, axis=0))  # 位置差 2 像素就認不出來，樣板要放對地方
    assert not button_shown(corner("camp"))
    x, y = BUTTON
    assert (real[y - 4:y + 4, x - 4:x + 4].min(axis=-1) < 60).any()  # 點的是泡泡中間的三個點


def test_only_the_laugh_is_found_in_a_real_menu():
    import cv2

    menu = np.full((1280, 720, 3), 90, np.uint8)
    menu[740:1216, 100:715] = cv2.imread(str(FIXTURES / "emote_menu.png"))[:, :, ::-1]
    assert words_shown(menu) and not button_shown(menu)
    x, y = find_face(menu, load_face())
    assert abs(x - 568) <= 1 and abs(y - 847) <= 1
    menu[780:890, 510:625] = 90  # 其他七個表情，包含也在笑的國王，都不能當成大笑
    assert find_face(menu, load_face()) is None


def test_cards_come_back_even_if_the_bubble_looks_different_after_a_laugh():
    laugh, game = sender(), Game()
    bubble, held = game.bubble, 0.0
    for step in range(1500):
        t = step * 0.13
        if game.laughs and not game.open:
            game.bubble = None
            held += 0.13 * laugh.busy
        spot = laugh.next_tap(t, game.screen(), True)
        if spot is not None:
            game.send(Humanizer(random.Random(0)).tap(spot, reaction_s=0.0))
    assert game.laughs == 1 and len(game.taps) == 2 and held < 0.6 and not laugh.off
    game.bubble = bubble
    assert run(laugh, game, start=200.0, seconds=30.0)


def test_never_taps_where_training_camp_has_its_leave_button():
    laugh, game = sender(), Game(camp=True)
    assert not button_shown(game.screen())
    assert run(laugh, game) == []


def test_without_a_face_it_records_the_menu_once_and_closes_it(tmp_path):
    laugh, game = sender(None, record_to=tmp_path / "emote"), Game()
    times = run(laugh, game)
    assert len(times) == 2 and not game.open and not laugh.busy and game.laughs == 0
    assert times[1] - times[0] < 1.0
    for thread in threading.enumerate():
        if thread is not threading.main_thread() and not thread.daemon:
            thread.join(5)
    assert len(list((tmp_path / "emote").glob("menu_*.png"))) >= 3


def test_recording_does_not_tap_again_when_the_menu_did_not_open():
    laugh, game = sender(None), Game(opens=False)
    assert len(run(laugh, game)) == 1 and laugh.off and not laugh.busy


def test_waits_for_a_calm_moment():
    laugh, game = sender(), Game()
    assert run(laugh, game, calm=lambda t: t > 120)[0] > 120
    enemy = UnitState("knight", "unit", "enemy", 9.0, 12.0)
    assert quiet((), 2.0) and not quiet((), 3.0) and not quiet((enemy,), 2.0)
    assert quiet((UnitState("knight", "unit", "enemy", 9.0, 25.0),), 2.0)


def test_one_glimpse_without_enemies_is_not_calm():
    laugh, game = sender(), Game()
    assert run(laugh, game, calm=lambda t: t % 1.0 < 0.5) == []  # 爆炸蓋住敵人時，會有一瞬間看不到
    assert run(laugh, game, start=200.0, calm=lambda t: t > 300)[0] >= 300 + CALM_S


def test_no_second_tap_when_the_menu_does_not_open():
    laugh, game = sender(), Game(opens=False)
    run(laugh, game)
    assert len(game.taps) == MAX_FAILS and laugh.off and not laugh.busy


def test_a_menu_without_the_laugh_is_closed_and_nothing_else_is_tapped():
    laugh, game = sender(), Game(face=False)
    run(laugh, game)
    assert laugh.off and not laugh.busy and not game.open and game.laughs == 0
    assert all(abs(x - BUTTON[0]) <= 4 and abs(y - BUTTON[1]) <= 4 for x, y in game.taps)


def test_the_covered_part_shows_the_screen_from_before():
    laugh, game = sender(), Game()
    ready(laugh)
    assert laugh.clear_view(before := game.screen(50), 0.0) is before
    assert laugh.next_tap(0.0, before, True) == BUTTON and laugh.busy
    game.open = True
    now = game.screen(120)
    seen = laugh.clear_view(now, 0.1)
    assert words_shown(now) and not words_shown(seen)
    for left, top, right, bottom in COVERED:
        assert (seen[top:bottom, left:right] == before[top:bottom, left:right]).all()
    assert (seen[1220:] == 120).all() and (seen[:700] == 120).all() and (seen[1140:, :120] == 120).all()
    assert (now[1000, 50] == 120).all()


def test_a_menu_that_opens_late_is_closed_before_any_card():
    laugh, game = sender(), Game(opens=False)
    ready(laugh)
    times = run(laugh, game, seconds=3.0)
    assert len(times) == 1 and not laugh.busy
    game.open = game.opens = True
    shown = game.screen()
    assert laugh.clear_view(shown, 3.0) is not shown and laugh.busy
    assert laugh.next_tap(3.0, shown, False) == BUTTON
    game.open = False
    assert laugh.next_tap(3.2, game.screen(), False) is None and not laugh.busy


def test_a_menu_that_never_closes_does_not_block_cards_forever():
    laugh, game = sender(), Game(face=False, closes=False)
    times = run(laugh, game, seconds=120)
    assert len(times) == 1 + len(CLOSE_TAPS) and laugh.off and not laugh.busy
    laugh.clear_view(game.screen(), 121.0)
    assert not laugh.busy


class Policy:
    plays = False
    forgotten = 0

    def not_played(self):
        self.forgotten += 1

    def choose(self, state):
        return play_action(3, 9.0, 12.0) if self.plays else wait_action()


@pytest.fixture
def battle(monkeypatch):
    monkeypatch.setattr(engine_module, "detect_screen_state", lambda *a: "battle")
    monkeypatch.setattr(engine_module, "is_settlement_screen", lambda *a: False)
    hand = tuple(CardSlot(i, name, cost, True) for i, (name, cost) in enumerate(
        (("zap", 2), ("skeletons", 1), ("cannon", 3), ("hog_rider", 4))))

    def build(game, laugh, elixir=2.0):
        seen = []
        detector = SimpleNamespace(detect=lambda frame: seen.append(frame.image) or [])
        engine = Engine(
            BeliefEngine({}), Policy(), calibration=load_arena("configs/arena_calibration.yaml"), detector=detector,
            humanizer=Humanizer(random.Random(0)), driver=game, execute=True, pace=False, bc_weights=None,
            pure_model=True, laugh=laugh,
        )
        monkeypatch.setattr(engine, "_read_hud", lambda frame: (hand, None, elixir))

        def tick(t):
            return engine.tick_frame(Frame(game.screen(), 720, 1280, t), t)
        return engine, tick, seen
    return build


def test_cards_wait_until_the_menu_is_gone(battle):
    game, laugh = Game(), sender()
    engine, tick, seen = battle(game, laugh)
    ready(laugh)
    tick(1.0)
    assert laugh.busy and game.open
    Policy.plays = True
    try:
        held = tick(1.2)  # 看到選單，點大笑；這一刻想出牌要先等
        assert held.action.kind == "wait" and held.action.reason == "emote_menu"
        assert engine.policy.forgotten == 1
        assert game.laughs == 1 and game.cards_hit == 0 and not words_shown(seen[-1])
        tick(1.4)
        assert not laugh.busy
        assert tick(1.6).action.kind == "play" and game.cards_hit == 1
    finally:
        Policy.plays = False


def test_never_opens_the_menu_in_the_same_tick_as_a_play_or_with_elixir_to_spend(battle):
    game, laugh = Game(), sender()
    engine, tick, _ = battle(game, laugh, elixir=6.0)
    ready(laugh)
    tick(1.0)
    assert game.taps == []
    Policy.plays = True
    try:
        tick(1.2)
    finally:
        Policy.plays = False
    assert game.cards_hit == 1 and not laugh.busy


def test_a_touch_error_only_turns_the_laugh_off(battle):
    game, laugh = Game(broken=True), sender()
    engine, tick, _ = battle(game, laugh)
    ready(laugh)
    assert tick(1.0).state.screen == "battle"
    assert laugh.off and not laugh.busy
    game.broken = False
    tick(1.2)
    assert game.taps == []
    engine.reset_match()
    assert not laugh.off


def test_off_unless_asked_for(tmp_path):
    base = ["py", "scripts/run_live.py", "--metrics-log", "x"]
    assert "--laugh" not in child_command(base, tmp_path)
    assert child_command(base, tmp_path, laugh=True).count("--laugh") == 1
    assert not build_parser().parse_args([]).laugh and build_parser().parse_args(["--laugh"]).laugh
    assert laugh_sender(False) is None
    assert load_face(tmp_path / "none.png") is None
    assert laugh_sender(True, tmp_path).record_to == tmp_path
