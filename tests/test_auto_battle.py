import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import auto_battle  # noqa: E402
from cr_agent.loop.match_nav import (  # noqa: E402
    ACCOUNT_PATCH, PAGE_PATCHES, TAPS, Navigator, PageReader,
)


def _screen(reader, page):
    image = np.full((1280, 720, 3), 40, dtype=np.uint8)
    for template, (x0, y0, x1, y1) in zip(reader.templates[page], PAGE_PATCHES[page]):
        image[y0:y1, x0:x1] = template
    return image


@pytest.mark.parametrize("page", PAGE_PATCHES)
def test_reads_each_page_but_not_when_dimmed(page):
    reader = PageReader()
    image = _screen(reader, page)
    assert reader.page(image) == page
    assert reader.page((image * 0.3).astype(np.uint8)) == "unknown"


def test_account_name_must_match():
    reader = PageReader()
    image = _screen(reader, "lobby")
    assert not reader.is_expected_account(image)
    x0, y0, x1, y1 = ACCOUNT_PATCH
    image[y0:y1, x0:x1] = reader.account
    assert reader.is_expected_account(image)


def test_never_taps_on_unknown_page_and_stops():
    nav = Navigator("battle")
    assert all(nav.step("unknown", t, ready=True) is None for t in range(0, 90))
    assert nav.stop_reason is None
    nav.step("unknown", 91, ready=True)
    assert "unknown" in nav.stop_reason


def test_waits_for_player_program_and_two_sightings():
    nav = Navigator("battle")
    assert nav.step("lobby", 0, ready=False) is None
    assert nav.step("lobby", 200, ready=False) is None
    assert nav.stop_reason is None
    assert nav.step("lobby", 201, ready=True) == "battle_button"
    assert nav.step("lobby", 202, ready=True) is None
    assert nav.step("lobby", 206, ready=True) == "battle_button"


def test_gives_up_when_taps_do_nothing():
    nav = Navigator("battle")
    for t in range(0, 100, 5):
        nav.step("lobby", t, ready=True)
    assert "沒有換頁" in nav.stop_reason


def test_camp_mode_never_presses_the_real_battle_button():
    nav = Navigator("camp")
    taps = [nav.step(page, t, ready=True)
            for t, page in enumerate(["lobby"] * 2 + ["menu"] * 2 + ["camp_dialog"] * 2 + ["result"] * 2)]
    assert [t for t in taps if t] == ["menu_button", "camp_item", "dialog_ok", "result_ok"]


class _World:
    """點擊會換頁的假遊戲；時間隨 sleep 前進。"""

    def __init__(self, outcomes, account=True):
        self.page_name, self.now, self.taps = "lobby", 0.0, []
        self.outcomes, self.account = list(outcomes), account
        self.child, self.runner, self.fights = None, None, 0

    def tap(self, name):
        self.taps.append(name)
        assert name in TAPS
        if name == "battle_button":
            self.page_name = "battle"
            self.fights += 1
            self.ends = self.now + 5
        elif name == "result_ok":
            assert len(self.runner.outcomes) == self.fights, "勝負還沒讀到就收掉結算頁"
            self.page_name = "lobby"

    def sleep(self, seconds):
        self.now += seconds
        if self.page_name == "battle" and self.now >= self.ends:
            self.page_name = "result"
            self.child.finish(self.outcomes.pop(0))

    # PageReader 介面
    def page(self, image):
        return "unknown" if self.page_name == "battle" else self.page_name

    def is_expected_account(self, image):
        return self.account

    def start_child(self, run_dir):
        world = self

        class Child:
            alive = True

            class ready:
                is_set = staticmethod(lambda: True)

            def running(self):
                return self.alive

            def finish(self, outcome):
                self.alive = False
                row = {"kind": "match", "outcome": outcome, "plays": 3, "legal_plays": 3}
                (run_dir / "metrics.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

            def stop(self):
                self.alive = False
                return True

        world.child = Child()
        return world.child


def _runner(world, tmp_path, matches):
    world.runner = auto_battle.AutoBattle(
        reader=world, navigator=Navigator("battle"), grab=lambda: None, tap=world.tap,
        screen_state=lambda image: "battle" if world.page_name == "battle" else "non_battle",
        start_child=world.start_child, out=tmp_path, matches=matches, deadline=1e9,
        clock=lambda: world.now, sleep=world.sleep,
    )
    return world.runner


def test_plays_matches_back_to_back(tmp_path):
    world = _World(["victory", "defeat", None])
    runner = _runner(world, tmp_path, 3)
    assert runner.run() == "已打完指定場數"
    assert runner.outcomes == ["victory", "defeat", None]
    assert world.taps == ["battle_button", "result_ok"] * 3
    assert world.page_name == "lobby"
    assert len((tmp_path / "matches.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_wrong_account_stops_before_any_tap(tmp_path):
    world = _World(["victory"], account=False)
    runner = _runner(world, tmp_path, 1)
    assert "帳號" in runner.run()
    assert world.taps == [] and not world.child.running()


def test_child_command_keeps_model_choice_and_limits_to_one_match(tmp_path):
    base = ["py", "-3.12", "scripts/run_live.py", "--mode", "live",
            "--firstlight-weights", "w.pt", "--metrics-log", "old.jsonl"]
    command = auto_battle.child_command(base, tmp_path)
    assert command[0] == sys.executable
    assert command[command.index("--firstlight-weights") + 1] == "w.pt"
    assert command[command.index("--max-matches") + 1] == "1"
    assert "old.jsonl" not in command


def test_summary_counts_draws_separately():
    assert auto_battle.summarize(["victory", "defeat", None]) == "3 場：1 勝 1 敗 1 場平手或未讀到，勝率 50%"
