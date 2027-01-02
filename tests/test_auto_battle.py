import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import auto_battle  # noqa: E402
from cr_agent.loop.game_recovery import PACKAGE, GameControl, RecoveryError  # noqa: E402
from cr_agent.exec.input_driver import EmergencyStop  # noqa: E402
from cr_agent.loop.match_nav import (  # noqa: E402
    ACCOUNT_PATCH, ASSETS, CHEST_FLOOR, LIKE_CHEST, PAGE_PATCHES, TAPS, Navigator, PageReader,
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
    assert reader.page(image) == ("chest" if page in LIKE_CHEST else page)
    assert reader.page((image * 0.3).astype(np.uint8)) == "unknown"


def test_lobby_after_the_daily_reset_has_a_shorter_battle_button():
    """2026-12-31 17:00 重置後，「對戰」兩字往下移 21 像素，整個大廳讀成不認得。"""
    reader = PageReader()
    image = np.full((1280, 720, 3), 40, dtype=np.uint8)
    for template, (x0, y0, x1, y1), down in zip(reader.templates["lobby"], PAGE_PATCHES["lobby"], (21, 0)):
        image[y0 + down:y1 + down, x0:x1] = template
    assert reader.page(image) == "lobby"
    assert reader.page((image * 0.3).astype(np.uint8)) == "unknown"
    x0, y0, x1, y1 = PAGE_PATCHES["lobby"][1]
    image[y0:y1, x0:x1] = 40
    assert reader.page(image) == "unknown"


def test_account_name_must_match():
    reader = PageReader()
    x0, y0, x1, y1 = ACCOUNT_PATCH
    reader.account = np.random.default_rng(0).integers(0, 255, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
    image = _screen(reader, "lobby")
    assert not reader.is_expected_account(image)
    image[y0:y1, x0:x1] = reader.account
    assert reader.is_expected_account(image)
    image[y0:y1, x0:x1, 1:] = 90  # 金色的名字也算
    assert reader.is_expected_account(image)
    # 本機沒有帳號圖時不能放行。
    reader.account = None
    assert not reader.is_expected_account(image)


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


def test_chest_is_read_by_floor_pattern_whatever_its_colour():
    reader = PageReader()
    image = np.full((1280, 720, 3), 30, np.uint8)
    for i, (x0, y0, x1, y1) in enumerate(CHEST_FLOOR):
        gray = cv2.imread(str(ASSETS / f"chest_floor_{i}.png"), cv2.IMREAD_GRAYSCALE)
        image[y0:y1, x0:x1] = (gray[..., None] * np.array([1.5, 0.9, 0.3])).clip(0, 255)
    assert reader.page(image) == "chest"
    assert reader.page(np.full((1280, 720, 3), 90, np.uint8)) == "unknown"


def test_choose_a_reward_page_is_not_taken_for_a_badge_page():
    """兩頁的藍格底一樣，只差徽章兩側的光；點中間可能替人選了獎勵。"""
    x0, y0, x1, y1 = PAGE_PATCHES["badge_up"][0]
    image = np.full((1280, 720, 3), (10, 60, 130), np.uint8)
    image[y0:y1, x0:x1] = cv2.cvtColor(cv2.imread(str(ASSETS / "badge_up_0.png")), cv2.COLOR_BGR2RGB)
    assert PageReader().page(image) == "unknown"


def test_chest_takes_many_taps_and_match_pages_do_not_need_a_player():
    nav = Navigator("battle")
    taps = [nav.step("chest", t, ready=False) for t in range(0, 20)]
    assert taps.count("chest") > 5 and nav.stop_reason is None
    nav.step("battle_result", 21, ready=False)
    assert nav.step("battle_result", 22, ready=False) == "battle_result_ok"


def test_trophy_road_needs_the_whole_page_not_just_the_ok_button():
    reader = PageReader()
    image = np.full((1280, 720, 3), 90, np.uint8)
    boxes = PAGE_PATCHES["trophy_road"]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        image[y0:y1, x0:x1] = reader.templates["trophy_road"][i]
    assert reader.page(image) == "trophy_road"
    x0, y0, x1, y1 = boxes[2]
    image[y0:y1, x0:x1] = 90
    assert reader.page(image) == "unknown"
    nav = Navigator("battle")
    nav.step("trophy_road", 0, ready=False)
    assert nav.step("trophy_road", 1, ready=False) == "trophy_road_ok"


def test_event_news_is_closed_with_its_cross():
    nav = Navigator("battle")
    assert nav.step("news", 0, ready=False) is None
    assert nav.step("news", 1, ready=False) == "news_close"
    (x0, y0, x1, y1), (x, y) = PAGE_PATCHES["news"][0], TAPS["news_close"]
    assert x0 < x < x1 and y0 < y < y1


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
            stopped_by_user = False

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


def test_stop_file_ends_the_run_after_the_current_match(tmp_path):
    world = _World(["victory", "defeat", None])
    runner = _runner(world, tmp_path, 3)
    play = runner.play_one

    def play_then_ask_to_stop():
        play()
        (tmp_path / "STOP").touch()

    runner.play_one = play_then_ask_to_stop
    assert runner.run() == "收到 STOP 檔"
    assert runner.outcomes == ["victory"]


def test_plays_matches_back_to_back(tmp_path):
    world = _World(["victory", "defeat", None])
    runner = _runner(world, tmp_path, 3)
    assert runner.run() == "已打完指定場數"
    assert runner.outcomes == ["victory", "defeat", None]
    assert world.taps == ["battle_button", "result_ok"] * 3
    assert world.page_name == "lobby"
    assert len((tmp_path / "matches.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_a_match_that_was_read_badly_is_the_last_one(tmp_path):
    world = _World(["victory", "defeat", None])
    runner = _runner(world, tmp_path, 3)
    runner.check = lambda run_dir: "手牌讀不到：zap 40%" if run_dir.name == "match002" else None
    assert runner.run() == "停打，手牌讀不到：zap 40%"
    assert runner.outcomes == ["victory", "defeat"]
    assert world.page_name == "lobby"


def test_wrong_account_stops_before_any_tap(tmp_path):
    world = _World(["victory"], account=False)
    runner = _runner(world, tmp_path, 1)
    assert "帳號" in runner.run()
    assert world.taps == [] and not world.child.running()


def test_restarts_the_game_when_stuck_and_keeps_going(tmp_path):
    world = _World(["victory"])
    world.page_name = "popup"
    runner = _runner(world, tmp_path, 1)

    def recover():
        world.page_name = "lobby"

    runner.recover = recover
    assert runner.run() == "已打完指定場數"
    assert runner.outcomes == ["victory"] and runner.recoveries == 1
    assert world.taps == ["battle_button", "result_ok"]


def test_gives_up_after_three_failures_in_a_row(tmp_path):
    world = _World([])
    world.page_name = "popup"
    runner = _runner(world, tmp_path, 1)
    calls = []
    runner.recover = lambda: calls.append(1)
    assert "popup" in runner.run()
    assert len(calls) == auto_battle.MAX_FAILURES - 1
    assert world.taps == []


def test_never_starts_a_second_player_program(tmp_path):
    world = _World([])
    world.page_name = "popup"
    runner = _runner(world, tmp_path, 1)
    runner.recover = lambda: pytest.fail("前一個出牌程式還在跑")
    start_child = runner.start_child

    def stubborn(run_dir):
        child = start_child(run_dir)
        child.stop = lambda: False
        return child

    runner.start_child = stubborn
    assert "手動確認" in runner.run()


@pytest.mark.parametrize("free", [(3.0, 40.0, 5.0), (20.0, 40.0, 0.5)])
def test_waits_for_memory_then_stops_without_starting(tmp_path, free):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.start_child = lambda run_dir: pytest.fail("記憶體不足還開打")
    runner.memory = lambda: free
    assert "記憶體不足" in runner.run()
    ram, commit, vram = auto_battle.free_memory_gb()
    assert 0 < ram < commit + 1024 and vram >= 0


def test_user_stop_is_not_retried(tmp_path):
    world = _World([])
    runner = _runner(world, tmp_path, 1)
    runner.recover = lambda: pytest.fail("使用者要停")
    runner.emergency = lambda: True
    assert "緊急停止" in runner.run()


def _control(replies):
    calls = []

    def run(command, **_):
        calls.append(command[1:])
        reply = replies(command[1:])
        return SimpleNamespace(stdout=json.dumps(reply).encode())

    clock = iter(range(0, 10_000, 5))
    return GameControl(Path("m.exe"), 1, run=run, clock=lambda: next(clock), sleep=lambda s: None), calls


def test_recovery_starts_the_emulator_only_when_it_is_down():
    state = {"up": False}

    def replies(args):
        if args[-1] == "launch":
            state["up"] = True
        return {"is_android_started": state["up"], "active": PACKAGE}

    control, calls = _control(replies)
    control.restart_game()
    assert ["control", "-v", "1", "launch"] in calls
    control.restart_game()
    assert calls.count(["control", "-v", "1", "launch"]) == 1
    assert all("1" in call for call in calls)  # 不碰其他模擬器


def test_recovery_reports_when_the_game_never_opens():
    control, _ = _control(lambda args: {"is_android_started": True, "active": "app.lawnchair"})
    with pytest.raises(RecoveryError, match="遊戲開啟"):
        control.restart_game()


def test_child_command_keeps_model_choice_and_limits_to_one_match(tmp_path):
    base = ["py", "-3.12", "scripts/run_live.py", "--mode", "live",
            "--firstlight-weights", "w.pt", "--metrics-log", "old.jsonl"]
    command = auto_battle.child_command(base, tmp_path)
    assert command[0] == sys.executable
    assert command[command.index("--firstlight-weights") + 1] == "w.pt"
    assert command[command.index("--max-matches") + 1] == "1"
    assert "old.jsonl" not in command


@pytest.mark.parametrize("extra", [[], ["--follow-training", "old_dir"]])
def test_child_follows_the_given_training_folder(tmp_path, extra):
    base = ["py", "scripts/run_live.py", "--metrics-log", "old.jsonl", *extra, "--deck", "a,b"]
    command = auto_battle.child_command(base, tmp_path, tmp_path / "train", "cpu")
    assert command[command.index("--policy-device") + 1] == "cpu"
    assert command.count("--follow-training") == 1 and "old_dir" not in command
    assert command[command.index("--follow-training") + 1] == str(tmp_path / "train")
    assert command[command.index("--deck") + 1] == "a,b"


@pytest.mark.parametrize("full", [False, True])
def test_child_gets_the_full_view_only_when_asked(tmp_path, full):
    from scripts.run_live import build_parser

    base = ["py", "scripts/run_live.py", "--metrics-log", "old.jsonl"]
    command = auto_battle.child_command(base, tmp_path, full_view=full)
    assert build_parser().parse_args(command[command.index("scripts/run_live.py") + 1:]).full_view is full


def test_child_gets_lead_tower_up_only_when_asked(tmp_path):
    from scripts.run_live import build_parser

    base = ["py", "scripts/run_live.py", "--metrics-log", "old.jsonl"]
    default = auto_battle.child_command(base, tmp_path)
    assert "--lead-tower-up" not in default
    for flags, enabled in (([], False), (["--lead-tower-up"], True)):
        args = auto_battle.build_parser().parse_args(["--mode", "camp", *flags])
        assert args.lead_tower_up is enabled
        command = auto_battle.child_command(base, tmp_path, lead_tower_up=args.lead_tower_up)
        assert [arg for arg in command if arg != "--lead-tower-up"] == default
        assert command.count("--lead-tower-up") == int(enabled)
        assert build_parser().parse_args(command[command.index("scripts/run_live.py") + 1:]).lead_tower_up is enabled


def test_summary_counts_draws_separately():
    assert auto_battle.summarize(["victory", "defeat", None]) == "3 場：1 勝 1 敗 1 場平手或未讀到，勝率 50%"


def test_dense_frames_are_saved_during_the_match_only_when_asked(tmp_path):
    def gaps(frame_s):
        world, times = _World(["victory"]), []
        runner = _runner(world, tmp_path / str(frame_s), 1)
        runner.frame_s = frame_s
        runner.record = lambda image, run_dir, seconds: times.append(seconds)
        runner.run()
        return [b - a for a, b in zip(times, times[1:])]

    assert max(gaps(0.25)) <= 0.25 + 1e-6
    assert min(gaps(1.0)) >= 0.5 - 1e-6


def test_friendly_match_never_taps_outside_the_battle():
    nav = Navigator("friend")
    for now in range(0, 2000, 10):
        for page in ("lobby", "unknown", "news", "battle", "battle_result", "chest"):
            assert nav.step(page, float(now), ready=True) is None
    for now in range(2000, 4000):
        assert nav.step("unknown", float(now), ready=True) is None
    assert nav.stop_reason is None


def test_waits_until_nobody_uses_the_game(tmp_path):
    """有人在翻頁時不點；大廳連續安靜夠久才開打。"""
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    read, tap, tapped_at = world.page, world.tap, []
    world.page = lambda image: "shop" if world.now < 100 and int(world.now) % 30 >= 5 and int(world.now) % 30 < 10 else read(image)
    runner.tap = lambda name: (tapped_at.append(world.now), tap(name))
    assert runner.run() == "已打完指定場數"
    assert tapped_at[0] >= 95 + 60


def test_resting_on_the_trophy_road_also_counts_as_nobody_there(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    read, tap, tapped_at = world.page, world.tap, []
    world.page = lambda image: read(image) if tapped_at else "trophy_road"

    def tap_road_first(name):
        tapped_at.append((world.now, name))
        if name != "trophy_road_ok":
            tap(name)

    runner.tap = tap_road_first
    assert runner.run() == "已打完指定場數"
    assert tapped_at[0][1] == "trophy_road_ok" and 8 <= tapped_at[0][0] < 20


def test_leftover_result_page_does_not_block_the_next_run(tmp_path):
    """上一批結束時停在結算頁，沒人動就要接著打，不能一直等大廳。"""
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    read, tap, tapped_at = world.page, world.tap, []
    world.page = lambda image: read(image) if tapped_at else "battle_result"

    def tap_result_first(name):
        tapped_at.append(world.now)
        if name != "result_ok":
            tap(name)

    runner.tap = tap_result_first
    assert runner.run() == "已打完指定場數"
    assert 8 <= tapped_at[0] < 60


def test_quiet_lobby_starts_the_next_match_within_seconds(tmp_path):
    """使用者兩次以為卡住：打完後在大廳空等 1 分鐘。"""
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    tap, tapped_at = world.tap, []
    runner.tap = lambda name: (tapped_at.append(world.now), tap(name))
    assert runner.run() == "已打完指定場數"
    assert tapped_at[0] <= 12


def _loading_children(world, seconds):
    """出牌程式要載入一陣子才就緒。"""
    start, opened = world.start_child, []

    def start_child(run_dir):
        child, at = start(run_dir), world.now
        child.ready = type("Ready", (), {"is_set": staticmethod(lambda: world.now >= at + seconds)})
        opened.append((run_dir.name, at, child))
        return child

    return start_child, opened


def test_the_player_program_loads_while_the_lobby_settles(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.start_child, opened = _loading_children(world, 9)
    tap, tapped_at = world.tap, []
    runner.tap = lambda name: (tapped_at.append(world.now), tap(name))
    assert runner.run() == "已打完指定場數"
    assert len(opened) == 1 and 8 <= tapped_at[0] <= 12


def test_a_program_loaded_early_is_closed_when_somebody_turns_the_page(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.start_child, opened = _loading_children(world, 9)
    read, tap, tapped_at = world.page, world.tap, []

    def page(image):
        if 4 <= world.now < 7:
            return "shop"
        if world.now >= 8:
            assert not opened[0][2].running()
        return read(image)

    world.page = page
    runner.tap = lambda name: (tapped_at.append(world.now), tap(name))
    assert runner.run() == "已打完指定場數"
    assert [name for name, _at, _child in opened] == ["match001", "match001"] and tapped_at[0] >= 67


def test_a_program_loaded_early_is_closed_when_told_to_stop(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.start_child, opened = _loading_children(world, 9)
    runner.emergency = lambda: world.now > 5
    assert runner.run() == "使用者按了緊急停止"
    assert len(opened) == 1 and not opened[0][2].running() and world.taps == []


def test_a_program_loaded_early_is_closed_when_the_screen_cannot_be_read(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.start_child, opened = _loading_children(world, 9)
    read = world.page

    def page(image):
        if world.now > 5:
            raise OSError("截圖失敗")
        return read(image)

    world.page = page
    with pytest.raises(OSError):
        runner.run()
    assert len(opened) == 1 and not opened[0][2].running()


@pytest.mark.parametrize("page", ["unknown", "shop"])
def test_any_other_page_left_open_is_rescued_without_tapping_it(tmp_path, page):
    world = _World(["victory"])
    world.page_name = page
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    rescued_at = []

    def recover():
        assert world.taps == []
        rescued_at.append(world.now)
        world.page_name = "lobby"

    runner.recover = recover
    assert runner.run() == "已打完指定場數"
    assert len(rescued_at) == 1 and 170 <= rescued_at[0] <= 200


def test_a_button_left_pressed_is_released_without_restarting(tmp_path):
    """2027-01-02 第 590 場：結算頁的「確定」一直停在按住的樣子，等 3 分鐘才重開遊戲。"""
    world = _World(["victory"])
    world.page_name = "unknown"
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    released_at = []
    runner.release = lambda: (released_at.append(world.now), setattr(world, "page_name", "lobby"))
    runner.recover = lambda: pytest.fail("不該重開遊戲")
    assert runner.run() == "已打完指定場數"
    assert len(released_at) == 1 and 10 <= released_at[0] <= 20


def test_nothing_is_released_while_somebody_is_using_the_game(tmp_path):
    world = _World(["victory"])
    world.page_name = "unknown"
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.player_active = lambda: world.now < 1000
    released_at = []
    runner.release = lambda: (released_at.append(world.now), setattr(world, "page_name", "lobby"))
    runner.recover = lambda: pytest.fail("不該重開遊戲")
    assert runner.run() == "已打完指定場數"
    assert len(released_at) == 1 and released_at[0] >= 1000


@pytest.mark.parametrize("page,target", [("chest", "chest"), ("news", "news_close")])
@pytest.mark.parametrize("busy_until,opens", [(0, (8, 20)), (500, (508, 520))])
def test_known_page_over_the_lobby_is_closed_when_nobody_is_there(tmp_path, busy_until, opens, page, target):
    """2027-01-01 第 125 場：寶箱在兩場交接時才跳出來，空等 3 分鐘才重開遊戲。"""
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.player_active = lambda: world.now < busy_until
    read, tap, tapped_at = world.page, world.tap, []
    world.page = lambda image: read(image) if tapped_at else page

    def open_chest_first(name):
        tapped_at.append((world.now, name))
        if name != target:
            tap(name)

    runner.tap = open_chest_first
    runner.recover = lambda: pytest.fail("不該重開遊戲")
    assert runner.run() == "已打完指定場數"
    assert tapped_at[0][1] == target and opens[0] <= tapped_at[0][0] < opens[1]


def test_a_page_somebody_is_using_is_left_alone(tmp_path):
    world = _World(["victory"])
    world.page_name = "shop"
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.player_active = lambda: world.now < 1000
    rescued_at = []
    runner.recover = lambda: (rescued_at.append(world.now), setattr(world, "page_name", "lobby"))
    assert runner.run() == "已打完指定場數"
    assert 1170 <= rescued_at[0] <= 1200


def test_cancelled_search_means_somebody_is_there(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    read, tap, tapped_at = world.page, world.tap, []

    def tap_or_cancel(name):
        tapped_at.append(world.now)
        if len(tapped_at) > 1:
            tap(name)

    runner.tap = tap_or_cancel
    world.page = lambda image: "unknown" if len(tapped_at) == 1 and world.now < tapped_at[0] + 3 else read(image)
    assert runner.run() == "已打完指定場數"
    assert tapped_at[1] - tapped_at[0] >= 60


def test_program_is_closed_when_the_person_who_cancelled_starts_playing(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.start_child, opened = _loading_children(world, 9)
    read, tap, tapped_at, theirs = world.page, world.tap, [], []

    def tap_or_cancel(name):
        tapped_at.append(world.now)
        if len(tapped_at) > 1:
            tap(name)

    def page(image):
        if len(tapped_at) == 1:
            after = world.now - tapped_at[0]
            if after < 3:
                return "unknown"
            if 10 <= after < 30:
                theirs.append(opened[0][2].running())
                return "battle"
        return read(image)

    runner.tap, world.page = tap_or_cancel, page
    assert runner.run() == "已打完指定場數"
    assert theirs and not any(theirs[1:]) and len(opened) == 2


def test_a_lost_connection_is_waited_out_however_long_it_takes(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    runner.start_child, opened = _loading_children(world, 9)
    read, restarts = world.page, []
    # 圖示會閃，暗的那幾張看起來就是大廳。
    world.page = lambda image: "offline" if 4 <= world.now < 1000 and world.now % 4 < 2 else read(image)
    runner.recover = lambda: restarts.append(world.now)
    assert runner.run() == "已打完指定場數"
    assert len(restarts) > auto_battle.MAX_FAILURES and not opened[0][2].running()
    assert world.now < 1100


def test_a_connection_lost_while_searching_is_waited_out(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    runner.idle_s = 60
    read, tap, tapped_at = world.page, world.tap, []
    runner.recover = lambda: None

    def tap_while_offline(name):
        tapped_at.append(world.now)
        if len(tapped_at) > 1:
            tap(name)

    runner.tap = tap_while_offline
    world.page = lambda image: "offline" if len(tapped_at) == 1 and world.now < tapped_at[0] + 300 else read(image)
    assert runner.run() == "已打完指定場數"
    assert len(tapped_at) >= 2 and tapped_at[1] - tapped_at[0] >= 300


def test_account_name_moving_for_a_moment_is_not_a_new_account(tmp_path):
    world = _World(["victory"])
    runner = _runner(world, tmp_path, 1)
    reads = iter([False, False])
    world.is_expected_account = lambda image: next(reads, True)
    assert runner.run() == "已打完指定場數"


def test_a_fixed_model_and_deck_replace_the_followed_training():
    play = ["py", "scripts/run_live.py", "--firstlight-weights", "a.pt", "--follow-training", "x",
            "--deck-training", "y", "--deck", "old", "--metrics-log", "m"]
    from scripts.auto_battle import child_command

    command = child_command(play, Path("out"), weights=Path("hog.pt"), deck="b,c", evolutions="b")
    assert "--follow-training" not in command and "--deck-training" not in command
    assert command[command.index("--firstlight-weights") + 1] == "hog.pt"
    assert command.count("--deck") == 1 and command[command.index("--deck") + 1] == "b,c"
    assert command[command.index("--evolutions") + 1] == "b"


def test_a_one_second_press_stops_the_memory_wait():
    """F12 按住一秒就要停得下來；以前每五秒才看一次，會漏掉。"""
    now = [0.0]
    runner = auto_battle.AutoBattle.__new__(auto_battle.AutoBattle)
    runner.clock = lambda: now[0]
    runner.sleep = lambda s: now.__setitem__(0, now[0] + s)
    runner.memory = lambda: (0.0, 0.0, 0.0)
    runner.out = Path("no-such-folder")
    runner.emergency = EmergencyStop(lambda: "F12" if 2.1 <= now[0] <= 3.1 else None, clock=runner.clock)
    with pytest.raises(auto_battle.StopRun, match="緊急停止"):
        runner.wait_for_memory()
    assert now[0] < 4


def _adopted(main, deck):
    """主資料夾裡一個寫進 live_models.json 的現用版本。"""
    from cr_agent.policy.trained_model import LIVE_MODELS, file_id

    folder = main / "runs/crforge/deck_x/live"
    weights = folder / "round-0/policy.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"model")
    (folder / "state.json").write_text(json.dumps({"best_round": 0, "deck": deck}), encoding="utf-8")
    (main / LIVE_MODELS).parent.mkdir(parents=True, exist_ok=True)
    (main / LIVE_MODELS).write_text(json.dumps({"models": [
        {"folder": "runs/crforge/deck_x/live", "sha256": file_id(weights), "full_view": True}]}), encoding="utf-8")
    return weights


def test_the_check_before_a_match_uses_the_view_the_match_will_have(tmp_path):
    weights = _adopted(tmp_path, [f"card{i}" for i in range(8)])
    other = tmp_path / "other.pt"
    other.write_bytes(b"other")
    assert auto_battle.plays_full_view(weights, False, tmp_path)
    assert auto_battle.plays_full_view(other, True, tmp_path)
    assert not auto_battle.plays_full_view(other, False, tmp_path)


def test_the_launcher_page_loads_from_a_worktree_when_the_model_is_in_the_main_folder(tmp_path):
    import launcher_ui

    deck = [f"card{i}" for i in range(8)]
    weights = _adopted(tmp_path, deck)
    root = tmp_path / ".claude/worktrees/copy"
    app = SimpleNamespace(root=root, base=root / "runs/crforge/ppo_v3")
    config = launcher_ui.Launcher.play_config(app, {"policy_weights": "best", "deck": deck, "temperature": 0.0})
    assert Path(config["policy_weights"]) == weights
    app = SimpleNamespace(root=tmp_path, base=tmp_path / "runs/crforge/ppo_v3")
    config = launcher_ui.Launcher.play_config(app, {"policy_weights": "best", "deck": deck, "temperature": 0.0})
    assert config["policy_weights"] == "runs/crforge/deck_x/live/round-0/policy.pt"
