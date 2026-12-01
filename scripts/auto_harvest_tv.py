"""TV Royale 巡航。畫面只留在記憶體裡做感知與出牌標註，每場結束寫一個 npz。

不寫 mp4。觀戰結束、detect_screen_state 連續 non_battle 超過 3 秒，就點確定回到列表，
再點下一場並開倍速。只在 TV Royale 重播裡跑，不進天梯。
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import record_dataset as records

from cr_agent.exec.humanizer import Gesture, TouchSample
from cr_agent.perception.hud_reader import detect_screen_state
from cr_agent.state.tables import resolve_card_name


SPEED_XY = (650.0, 210.0)
OK_XY = (360.0, 1110.0)
REPLAY_X = 360.0
REPLAY_TOP = 420.0
REPLAY_DY = 140.0
SCROLL_X = 360.0
SCROLL_Y0 = 980.0
SCROLL_Y1 = 460.0


@dataclass(frozen=True)
class UiAction:
    name: str
    x: float
    y: float
    y2: float | None = None
    side: str = ""


class TvCruise:
    """列表點重播、進場開倍速、結束回列表。non_battle 要連續 end_s 秒才算一場結束。"""

    def __init__(self, *, end_s: float = 3.0, max_matches: int = 100, row_count: int = 4) -> None:
        self.end_s = float(end_s)
        self.max_matches = int(max_matches)
        self.row_count = max(1, int(row_count))
        self.completed = 0
        self.phase = "boot"
        self.pending_flush = False
        self._non_since: float | None = None
        self._saw_battle = False
        self._speed_pending = True
        self._after_ok = False
        self._replay_queued = False
        self._next_row = 0

    def update(self, screen: str, now: float) -> UiAction | None:
        if self.phase == "done":
            return None
        if screen == "battle":
            self._non_since = None
            self._saw_battle = True
            self._after_ok = False
            self._replay_queued = False
            self.phase = "watch"
            if self._speed_pending:
                self._speed_pending = False
                return UiAction("speed", SPEED_XY[0], SPEED_XY[1])
            return None
        if self._replay_queued:
            self._replay_queued = False
            self._speed_pending = True
            return self._replay_click()
        if self.phase == "boot":
            self.phase = "watch"
            self._speed_pending = True
            return self._open_replay()
        if self._after_ok:
            self._after_ok = False
            self._non_since = None
            self._speed_pending = True
            return self._open_replay()
        if self._non_since is None:
            self._non_since = now
        held = now - self._non_since
        if not self._saw_battle and self._next_row > 0 and held >= self.end_s:
            self._non_since = now
            self._speed_pending = True
            row = (self._next_row - 1) % self.row_count
            return UiAction("replay", REPLAY_X, REPLAY_TOP + row * REPLAY_DY)
        if self._saw_battle and held >= self.end_s:
            self._saw_battle = False
            self._non_since = None
            self.completed += 1
            self.pending_flush = True
            if self.completed >= self.max_matches:
                self.phase = "done"
                return None
            self._after_ok = True
            return UiAction("ok", OK_XY[0], OK_XY[1])
        return None

    def _open_replay(self) -> UiAction:
        if self._next_row > 0 and self._next_row % self.row_count == 0:
            self._replay_queued = True
            return UiAction("scroll", SCROLL_X, SCROLL_Y0, SCROLL_Y1)
        return self._replay_click()

    def _replay_click(self) -> UiAction:
        row = self._next_row % self.row_count
        self._next_row += 1
        return UiAction("replay", REPLAY_X, REPLAY_TOP + row * REPLAY_DY)


def cards_in_frames(frames: list[dict]) -> set[str]:
    found: set[str] = set()
    for frame in frames:
        for name in frame.get("names") or []:
            if name:
                found.add(resolve_card_name(name))
        for key in ("allies", "enemies"):
            for unit in frame.get(key) or []:
                name = unit.get("name")
                if name:
                    found.add(resolve_card_name(name))
        state = frame.get("state")
        if state is None:
            continue
        for name in state.opponent_cycle.play_log:
            found.add(resolve_card_name(name))
    return found


def accepts_deck(frames: list[dict], required: list[str]) -> bool:
    if not required:
        return True
    found = cards_in_frames(frames)
    needed = {resolve_card_name(name) for name in required if name}
    return needed <= found


def commit_match(
    frames: list[dict],
    output_dir: Path,
    card_index: dict[str, int],
    match_index: int,
    required: list[str],
    adapter=None,
    vision_dir: Path | None = None,
) -> Path | None:
    if not accepts_deck(frames, required):
        joined = ", ".join(required)
        print(f"略過第 {match_index} 場：牌組沒有 {joined}")
        return None
    if len(frames) < 2:
        print(f"略過第 {match_index} 場：幀數不足")
        return None
    commands = records.label_timeline(frames)
    path = Path(output_dir) / f"tv_{match_index:04d}.npz"
    records.write_shard(path, frames, commands, card_index)
    plays = sum(1 for command in commands if command.kind == "play")
    print(f"第 {match_index} 場：{len(frames)} 幀，play {plays} → {path}")
    if adapter is not None and vision_dir is not None:
        from cr_agent.policy.firstlight_store import encode_labeled_match, write_vision_npz

        rows = encode_labeled_match(adapter, frames, commands)
        if rows:
            vision_path = write_vision_npz(Path(vision_dir) / f"tv_{match_index:04d}.npz", rows)
            print(f"視覺樣本 {len(rows)} 幀 → {vision_path}")
    return path


def tap_gesture(x: float, y: float) -> Gesture:
    return Gesture(
        "tap",
        0,
        0.0,
        (
            TouchSample(0.0, float(x), float(y), True),
            TouchSample(0.08, float(x), float(y), False),
        ),
    )


def scroll_gesture(x: float, y0: float, y1: float) -> Gesture:
    return Gesture(
        "drag",
        0,
        0.0,
        (
            TouchSample(0.0, float(x), float(y0), True),
            TouchSample(0.16, float(x), (float(y0) + float(y1)) / 2.0, True),
            TouchSample(0.32, float(x), float(y1), False),
        ),
    )


def perform(driver, action: UiAction) -> None:
    if action.y2 is not None:
        driver.send(scroll_gesture(action.x, action.y, action.y2), pace=False)
        return
    driver.send(tap_gesture(action.x, action.y), pace=False)


def baseline_frame(frame, now: float):
    from cr_agent.perception.capture import Frame

    return Frame(
        frame.image,
        int(frame.width),
        int(frame.height),
        now,
        0,
        0,
        float(getattr(frame, "grab_s", 0.0) or 0.0),
    )


def reset_match(engine) -> None:
    from cr_agent.estimator.belief_engine import BeliefEngine
    from cr_agent.perception.tracks import DeploymentTracker

    catalog = engine.catalog
    costs = catalog.costs() if catalog is not None else {}
    evos = catalog.evo_map() if catalog is not None else {}
    crowns = catalog.crown_table() if catalog is not None else {}
    engine.belief = BeliefEngine(costs, evos, crowns)
    engine.tracker = DeploymentTracker()
    engine._spell_at = {}
    engine._screen = "non_battle"
    engine._non_battle_frames = 0
    hud = getattr(engine, "hud", None)
    if hud is not None and hasattr(hud, "evolution"):
        hud.evolution.charges.clear()


def enrich(snapshot: dict, state) -> dict:
    enemies = []
    for unit in state.units:
        if unit.side != "enemy":
            continue
        enemies.append({"name": unit.name, "x": unit.x, "y": unit.y, "category": unit.category})
    snapshot["enemies"] = enemies
    return snapshot


def run_harvest(
    *,
    capture,
    clicker,
    engine,
    cruise: TvCruise,
    output_dir: Path,
    card_index: dict[str, int],
    required: list[str],
    adapter=None,
    vision_dir: Path | None = None,
    clock=time.perf_counter,
    sleep=time.sleep,
    sample_fps: float = 8.0,
    stop=lambda: False,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    memory: list[dict] = []
    in_match = False
    origin = 0.0
    if hasattr(capture, "open"):
        capture.open()
    try:
        while True:
            if stop():
                print("停止巡航")
                return 0
            frame = capture.grab()
            if frame is None:
                print("畫面中斷")
                return 0
            now = float(clock())
            screen = detect_screen_state(getattr(frame, "image", frame))
            if screen == "battle":
                if not in_match:
                    reset_match(engine)
                    in_match = True
                    origin = now
                result = engine.tick_frame(baseline_frame(frame, now), now - origin)
                if result.state.screen == "battle":
                    memory.append(enrich(records.snapshot_from_state(result.state, now - origin), result.state))
            action = cruise.update(screen, now)
            if cruise.pending_flush:
                cruise.pending_flush = False
                commit_match(
                    memory,
                    output_dir,
                    card_index,
                    cruise.completed,
                    required,
                    adapter=adapter,
                    vision_dir=vision_dir,
                )
                memory = []
                in_match = False
            if cruise.phase == "done":
                print(f"巡航結束，看了 {cruise.completed} 場")
                return 0
            if action is not None:
                print(f"點擊 {action.name} ({action.x:.0f}, {action.y:.0f})")
                perform(clicker, action)
                sleep(0.75)
            else:
                sleep(0.0 if sample_fps <= 0 else 1.0 / sample_fps)
    finally:
        close = getattr(capture, "close", None)
        if close is not None:
            close()


def open_adb_driver(arena, serial: str | None, port: int):
    """ADB 拖牌走 adb shell input swipe，時長用 input_driver 的 320ms，不碰 Windows 游標。"""
    from cr_agent.exec.input_driver import (
        ADB_SWIPE_MS,
        MaatouchDriver,
        preferred_emulator_serial,
        resolve_adb,
        run_adb,
    )

    chosen = serial or preferred_emulator_serial(lambda command: run_adb(command), resolve_adb())
    driver = MaatouchDriver("127.0.0.1", port, arena.screen_to_device, adb_serial=chosen)
    driver._mode = "swipe"
    driver.device_size = driver._query_device_size()
    print(f"ADB {chosen}，拖牌 {ADB_SWIPE_MS} ms")
    return driver


def build_runtime(args):
    from cr_agent.estimator.belief_engine import BeliefEngine
    from cr_agent.exec.input_driver import SendInputDriver
    from cr_agent.loop.engine import Engine
    from cr_agent.perception.capture import WindowCaptureSource
    from cr_agent.perception.hud_reader import HudReader, TemplateCardClassifier
    from cr_agent.policy.base import WaitPolicy
    from cr_agent.state.tables import load_arena, load_catalog

    arena = load_arena(args.arena)
    catalog = load_catalog(args.cards)
    capture = WindowCaptureSource(args.window, viewport_crop=arena.viewport_crop)
    if args.driver == "adb":
        try:
            driver = open_adb_driver(arena, args.serial, args.maatouch_port)
        except OSError as exc:
            print(exc)
            return None
    else:
        driver = SendInputDriver(args.window, arena.viewport_crop)
    detector = MockOrReal(args.allow_mock_detector, arena)
    hud = HudReader(catalog, TemplateCardClassifier(ROOT / "assets" / "cards"))
    engine = Engine(
        BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table()),
        WaitPolicy(),
        catalog,
        arena,
        detector=detector,
        hud=hud,
        execute=False,
        bc_weights=None,
    )
    card_index = {name: index + 1 for index, name in enumerate(sorted(catalog.cards))}
    return capture, driver, engine, card_index


def MockOrReal(allow_mock: bool, arena):
    if allow_mock:
        from cr_agent.perception.detector import MockDetector

        return MockDetector()
    from cr_agent.perception.detector import select_detector

    return select_detector(calibration=arena)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TV Royale 免錄影巡航，逐幀標註後寫 npz")
    parser.add_argument("--window", "--window-title", dest="window", default="Android Device-1", help="模擬器視窗標題關鍵字")
    parser.add_argument("--serial", default=None, help="ADB 序號。未指定時優先 emulator-5556")
    parser.add_argument("--driver", choices=("sendinput", "adb"), default="sendinput")
    parser.add_argument("--maatouch-port", type=int, default=1111)
    parser.add_argument("--max-matches", type=int, default=100)
    parser.add_argument("--require-card", action="append", default=[], help="只收錄含這些卡的對局，可重複")
    parser.add_argument("--end-seconds", type=float, default=3.0)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--output-dir", default=str(ROOT / "data" / "bc_dataset"))
    parser.add_argument("--vision-dir", default=str(ROOT / "data" / "firstlight_tv"))
    parser.add_argument("--vision-weights", default=str(ROOT / "models" / "firstlight" / "everlight.pt"))
    parser.add_argument("--skip-vision", action="store_true", help="只寫行為克隆 npz，不記 V4 觀測")
    parser.add_argument("--arena", default=str(ROOT / "configs" / "arena_calibration.yaml"))
    parser.add_argument("--cards", default=str(ROOT / "configs" / "cards.yaml"))
    parser.add_argument("--allow-mock-detector", action="store_true")
    return parser


def build_vision_adapter(weights: str, cards: str):
    from cr_agent.policy.firstlight_adapter import FirstLightAdapter
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_checkpoint, model_config_from_mapping
    from cr_agent.state.tables import load_catalog

    payload = load_checkpoint(weights)
    bundle = load_catalog_bundle(Path(weights).resolve().parent / "catalog_bundle.pt")
    config = model_config_from_mapping(dict((payload.get("contract") or {}).get("model_config") or {}))
    catalog = load_catalog(cards)
    return FirstLightAdapter(
        config,
        dict(bundle.get("name_to_vocab") or {}),
        tuple(int(value) for value in bundle["raw_card_ids"]),
        catalog,
    )


def main() -> int:
    args = build_parser().parse_args()
    built = build_runtime(args)
    if built is None:
        return 2
    capture, driver, engine, card_index = built
    adapter = None
    vision_dir = None
    if not args.skip_vision:
        try:
            adapter = build_vision_adapter(args.vision_weights, args.cards)
        except (OSError, FileNotFoundError, ValueError, RuntimeError) as exc:
            print(exc)
            return 2
        vision_dir = Path(args.vision_dir)
    from cr_agent.exec.input_driver import emergency_stop_requested

    cruise = TvCruise(end_s=args.end_seconds, max_matches=args.max_matches)
    try:
        return run_harvest(
            capture=capture,
            clicker=driver,
            engine=engine,
            cruise=cruise,
            output_dir=Path(args.output_dir),
            card_index=card_index,
            required=list(args.require_card),
            adapter=adapter,
            vision_dir=vision_dir,
            sample_fps=args.sample_fps,
            stop=emergency_stop_requested,
        )
    except KeyboardInterrupt:
        print("中斷")
        return 0
    finally:
        close = getattr(driver, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    raise SystemExit(main())
