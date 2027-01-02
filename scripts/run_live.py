"""實機迴圈。dry-run 只畫辨識結果，live 才送點擊，CR_EMERGENCY_STOP=1 時 F12 或游標到 (0, 0) 會停。"""

from __future__ import annotations

import argparse
import json
import sys
import os
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.clock import MatchClock, is_overtime
from cr_agent.exec.humanizer import Humanizer
from cr_agent.exec.input_driver import (
    MaatouchDriver,
    MumuDriver,
    SendInputDriver,
    emergency_stop_requested,
)
from cr_agent.loop.engine import Engine
from cr_agent.mumu_ipc import MumuError, load_mumu
from cr_agent.perception.auto_deck import AutoDeckClassifier
from cr_agent.perception.capture import BlankCaptureError, MumuCaptureSource, WindowCaptureSource
from cr_agent.perception.hud_reader import HudReader, LiveCardClassifier, build_card_classifier, detect_screen_state
from cr_agent.perception.live_warnings import LiveWarnings
from cr_agent.state.schemas import wait_action
from cr_agent.policy.bc_policy import BCPolicy
from cr_agent.policy.firstlight_policy import FirstLightPolicy, available_firstlight, firstlight_weights
from cr_agent.policy.rule_policy import RulePolicy
from cr_agent.policy.tactical_guard import TacticalGuard
from cr_agent.policy.trained_model import (
    ModelFollower,
    describe_model,
    format_model,
    live_models,
    live_options,
    read_adopted,
    read_last_deck,
    training_for,
)
from cr_agent.state.tables import load_arena, load_catalog


def build_driver(kind: str, arena, host: str, port: int, window_title: str, adb_serial: str | None, *, mumu=None):
    if kind == "mumu":
        return MumuDriver(mumu, arena.screen_to_device)
    if kind == "maatouch":
        return MaatouchDriver(host, port, arena.screen_to_device, adb_serial=adb_serial)
    return SendInputDriver(window_title, arena.viewport_crop)


def laugh_sender(wanted: bool, record_to: Path | None = None):
    """--laugh 才有。還沒有大笑的樣板時，只打開一次選單錄下來，不發。"""
    if not wanted:
        return None
    from cr_agent.loop.laugh import Laugh, load_face

    face = load_face()
    print("大笑：開" if face is not None else f"大笑：還沒有樣板，這場只錄一次選單到 {record_to}，不發", flush=True)
    return Laugh(face, record_to=record_to)


def release_all(driver) -> None:
    if driver is not None and hasattr(driver, "release"):
        driver.release()
    if isinstance(driver, MumuDriver):
        return
    from cr_agent.exec.input_driver import _release_pressed_inputs

    _release_pressed_inputs()


def prediction_record(state) -> dict:
    """這一幀的感知結果。評估讀這份，不再從 overlay 的字和框反解。"""

    nxt = None
    if state.next_card is not None and state.next_card.name:
        nxt = state.next_card.name
    towers = {}
    for name, tower in state.towers.items():
        towers[name] = None if tower.hp is None else int(round(float(tower.hp)))
    units = []
    for unit in state.units:
        row = {
            "name": unit.name,
            "side": unit.side,
            "x": round(float(unit.x), 2),
            "y": round(float(unit.y), 2),
        }
        if getattr(unit, "bbox", None):
            row["bbox"] = [round(float(v), 4) for v in unit.bbox]
        units.append(row)
    return {
        "screen": state.screen,
        "elixir": round(float(state.own_elixir), 1),
        "next": nxt,
        "hand": [{"name": slot.name, "ready": bool(slot.ready)} for slot in state.hand],
        "towers": towers,
        "units": units,
    }


def sidecar_path(overlay_dir: Path, frame_name: str) -> Path:
    return Path(overlay_dir) / f"{Path(frame_name).stem}.jsonl"


def write_sidecar(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")


# 對戰迴圈大約 16fps。raw 只留每秒 2 張，避免一場灌出上萬張原圖。
RAW_SAVE_INTERVAL_S = 0.5
# 離開對戰後，等這麼久（單調時鐘）還沒讀到明確勝負，才結成 outcome=null。
# 實機三冠動畫超過 5 秒（2026-12-22），留 20 秒；讀到勝負會立刻結算，不必等滿。
SETTLE_TIMEOUT_S = 20.0


def should_save_raw(now: float, last_saved_at: float, *, interval_s: float = RAW_SAVE_INTERVAL_S) -> bool:
    return last_saved_at <= 0.0 or (now - last_saved_at) >= interval_s


def save_overlay_and_raw(
    overlay_dir: Path,
    frame_name: str,
    canvas,
    raw_rgb,
    *,
    save_raw: bool = True,
) -> tuple[Path, Path | None]:
    """overlay 存帶字的 debug 圖。save_raw 為真時，同層 raw/ 才存沒畫上去的原圖。"""
    import cv2

    overlay_dir = Path(overlay_dir)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = overlay_dir / frame_name
    cv2.imwrite(str(overlay_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not save_raw:
        return overlay_path, None
    raw_dir = overlay_dir.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / frame_name
    cv2.imwrite(
        str(raw_path),
        cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
    )
    return overlay_path, raw_path


def save_ending_raw(ending_dir: Path, raw_rgb, screen: str, now: float, seq: int) -> Path:
    """把沒有 overlay 的 viewport 原圖存進 ending/。檔名帶順序、screen 與單調時間。"""
    import cv2

    ending_dir = Path(ending_dir)
    ending_dir.mkdir(parents=True, exist_ok=True)
    name = f"e{seq:06d}_{screen}_{now:.3f}.jpg"
    path = ending_dir / name
    ok = cv2.imwrite(
        str(path),
        cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
    )
    if not ok:
        raise RuntimeError(f"寫入終局原圖失敗：{path}")
    return path


def draw_debug(image, arena, state, gesture, mode_label="DRY-RUN"):
    import cv2

    canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for unit in state.units:
        px, py = arena.arena_to_screen(unit.x, unit.y)
        color = (40, 40, 220) if unit.side == "enemy" else (220, 140, 40)
        left = int(px) - 14
        top = int(py) - 28
        cv2.rectangle(canvas, (left, top), (int(px) + 14, int(py)), color, 2)
        hp = "" if unit.hp_ratio is None else f" {unit.hp_ratio:.0%}"
        cv2.putText(
            canvas,
            f"{unit.side[0]}:{unit.name}{hp}",
            (left, max(14, top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
    for index, slot in enumerate(state.hand):
        if index >= len(arena.hand_rois):
            break
        left, top, _right, _bottom = (int(v) for v in arena.hand_rois[index])
        name = slot.name or "?"
        flag = "ready" if slot.ready else "cd"
        cv2.putText(
            canvas,
            f"{index}:{name}/{flag}",
            (left, top - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 220, 40),
            1,
            cv2.LINE_AA,
        )
    for name, tower in state.towers.items():
        roi = arena.tower_rois.get(name)
        if roi is None:
            continue
        left, top, _right, _bottom = (int(v) for v in roi)
        hp = "none" if tower.hp is None else str(int(tower.hp))
        cv2.putText(
            canvas,
            hp,
            (left, max(14, top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 200, 240),
            1,
            cv2.LINE_AA,
        )
    if gesture is not None and gesture.samples:
        points = [(int(sample.x), int(sample.y)) for sample in gesture.samples]
        for start, end in zip(points, points[1:]):
            cv2.line(canvas, start, end, (80, 255, 80), 2, cv2.LINE_AA)
        cv2.circle(canvas, points[0], 5, (80, 255, 80), -1)
        cv2.circle(canvas, points[-1], 6, (40, 40, 255), -1)
    cv2.putText(canvas, mode_label, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
    label = "BATTLE" if state.screen == "battle" else "NON-BATTLE"
    cv2.putText(canvas, label, (150, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
    nxt = "-"
    if state.next_card is not None and state.next_card.name:
        nxt = state.next_card.name
    hand = " ".join((slot.name or "?") for slot in state.hand)
    cv2.putText(
        canvas,
        f"elixir {state.own_elixir:.1f} next {nxt}",
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, hand, (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
    return canvas


EXTRA_DETECTOR_CONF = 0.5


def load_detector(weights: str | None, confidence: float, extra: str | None = None):
    """指定的權重載不起來就直接停，不默默退回舊權重。"""
    if not weights:
        return None
    from cr_agent.perception.detector import SupplementedDetector, YOLODetector

    detector = YOLODetector(weights, threshold=confidence)
    if extra:
        detector = SupplementedDetector(detector, YOLODetector(extra, threshold=EXTRA_DETECTOR_CONF))
    detector.load()
    return detector


def evolution_slots(text: str | None, catalog) -> dict[str, int]:
    """真的放在進化格的牌，和各要先出幾次普通版。"""
    names = [name.strip() for name in (text or "").split(",") if name.strip()]
    cycles = catalog.evo_map()
    unknown = [name for name in names if name not in cycles]
    if unknown:
        raise SystemExit(f"--evolutions 有沒有進化版的牌：{unknown}")
    return {name: cycles[name] for name in names}


def parse_deck(text: str | None, catalog) -> tuple[str, ...]:
    """逗號分隔的 8 張牌。給了就必須完整且都在卡表內。"""
    if not text:
        return ()
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = [name for name in names if catalog.get(name) is None]
    if len(names) != 8 or len(set(names)) != 8 or unknown:
        raise SystemExit(f"--deck 要剛好 8 張不重複、卡表內的牌。讀到 {len(names)} 張，未知：{unknown}")
    return names


def tick_match(engine, clock: MatchClock, frame, now: float):
    """以對局時間推進一幀。新局的第一個 battle 幀先重設逐局狀態。"""
    # 對戰中不重複判讀畫面；短暫誤判由 Engine 的容忍幀數處理。
    if engine.in_battle or detect_screen_state(getattr(frame, "image", None)) == "battle":
        if clock.enter_battle(now):
            engine.reset_match()
    else:
        clock.leave_battle(now)
    elapsed = clock.elapsed(now)
    result = engine.tick_frame(frame, elapsed, overtime=is_overtime(elapsed))
    if result.state.screen in ("victory", "defeat"):
        clock.finish()
    return result


def suppress_off_battle(state, action, gesture):
    """不在對戰畫面時不畫軌跡、也不採用任何出牌。"""
    if state.screen != "battle":
        return wait_action(), None
    return action, gesture


def format_timings(timings: dict[str, float]) -> str:
    keys = ("detect", "ingest", "decide", "execute")
    return " ".join(f"{key}={timings.get(key, 0.0):.1f}ms" for key in keys)


PREVIEW_SIZE = (450, 800)


def scale_preview(canvas):
    """顯示用 450×800。辨識仍用原本的 720×1280。"""
    import cv2

    return cv2.resize(canvas, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)


def blank_preview():
    import numpy as np

    return np.zeros((PREVIEW_SIZE[1], PREVIEW_SIZE[0], 3), dtype=np.uint8)


def pump_preview(window_name, canvas, last_preview, *, imshow=None, wait_key=None):
    """每輪都把 450×800 預覽畫上去，並呼叫 waitKey(1)。擷取失敗也不可跳過。"""
    import cv2

    show = cv2.imshow if imshow is None else imshow
    wait = cv2.waitKey if wait_key is None else wait_key
    if canvas is not None:
        preview = scale_preview(canvas)
    elif last_preview is not None:
        preview = last_preview
    else:
        preview = blank_preview()
    try:
        show(window_name, preview)
    finally:
        key = int(wait(1)) & 0xFF
    return key, preview


def format_status_log(fps: float, cap_ms: float, timings: dict[str, float], state) -> str:
    screen = state.screen if hasattr(state, "screen") else state
    return (
        f"fps={fps:.1f} cap={cap_ms:.1f}ms "
        f"detect={timings.get('detect', 0.0):.1f}ms "
        f"decide={timings.get('decide', 0.0):.1f}ms "
        f"execute={timings.get('execute', 0.0):.1f}ms "
        f"{screen}"
    )


def format_play_diag(action, detail, backend: str, hand=()) -> str | None:
    """play 幀的一行診斷。wait 回 None，狀態列以外不額外組字。"""

    if getattr(action, "kind", None) != "play":
        return None
    slot = -1 if getattr(action, "card_slot", None) is None else int(action.card_slot)
    name = None if not detail else detail.get("card")
    if not name and 0 <= slot < len(hand):
        name = hand[slot].name or "unknown"
    x = 0.0 if action.target_x is None else float(action.target_x)
    y = 0.0 if action.target_y is None else float(action.target_y)
    prob = 0.0 if not detail else float(detail.get("prob", 0.0) or 0.0)
    legal = 0 if not detail else int(detail.get("legal_tiles", 0) or 0)
    return (
        f"card={name or 'unknown'} slot={slot} -> ({x:.1f}, {y:.1f}) "
        f"prob={prob:.2f} legal={legal} driver={backend}"
    )


def format_live_log(timings: dict[str, float], state, action) -> str:
    """狀態列。對戰中真的出牌時，末段附上卡名、槽位與落點。"""
    line = f"{format_timings(timings)} {state.screen} {action.kind}"
    if state.screen != "battle" or action.kind != "play" or action.card_slot is None:
        return line
    slot = action.card_slot
    name = "unknown"
    if 0 <= slot < len(state.hand) and state.hand[slot].name:
        name = state.hand[slot].name
    return f"{line} card={name} slot={slot} -> ({action.target_x:.1f}, {action.target_y:.1f})"


def _unwrap_firstlight(policy):
    current = policy
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ == "FirstLightPolicy":
            return current
        current = getattr(current, "inner", None)
    return None


def resolve_firstlight_path(root: Path, args) -> Path:
    """--firstlight-weights 直接指定檔案；否則照 --firstlight-model 解析。"""
    explicit = getattr(args, "firstlight_weights", None)
    if explicit:
        return Path(explicit).expanduser()
    return firstlight_weights(root, args.firstlight_model)


def sees_all(path, args) -> bool:
    """這個模型實戰時要不要 --full-view：命令指定，或 live_models.json 寫明。"""
    return bool(getattr(args, "full_view", False)) or live_options(path, getattr(args, "live_models", ())).get("full_view") is True


def load_firstlight(path, args, catalog):
    options = live_options(path, getattr(args, "live_models", ()))
    lead_tower_up = getattr(args, "lead_tower_up", False) or options.get("lead_tower_up") is True
    plain_own_hand = getattr(args, "plain_own_hand", False) or options.get("plain_own_hand") is True
    print(f"手上的進化卡當普通版給模型看：{'開' if plain_own_hand else '關'}", flush=True)
    print(f"領先一塔時照常出牌：{'開' if lead_tower_up else '關'}；完整資訊：{'開' if sees_all(path, args) else '關'}", flush=True)
    return FirstLightPolicy.load(
        str(path), catalog=catalog, temperature=float(args.temperature),
        device=getattr(args, "policy_device", None), lead_tower_up=lead_tower_up,
        plain_own_hand=plain_own_hand,
    )


def replace_firstlight(engine, firstlight):
    """局間換上新載入的模型；有 TacticalGuard 時只換它包著的那一層。"""
    if type(engine.policy).__name__ == "FirstLightPolicy":
        engine.policy = firstlight
    else:
        engine.policy.inner = firstlight
    return engine.policy


def resolve_pure_model(kind: str, *, pure_model: bool, use_tactical_guard: bool) -> bool:
    """firstlight 預設純模型。--use-tactical-guard 把斬殺與幾何吸點加回來。"""

    if use_tactical_guard:
        return False
    if pure_model or kind == "firstlight":
        return True
    return False


def build_policy(args, catalog, arena, root: Path):
    """auto：有 FirstLight 權重就用它，否則 bc_policy.pt，最後才是規則。

    純模型把網路的 (kind, card_slot, target_x, target_y) 直接交給 Humanizer。
    """

    def guard(inner, *, bypass: bool) -> TacticalGuard:
        return TacticalGuard(
            inner,
            catalog,
            arena.anchors,
            snap_radius=arena.snap_radius,
            spread_radius=arena.spread_radius,
            spread_distance=arena.spread_distance,
            kite_cards=arena.kite_cards,
            building_cards=arena.building_cards,
            bypass_geometry_snap=bypass,
        )

    kind = args.policy
    if kind == "auto":
        if getattr(args, "firstlight_weights", None):
            kind = "firstlight"
        elif available_firstlight(root, args.firstlight_model):
            kind = "firstlight"
        elif (root / "models" / "bc_policy.pt").is_file():
            kind = "bc"
        else:
            kind = "rule"
    pure = resolve_pure_model(
        kind,
        pure_model=bool(getattr(args, "pure_model", False)),
        use_tactical_guard=bool(getattr(args, "use_tactical_guard", False)),
    )
    if kind == "firstlight":
        path = resolve_firstlight_path(root, args)
        if not path.is_file():
            raise SystemExit(f"找不到 FirstLight 權重 {path}")
        policy = load_firstlight(path, args, catalog)
        if pure:
            print(f"決策 FirstLightPolicy {path} 純模型", flush=True)
            return policy
        print(f"決策 FirstLightPolicy {path} + TacticalGuard", flush=True)
        return guard(policy, bypass=False)
    if kind == "bc":
        path = root / "models" / "bc_policy.pt"
        if not path.is_file():
            raise SystemExit(f"找不到 {path}")
        policy = BCPolicy.load(str(path))
        if pure:
            print("決策 BCPolicy 純模型", flush=True)
            return policy
        print("決策 BCPolicy", flush=True)
        return guard(policy, bypass=True)
    policy = RulePolicy(catalog)
    if pure:
        print("決策 RulePolicy 純模型", flush=True)
        return policy
    print("決策 RulePolicy", flush=True)
    return guard(policy, bypass=False)


def play_is_hud_legal(state, action) -> bool:
    """出牌當下：槽位亮著、聖水夠、落點在 18×32 場地內。"""

    if action.kind != "play" or action.card_slot is None:
        return False
    slot = action.card_slot
    if not 0 <= slot < len(state.hand):
        return False
    card = state.hand[slot]
    if not card.ready or not card.name or card.cost <= 0:
        return False
    if state.own_elixir + 0.15 < card.cost:
        return False
    if action.target_x is None or action.target_y is None:
        return False
    return 0.0 <= float(action.target_x) <= 18.0 and 0.0 <= float(action.target_y) <= 32.0


class LiveMeter:
    """一局裡的合法出牌、牌序漂移、落點誤差。不改感知或決策。"""

    def __init__(self, log_path: Path | None, catalog, *, max_matches: int = 0, clock=None) -> None:
        self.log_path = log_path
        self.catalog = catalog
        self.max_matches = int(max_matches)
        self.matches_done = 0
        self.finished = False
        self._in_battle = False
        self._end_screen = None
        self._frame = 0
        self._prev_names: tuple | None = None
        self._prev_next: str | None = None
        self._stable = 0
        self._prev_opp_log: tuple[str, ...] = ()
        self._prev_opp_hand: tuple[str, ...] | None = None
        self._seen_tracks: set[int] = set()
        self.pending: list[dict] = []
        self.plays: list[dict] = []
        self.own_rotations = 0
        self.own_mismatches = 0
        self.opp_locked_plays = 0
        self.opp_drifts = 0
        self._reset_latency()
        # 終局判定：進過 battle 才結算，用單調時鐘，不用可能凍結的 state.elapsed_s。
        self._clock = clock if clock is not None else time.perf_counter
        self._pending_since: float | None = None
        self._match_outcome: str | None = None
        self._terminal_timeout = False
        self._events: list[dict] = []
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")

    def _reset_latency(self) -> None:
        self._frame_ms: list[float] = []
        self._react_ms: list[float] = []
        self._touch_ms: list[float] = []
        self._steps_from: tuple[float, int] | None = None
        self._steps_to: tuple[float, int] | None = None

    def note_model(self, row: dict) -> None:
        """實際載入的模型。之後的對局都由它決策，直到下一筆 model。"""
        self._write(row)

    def observe(self, state, action, *, timing: dict | None = None) -> None:
        """timing：react_ms 擷取開始到決定完成、touch_ms 送出觸控、policy_steps 累計推論次數。"""
        self._frame += 1
        screen = state.screen
        if screen == "battle":
            if not self._in_battle:
                self._begin_match()
            self._in_battle = True
            # 瞬間誤判又回到原戰鬥：取消待結算，不計局。
            self._pending_since = None
            self._rotations(state)
            self._opponent(state)
            self._spawns(state)
            if timing is not None:
                self._note_timing(state, timing)
            if action.kind == "play":
                self._play(state, action, timing)
            elif action.kind == "ability":
                self._write({"kind": "ability", "match": self.matches_done + 1, "t": round(state.elapsed_s, 2),
                             "card": action.ability, "elixir": round(float(state.own_elixir), 2)})
            return
        # 非對戰畫面
        if not self._in_battle:
            # 開局前的大廳、寶箱等，沒進過 battle，不產生虛構比賽。
            self._end_screen = screen
            return
        if screen in ("victory", "defeat"):
            self._settle(screen)
            return
        # 普通非對戰畫面：先進入待結算，不立即寫 outcome=null。
        now = self._clock()
        if self._pending_since is None:
            self._pending_since = now
            self._end_screen = None
            self._events.append({"kind": "non_battle"})
            return
        if now - self._pending_since >= SETTLE_TIMEOUT_S:
            self._settle(None, terminal_timeout=True)

    def _note_timing(self, state, timing: dict) -> None:
        self._frame_ms.append(float(timing["react_ms"]))
        steps = timing.get("policy_steps")
        if steps is not None:
            point = (float(state.elapsed_s), int(steps))
            # 換局或時鐘倒退時重新起算。
            if self._steps_from is None or point[0] < self._steps_from[0]:
                self._steps_from = point
            self._steps_to = point

    def _settle(self, outcome: str | None, *, terminal_timeout: bool = False) -> None:
        self._match_outcome = outcome
        self._terminal_timeout = terminal_timeout
        self._end_screen = outcome
        self._in_battle = False
        self._pending_since = None
        self._events.append(
            {"kind": "outcome", "outcome": outcome} if outcome is not None else {"kind": "timeout"}
        )
        self._close_match()

    @property
    def in_match(self) -> bool:
        return self._in_battle

    def take_events(self) -> list[dict]:
        """跑者迴圈取走這幾幀的終局事件（存原圖用），取走即清空。"""
        events, self._events = self._events, []
        return events

    def _begin_match(self) -> None:
        self._end_screen = None
        self._match_outcome = None
        self._terminal_timeout = False
        self._pending_since = None
        self._prev_names = None
        self._prev_next = None
        self._stable = 0
        self._prev_opp_log = ()
        self._prev_opp_hand = None
        self._seen_tracks = set()
        self.pending = []
        self._reset_latency()

    def _write(self, row: dict) -> None:
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _rotations(self, state) -> None:
        names = tuple(slot.name for slot in state.hand)
        nxt = None if state.next_card is None else state.next_card.name
        if self._prev_names is not None and names == self._prev_names and nxt == self._prev_next:
            self._stable += 1
        else:
            if (
                self._prev_names is not None
                and self._stable >= 4
                and names != self._prev_names
            ):
                for old, new in zip(self._prev_names, names):
                    if not old or not new or old == new:
                        continue
                    self.own_rotations += 1
                    mismatch = bool(self._prev_next) and new != self._prev_next
                    if mismatch:
                        self.own_mismatches += 1
                    self._write(
                        {
                            "kind": "rotation",
                            "match": self.matches_done + 1,
                            "t": round(state.elapsed_s, 2),
                            "left": old,
                            "entered": new,
                            "expected_next": self._prev_next,
                            "mismatch": mismatch,
                        }
                    )
            self._stable = 0
        self._prev_names = names
        self._prev_next = nxt

    def _opponent(self, state) -> None:
        cycle = state.opponent_cycle
        log = tuple(cycle.play_log)
        if len(log) > len(self._prev_opp_log) and self._prev_opp_hand:
            for card in log[len(self._prev_opp_log) :]:
                self.opp_locked_plays += 1
                drift = card not in self._prev_opp_hand
                if drift:
                    self.opp_drifts += 1
                self._write(
                    {
                        "kind": "opponent_play",
                        "match": self.matches_done + 1,
                        "t": round(state.elapsed_s, 2),
                        "card": card,
                        "predicted_hand": list(self._prev_opp_hand),
                        "drift": drift,
                    }
                )
        self._prev_opp_log = log
        self._prev_opp_hand = cycle.hand

    def _play(self, state, action, timing: dict | None = None) -> None:
        slot = int(action.card_slot)
        card = state.hand[slot]
        legal = play_is_hud_legal(state, action)
        kind = ""
        if self.catalog is not None and card.name:
            stats = self.catalog.get(card.name)
            kind = "" if stats is None else stats.kind
        row = {
            "kind": "play",
            "match": self.matches_done + 1,
            "t": round(state.elapsed_s, 2),
            "slot": slot,
            "card": card.name,
            "ready": bool(card.ready),
            "cost": int(card.cost),
            "elixir": round(float(state.own_elixir), 2),
            "x": None if action.target_x is None else round(float(action.target_x), 2),
            "y": None if action.target_y is None else round(float(action.target_y), 2),
            "hud_legal": legal,
            "card_kind": kind,
        }
        if timing is not None:
            row["react_ms"] = round(float(timing["react_ms"]), 1)
            row["touch_ms"] = round(float(timing["touch_ms"]), 1)
            self._react_ms.append(row["react_ms"])
            self._touch_ms.append(row["touch_ms"])
        self.plays.append(row)
        self._write(row)
        if kind != "spell":
            self.pending.append(
                {
                    "t": float(state.elapsed_s),
                    "name": card.name,
                    "x": float(action.target_x or 0.0),
                    "y": float(action.target_y or 0.0),
                    "matched": False,
                    "expired": False,
                    "error": None,
                }
            )

    def _spawns(self, state) -> None:
        now = float(state.elapsed_s)
        for unit in state.units:
            if unit.side != "ally" or unit.track_id is None:
                continue
            if unit.track_id in self._seen_tracks:
                continue
            self._seen_tracks.add(unit.track_id)
            for item in self.pending:
                if item["matched"] or item["expired"]:
                    continue
                delay = now - item["t"]
                if delay < 0.35 or delay > 2.2:
                    continue
                if item["name"] and unit.name != item["name"]:
                    continue
                error = ((unit.x - item["x"]) ** 2 + (unit.y - item["y"]) ** 2) ** 0.5
                item["matched"] = True
                item["error"] = error
                self._write(
                    {
                        "kind": "spawn",
                        "match": self.matches_done + 1,
                        "t": round(now, 2),
                        "card": unit.name,
                        "error_tiles": round(error, 3),
                    }
                )
                break
        for item in self.pending:
            if item["matched"] or item["expired"]:
                continue
            if now - item["t"] > 2.2:
                item["expired"] = True
                self._write(
                    {
                        "kind": "spawn_miss",
                        "match": self.matches_done + 1,
                        "t": round(now, 2),
                        "card": item["name"],
                    }
                )

    def _close_match(self) -> None:
        for item in self.pending:
            if not item["matched"] and not item["expired"]:
                item["expired"] = True
        self.matches_done += 1
        summary = self.summary()
        summary["kind"] = "match"
        self._write(summary)
        print(
            f"第 {self.matches_done} 局 "
            f"合法出牌 {summary['legal_plays']}/{summary['plays']} "
            f"牌序漂移 {summary['cycle_drifts']} "
            f"落點誤差 {summary['placement_error_tiles']} "
            f"結果 {summary['outcome'] or '未讀到'}",
            flush=True,
        )
        if "react_ms_p50" in summary:
            print(
                f"出牌延遲 中位 {summary['react_ms_p50']:.0f} ms、95% 內 {summary['react_ms_p95']:.0f} ms，"
                f"觸控 {summary['touch_ms_p50']:.0f} ms，每秒決策 {summary.get('policy_hz', 0):.2f} 次",
                flush=True,
            )
        if self.max_matches and self.matches_done >= self.max_matches:
            self.finished = True

    def summary(self) -> dict:
        plays = len(self.plays)
        legal = sum(1 for row in self.plays if row["hud_legal"])
        errors = [item["error"] for item in self.pending if item.get("error") is not None]
        misses = sum(1 for item in self.pending if item.get("expired"))
        mean_error = None if not errors else sum(errors) / len(errors)
        return {
            "matches": self.matches_done if self.matches_done else (1 if self._in_battle else 0),
            "plays": plays,
            "legal_plays": legal,
            "legal_ratio": None if plays == 0 else legal / plays,
            "own_rotations": self.own_rotations,
            "own_draw_mismatches": self.own_mismatches,
            "opponent_locked_plays": self.opp_locked_plays,
            "opponent_cycle_drifts": self.opp_drifts,
            "cycle_drifts": self.own_mismatches + self.opp_drifts,
            "placement_samples": len(errors),
            "placement_misses": misses,
            "placement_error_tiles": None if mean_error is None else round(mean_error, 3),
            "outcome": self._match_outcome,
            "terminal_timeout": self._terminal_timeout,
            **self._latency_summary(),
        }

    def _latency_summary(self) -> dict:
        """出牌延遲（毫秒）與實際決策頻率；沒量到就不列。"""
        row = {}
        for key, values in (("react_ms", self._react_ms), ("touch_ms", self._touch_ms), ("frame_ms", self._frame_ms)):
            if values:
                ordered = sorted(values)
                row[f"{key}_p50"] = round(ordered[len(ordered) // 2], 1)
                row[f"{key}_p95"] = round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 1)
        if self._steps_from is not None and self._steps_to[0] > self._steps_from[0]:
            span = self._steps_to[0] - self._steps_from[0]
            row["policy_hz"] = round((self._steps_to[1] - self._steps_from[1]) / span, 2)
        return row


class DecisionTrace:
    """預設關閉的逐幀決策診斷，跟 metrics 的 jsonl 分開存、格式隔離。"""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._frame = 0
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def next_frame(self) -> int:
        self._frame += 1
        return self._frame

    def record(self, row: dict) -> None:
        if self.path is None:
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def record_frame(
        self, mono, state, action, gesture, policy, *,
        driver_called: bool, error: Exception | None = None,
    ) -> None:
        row = decision_trace_row(
            self.next_frame(), mono, state, action, gesture, policy, driver_called=driver_called
        )
        if error is not None:
            row["execution_error"] = {"type": type(error).__name__, "message": str(error)}
        self.record(row)


def decision_trace_row(frame_no, mono, state, action, gesture, policy, *, driver_called: bool) -> dict:
    """同一幀串起：畫面 → 推論 → 模型輸出 → 解碼 → engine 最終動作 → 手勢/驅動。"""
    hand = [{"name": slot.name, "ready": bool(slot.ready), "cost": int(slot.cost)} for slot in state.hand]
    row = {
        "kind": "decision",
        "full_view": state.full_view,
        "frame": frame_no,
        "mono": round(float(mono), 4),
        "elapsed_s": round(float(state.elapsed_s), 3),
        "screen": state.screen,
        "elixir": round(float(state.own_elixir), 2),
        "hand": hand,
        # 保留舊欄位的精度與格式；重播使用以下未四捨五入的狀態。
        "mono_exact": float(mono),
        "elapsed_s_exact": float(state.elapsed_s),
        "time_left_s": None if state.time_left_s is None else float(state.time_left_s),
        "phase": state.phase,
        "overtime": state.overtime,
        "own_elixir": float(state.own_elixir),
        "hand_details": [asdict(slot) for slot in state.hand],
        "own_deck": list(state.own_deck),
        "next_card": None if state.next_card is None else asdict(state.next_card),
        "units": [asdict(unit) for unit in state.units],
        "towers": {name: asdict(tower) for name, tower in state.towers.items()},
        "opponent_elixir": asdict(state.opponent_elixir),
        "opponent_cycle": asdict(state.opponent_cycle),
    }
    if policy is not None:
        row["policy"] = dict(getattr(policy, "last_trace", None) or {})
        adapter = getattr(policy, "adapter", None)
        if getattr(adapter, "lead_tower_up", False):
            row["lead_tower_up"] = adapter.shown_up if row["policy"].get("inferred") else None
    row["engine"] = {
        "action": action.kind,
        "reason": getattr(action, "reason", ""),
        "slot": None if getattr(action, "card_slot", None) is None else int(action.card_slot),
        "target": None
        if getattr(action, "target_x", None) is None
        else [round(float(action.target_x), 2), round(float(action.target_y), 2)],
    }
    if action.kind == "ability":
        row["engine"]["ability"] = action.ability
    # 按鈕亮著、聖水也夠，模型這一步可以選技能。
    row["abilities"] = [button.name for button in state.abilities]
    row["gesture"] = gesture is not None and bool(getattr(gesture, "samples", ()))
    row["driver_called"] = bool(driver_called)
    return row


def run(args) -> int:
    live = args.mode == "live"
    mumu_capture = args.capture == "mumu"
    if live and mumu_capture != (args.driver == "mumu"):
        raise SystemExit("實戰若使用 MuMu SDK，請同時指定 --capture mumu --driver mumu，避免點到不同實例。")
    if not args.window_title and (args.capture == "window" or (live and args.driver == "sendinput")):
        raise SystemExit("視窗擷取或 SendInput 需要 --window-title 指定模擬器視窗。")
    if not mumu_capture:
        return _run(args, None)

    mumu = None
    try:
        mumu = load_mumu(args.mumu_root, args.window_title, args.mumu_index)
        mumu.open()
        return _run(args, mumu)
    except MumuError as exc:
        print(f"MuMu 無法使用：{exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if mumu is not None:
            mumu.close()


def _run(args, mumu) -> int:
    import cv2

    root = Path(__file__).resolve().parents[1]
    arena = load_arena(args.arena)
    catalog = load_catalog(args.cards)
    source = (
        MumuCaptureSource(mumu) if args.capture == "mumu"
        else WindowCaptureSource(args.window_title, viewport_crop=arena.viewport_crop)
    )
    general, special = getattr(args, "follow_training", None), getattr(args, "deck_training", None)
    deck = parse_deck(args.deck, catalog)
    last_deck = root / "runs" / "last_deck.json"
    args.live_models = live_models(root)
    # 自動對戰指定訓練目錄或權重時沒有 --deck-training，照指定的打，不換成現用版本。
    in_use = args.live_models if special else ()
    follow = training_for(deck or read_last_deck(last_deck), general, special, in_use) if general else None
    trained = read_adopted(follow) if follow else None
    if trained is not None:
        args.firstlight_weights = str(trained.path)
    elif follow:
        print(f"{follow} 還沒有採用的訓練版，先用指定的權重。", flush=True)
    policy = build_policy(args, catalog, arena, root)
    decision_trace = DecisionTrace(Path(args.decision_trace) if args.decision_trace else None)
    trace_policy = _unwrap_firstlight(policy) if decision_trace.path is not None else None
    if trace_policy is not None:
        trace_policy.trace_enabled = True
    belief = BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table())
    classifier = build_card_classifier(root / "assets" / "cards")
    hand_reader = (
        LiveCardClassifier(deck, classifier) if deck
        else AutoDeckClassifier(classifier, last_deck=read_last_deck(last_deck))
    )
    hud = HudReader(catalog, hand_reader, evolution_slots(args.evolutions, catalog))
    pure = resolve_pure_model(
        "firstlight" if type(policy).__name__ == "FirstLightPolicy" else args.policy,
        pure_model=bool(args.pure_model),
        use_tactical_guard=bool(args.use_tactical_guard),
    )
    live = args.mode == "live"
    driver = (
        build_driver(
            args.driver,
            arena,
            args.maatouch_host,
            args.maatouch_port,
            args.window_title,
            args.adb_serial,
            mumu=mumu,
        )
        if live
        else None
    )
    engine = Engine(
        belief,
        policy,
        catalog,
        arena,
        hud=hud,
        # 379 次實戰出牌，兩種手勢遊戲都收、落點一樣準；拖曳平均 82 ms，點兩下 216 ms，少掉的時間就是反應更快。
        humanizer=Humanizer(drag_probability=1.0),
        driver=driver,
        execute=live,
        pace=live,
        bc_weights=None,
        pure_model=pure,
        own_deck=deck or hand_reader.deck,
        detector=load_detector(args.detector, args.detector_conf, args.extra_detector),
        full_view=sees_all(resolve_firstlight_path(root, args), args),
        laugh=laugh_sender(live and getattr(args, "laugh", False),
                           (Path(args.decision_trace).parent if args.decision_trace else root / "runs") / "emote"),
    )
    if decision_trace.path is not None:
        def trace_execution_failure(state, action, gesture, driver_called: bool, error: Exception) -> None:
            # tick_frame 會重新拋出例外，不會回傳 TickResult；在還有局勢與動作時記錄。
            decision_trace.record_frame(
                time.perf_counter(), state, action, gesture, trace_policy,
                driver_called=driver_called, error=error,
            )

        engine.on_execution_failure = trace_execution_failure
    engine.card_level = None if trained is None else trained.card_level
    match_clock = MatchClock(SETTLE_TIMEOUT_S)
    last_print = time.perf_counter()
    fps_origin = last_print
    fps_frames = 0
    last_preview = None
    window = "cr-agent dry-run"
    overlay_dir = Path(args.overlay_dir) if args.overlay_dir else None
    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)
    meter = None
    if args.metrics_log or args.max_matches or overlay_dir is not None:
        meter = LiveMeter(
            Path(args.metrics_log) if args.metrics_log else None,
            catalog,
            max_matches=args.max_matches,
        )
    firstlight = _unwrap_firstlight(engine.policy)
    follower = None
    if firstlight is not None:
        row = describe_model(firstlight, resolve_firstlight_path(root, args), trained)
        print(format_model(row), flush=True)
        if meter is not None:
            meter.note_model(row)
        if follow:
            follower = ModelFollower(
                follow,
                lambda path: load_firstlight(path, args, catalog),
                trained,
            )
    ending_dir = None
    ending_seq = 0
    if overlay_dir is not None:
        ending_dir = overlay_dir / "ending"
    mode_label = "LIVE" if live else "DRY-RUN"
    overlay_index = 0
    last_raw_at = 0.0
    warnings = LiveWarnings()
    try:
        source.open()
        while True:
            frame = None
            result = None
            failure = None
            action = wait_action()
            gesture = None
            canvas = None
            if follower is not None and not engine.in_battle and (meter is None or not meter.in_match):
                swapped = follower.poll(time.perf_counter())
                if swapped is not None:
                    trained, firstlight = swapped
                    policy = replace_firstlight(engine, firstlight)
                    engine.card_level = trained.card_level
                    engine.full_view = sees_all(trained.path, args)
                    if trace_policy is not None:
                        firstlight.trace_enabled = True
                        trace_policy = firstlight
                    row = describe_model(firstlight, trained.path, trained)
                    print(format_model(row), flush=True)
                    if meter is not None:
                        meter.note_model(row)
            started = time.perf_counter()
            try:
                if live and emergency_stop_requested():
                    print("緊急停止")
                    return 0
                frame = source.grab()
                if trace_policy is not None:
                    # 戰術斬殺可能不呼叫 FirstLight，不能沿用上一幀的推論資訊。
                    trace_policy.last_trace.clear()
                if not deck and hand_reader.deck != engine.own_deck:
                    engine.own_deck = hand_reader.deck
                    print("認出牌組：" + (", ".join(engine.own_deck) or "手牌和原本不同，重新辨識中"), flush=True)
                    if len(engine.own_deck) == 8:
                        last_deck.parent.mkdir(parents=True, exist_ok=True)
                        last_deck.write_text(json.dumps(engine.own_deck), encoding="utf-8")
                        if follower is not None:
                            follower.follow(training_for(engine.own_deck, general, special, in_use))
                if not deck:
                    hand_reader.learning = engine.in_battle
                result = tick_match(engine, match_clock, frame, time.perf_counter())
                total_ms = (time.perf_counter() - started) * 1000.0
                action, gesture = suppress_off_battle(result.state, result.action, result.gesture)
                if not live or overlay_dir is not None:
                    canvas = draw_debug(frame.image, arena, result.state, gesture, mode_label)
            except (KeyboardInterrupt, MumuError):
                raise
            except Exception as exc:
                failure = exc
                if not live and frame is not None and getattr(frame, "image", None) is not None:
                    canvas = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
            now = time.perf_counter()
            warnings.observe_capture(now, frame.image if frame is not None else None,
                                     rejected_black=isinstance(failure, BlankCaptureError))
            warnings.observe_screen(now, result.state.screen if result is not None else None)
            fps_frames += 1
            fps_span = now - fps_origin
            fps_value = fps_frames / fps_span if fps_span > 0 else 0.0
            played = result is not None and result.state.screen == "battle" and action.kind == "play"
            due = now - last_print >= 1.0
            if result is not None and (played or due):
                cap_ms = float(result.timings_ms.get("cap", source.last_capture_ms))
                print(format_status_log(fps_value, cap_ms, result.timings_ms, result.state))
                if played:
                    decided = _unwrap_firstlight(policy)
                    detail = getattr(decided, "last_decision", {}) if decided is not None else {}
                    backend = "none"
                    if driver is not None and hasattr(driver, "backend_name"):
                        backend = driver.backend_name()
                    line = format_play_diag(action, detail, backend, result.state.hand)
                    if line is not None:
                        print(line)
                if due:
                    fps_frames = 0
                    fps_origin = now
                last_print = now
            elif due:
                print(f"fps={fps_value:.1f} cap={source.last_capture_ms:.1f}ms capture_failed {failure}")
                fps_frames = 0
                fps_origin = now
                last_print = now
            if meter is not None and result is not None:
                touch_ms = result.timings_ms.get("execute", 0.0)
                meter.observe(result.state, action, timing={
                    "react_ms": total_ms - touch_ms,
                    "touch_ms": touch_ms,
                    "policy_steps": None if firstlight is None else firstlight.policy_steps,
                })
                # 終局轉場／勝負／逾時：先存沒有 overlay 的原圖，再判斷是否提前退出。
                if ending_dir is not None and frame is not None and getattr(frame, "image", None) is not None:
                    for event in meter.take_events():
                        ending_seq += 1
                        save_ending_raw(ending_dir, frame.image, result.state.screen, now, ending_seq)
            if decision_trace.path is not None and result is not None:
                decision_trace.record_frame(
                    now,
                    result.state,
                    result.action,
                    result.gesture,
                    trace_policy,
                    driver_called=live and result.gesture is not None,
                )
            if meter is not None and result is not None and meter.finished:
                print(json.dumps(meter.summary(), ensure_ascii=False), flush=True)
                return 0
            if overlay_dir is not None and canvas is not None and result is not None and result.state.screen == "battle":
                overlay_index += 1
                frame_name = f"f{overlay_index:06d}.jpg"
                save_raw = should_save_raw(now, last_raw_at)
                save_overlay_and_raw(overlay_dir, frame_name, canvas, frame.image, save_raw=save_raw)
                if save_raw:
                    last_raw_at = now
                record = prediction_record(result.state)
                record["frame"] = frame_name
                write_sidecar(sidecar_path(overlay_dir, frame_name), record)
            if not live:
                key, last_preview = pump_preview(window, canvas, last_preview)
                if key in (27, ord("q")):
                    return 0
    except KeyboardInterrupt:
        print("中斷")
        return 0
    finally:
        if follower is not None:
            follower.close()
        try:
            if live:
                release_all(driver)
        finally:
            source.close()
            if not live:
                cv2.destroyAllWindows()


def replay_overlay_dir(overlay_dir: str | Path, arena_path: str, cards_path: str) -> int:
    """把已存的畫面再跑一次感知，逐幀寫 sidecar。給評估用，不送點擊。"""

    import cv2

    from cr_agent.perception.capture import Frame
    from cr_agent.policy.base import WaitPolicy

    folder = Path(overlay_dir)
    files = sorted(folder.glob("f*.jpg"))
    if not files:
        raise SystemExit(f"{folder} 沒有 f*.jpg")
    root = Path(__file__).resolve().parents[1]
    arena = load_arena(arena_path)
    catalog = load_catalog(cards_path)
    belief = BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table())
    hud = HudReader(catalog, build_card_classifier(root / "assets" / "cards"))
    engine = Engine(
        belief,
        WaitPolicy(),
        catalog,
        arena,
        hud=hud,
        execute=False,
        pace=False,
    )
    written = 0
    for index, path in enumerate(files, start=1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise SystemExit(f"讀不到 {path.name}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elapsed = index / 20.0
        frame = Frame(rgb, int(rgb.shape[1]), int(rgb.shape[0]), elapsed)
        result = engine.tick_frame(frame, elapsed)
        record = prediction_record(result.state)
        record["frame"] = path.name
        write_sidecar(sidecar_path(folder, path.name), record)
        written += 1
        if index == 1 or index % 50 == 0 or index == len(files):
            print(f"sidecar {index}/{len(files)} {path.name} {record['screen']}", flush=True)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="實機感知與操作。預設 dry-run，不送點擊。")
    parser.add_argument("--window-title", default="", help="視窗標題關鍵字；MuMu 有多個實例時用來比對名稱")
    parser.add_argument("--capture", choices=("window", "mumu"), default="window")
    parser.add_argument("--driver", choices=("sendinput", "maatouch", "mumu"), default="sendinput")
    parser.add_argument("--mumu-root", help="MuMu 安裝根目錄（預設自動尋找）")
    parser.add_argument("--mumu-index", type=int, help="指定已啟動的 MuMu 實例編號")
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument(
        "--policy",
        choices=("auto", "firstlight", "bc", "rule"),
        default="auto",
        help="auto 依序嘗試 FirstLight 權重、bc_policy.pt、規則",
    )
    parser.add_argument(
        "--firstlight-model",
        choices=("everlight", "hog26", "general", "il", "everlight_vision_ppo"),
        default="everlight",
    )
    parser.add_argument(
        "--firstlight-weights",
        default=None,
        help="直接指定 FirstLight 決策權重檔，覆蓋 --firstlight-model 的路徑解析。",
    )
    parser.add_argument(
        "--policy-device",
        choices=("cpu", "cuda"),
        default=None,
        help="決策模型用哪裡算，預設有顯示卡就用。訓練同時在跑時，cpu 約 120 ms，搶顯示卡則約 400 ms。",
    )
    parser.add_argument(
        "--follow-training",
        default=None,
        metavar="DIR",
        help="訓練輸出目錄。載入目前採用的 round-N/policy.pt，並在兩局之間換上新採用的版本；"
        "還沒有採用版本時用 --firstlight-weights。",
    )
    parser.add_argument(
        "--deck-training",
        default=None,
        metavar="DIR",
        help="專練一副牌的目錄。這局（或上次認出）的牌組就是那副牌時，改跟這個目錄。",
    )
    parser.add_argument(
        "--pure-model",
        action="store_true",
        help="跳過 TacticalGuard。--policy 解析成 firstlight 時本來就會開。",
    )
    parser.add_argument(
        "--use-tactical-guard",
        action="store_true",
        help="即使是 FirstLight 也套用斬殺接管與幾何吸點。",
    )
    parser.add_argument("--deck", default=None, help="自己的 8 張牌，逗號分隔。給了就用實機卡面比對，並把完整牌組交給模型。")
    parser.add_argument("--evolutions", default=None, help="放在進化格的牌，逗號分隔。")
    parser.add_argument("--detector", default=None, help="指定單位偵測權重。不給就照 models/ 的預設順序。")
    parser.add_argument("--extra-detector", default=None, help="補充權重：只用來認 --detector 沒學過的卡。")
    parser.add_argument("--detector-conf", type=float, default=0.35, help="配合 --detector 使用的信心門檻。")
    parser.add_argument("--arena", default="configs/arena_calibration.yaml")
    parser.add_argument("--cards", default="configs/cards.yaml")
    parser.add_argument("--maatouch-host", default="127.0.0.1")
    parser.add_argument("--maatouch-port", type=int, default=1111)
    parser.add_argument(
        "--adb-serial",
        default=None,
        help="手動指定 ADB 序號。未指定時先看 adb devices，再試 MuMu 常見埠。",
    )
    parser.add_argument("--full-view", action="store_true",
                        help="也讓模型看到飛行中的法術、場上的滾木、國王塔是否啟動、對手的牌多久回手。只給練過這些的版本用。")
    parser.add_argument("--plain-own-hand", action="store_true",
                        help="模型訓練時沒有進化卡：手上的進化卡當普通版給它看。live_models.json 也能寫 plain_own_hand。")
    parser.add_argument("--lead-tower-up", action="store_true",
                        help="領先一塔、正規時間最後 35 秒，把倒掉的那座塔當成還有血交給模型，讓它照常出牌。")
    parser.add_argument("--laugh", action="store_true", help="對戰中不忙的時候隨機發大笑的表情。預設關。")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 為確定性 argmax；大於 0 才做溫度採樣。")
    parser.add_argument("--overlay-dir", default=None, help="對戰中把帶讀數的畫面逐幀存成 jpg。")
    parser.add_argument("--metrics-log", default=None, help="合法出牌、牌序、落點的 jsonl。")
    parser.add_argument("--max-matches", type=int, default=0, help="打完這麼多局就停。0 表示一直跑。")
    parser.add_argument(
        "--decision-trace",
        default=None,
        help="逐幀決策診斷 jsonl（預設關閉）：推論、gate mask、解碼、engine 最終動作。",
    )
    return parser


def keep_full_speed() -> None:
    """不讓 Windows 把這個背景程序放到省電核心：同樣的畫面，一輪 265 ms 會變成 150 ms。"""
    if os.name != "nt":
        return
    import ctypes

    class Throttling(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    wanted = Throttling(1, 1, 0)  # 版本 1；管執行速度這一項；不要省電。
    # 4 是 ProcessPowerThrottling。舊版 Windows 沒有這一項，失敗就照舊。
    kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, ctypes.byref(wanted), ctypes.sizeof(wanted))


def main() -> int:
    keep_full_speed()
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
