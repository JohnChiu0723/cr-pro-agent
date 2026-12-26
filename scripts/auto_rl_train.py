"""訓練營或私人部落友誼戰的無人值守自我對弈。

載入 models/bc_policy.pt，不從隨機點擊開始。每 N 場在 CUDA 上做一次
PPO / 優勢加權行為克隆，寫回同一份權重，每 20 場另存 checkpoints。
非對戰連續 60 秒會點安全區再重開。不進天梯。
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.exec.humanizer import Gesture, TouchSample
from cr_agent.perception.hud_reader import detect_screen_state
from cr_agent.policy.bc_policy import featurize
from cr_agent.policy.reward import SpellLedger, step_reward
from cr_agent.policy.rl_update import label_from_command, policy_gradient_step


OK = (360.0, 1110.0)
CAMP = (360.0, 900.0)
WAKE = (360.0, 640.0)
FRIENDLY = (200.0, 980.0)
ACCEPT = (520.0, 780.0)
# 720 寬的友誼戰選單：錦標賽標準，卡牌鎖在 11 等。
TOURNAMENT = (360.0, 560.0)
LEVEL_11 = (360.0, 680.0)


@dataclass(frozen=True)
class UiAction:
    name: str
    x: float
    y: float
    y2: float | None = None
    side: str = ""


def _click(name: str, point: tuple[float, float], side: str = "") -> UiAction:
    return UiAction(name, point[0], point[1], side=side)


class CampFlow:
    """打完點確定，再點訓練營。連續非對戰 stuck_s 秒就先點畫面中央喚醒。"""

    def __init__(self, *, end_s: float = 2.0, stuck_s: float = 60.0, manual_lobby: bool = False) -> None:
        self.end_s = float(end_s)
        self.stuck_s = float(stuck_s)
        self.matches = 0
        self.just_finished = False
        self._queue: list[UiAction] = []
        self._non_since: float | None = None
        self._saw_battle = False
        self._end_sent = False
        self._next_recover = 0.0
        self._last_seek = -1e9
        self._boot = True
        self.manual_lobby = manual_lobby

    def consume_finished(self) -> bool:
        flag = self.just_finished
        self.just_finished = False
        return flag

    def update(self, screen: str, now: float) -> UiAction | None:
        if screen == "battle":
            self._non_since = None
            self._saw_battle = True
            self._end_sent = False
            self._boot = False
            self._queue.clear()
            return None
        if self._non_since is None:
            self._non_since = now
        if self.manual_lobby:
            if self._saw_battle and not self._end_sent and now - self._non_since >= self.end_s:
                self._end_sent = True
                self.matches += 1
                self.just_finished = True
            return None
        if self._queue:
            return self._queue.pop(0)
        held = now - self._non_since
        if held >= self.stuck_s and now >= self._next_recover:
            self._next_recover = now + self.stuck_s
            self._queue = [_click("wake", WAKE), _click("ok", OK), _click("camp", CAMP)]
            return self._queue.pop(0)
        if self._saw_battle and not self._end_sent and held >= self.end_s:
            self._end_sent = True
            self.matches += 1
            self.just_finished = True
            self._boot = False
            self._queue = [_click("ok", OK), _click("camp", CAMP)]
            return self._queue.pop(0)
        if not self._saw_battle and (self._boot or now - self._last_seek >= self.end_s):
            self._boot = False
            self._last_seek = now
            return _click("camp", CAMP)
        return None


class FriendlyFlow:
    """兩邊都離開對戰後，主持方發友誼戰、另一方接受。任一邊卡 60 秒就喚醒那一邊。"""

    def __init__(self, *, end_s: float = 2.0, stuck_s: float = 60.0) -> None:
        self.end_s = float(end_s)
        self.stuck_s = float(stuck_s)
        self.matches = 0
        self.just_finished = False
        self._queue: list[UiAction] = []
        self._host_non: float | None = None
        self._guest_non: float | None = None
        self._host_saw = False
        self._guest_saw = False
        self._end_sent = False
        self._host_recover = 0.0
        self._guest_recover = 0.0
        self._last_invite = -1e9

    def consume_finished(self) -> bool:
        flag = self.just_finished
        self.just_finished = False
        return flag

    def update(self, host: str, guest: str, now: float) -> UiAction | None:
        self._mark("host", host, now)
        self._mark("guest", guest, now)
        if host == "battle" and guest == "battle":
            self._queue.clear()
            self._end_sent = False
            return None
        while self._queue:
            action = self._queue.pop(0)
            if action.side == "host" and host == "battle":
                continue
            if action.side == "guest" and guest == "battle":
                continue
            return action
        if self._stuck(self._host_non, self._host_recover, now):
            self._host_recover = now + self.stuck_s
            self._queue = self._recover("host")
            return self._queue.pop(0)
        if self._stuck(self._guest_non, self._guest_recover, now):
            self._guest_recover = now + self.stuck_s
            self._queue = self._recover("guest")
            return self._queue.pop(0)
        if self._both_ended(now):
            self._end_sent = True
            self.matches += 1
            self.just_finished = True
            self._last_invite = now
            self._queue = self._rematch()
            return self._queue.pop(0)
        if not self._host_saw and not self._guest_saw and now - self._last_invite >= self.end_s:
            self._last_invite = now
            self._queue = self._rematch()
            return self._queue.pop(0)
        return None

    def _mark(self, side: str, screen: str, now: float) -> None:
        if screen == "battle":
            if side == "host":
                self._host_non = None
                self._host_saw = True
            else:
                self._guest_non = None
                self._guest_saw = True
            return
        if side == "host":
            if self._host_non is None:
                self._host_non = now
        elif self._guest_non is None:
            self._guest_non = now

    def _stuck(self, since: float | None, next_at: float, now: float) -> bool:
        if since is None:
            return False
        return now - since >= self.stuck_s and now >= next_at

    def _both_ended(self, now: float) -> bool:
        if self._end_sent or not self._host_saw or not self._guest_saw:
            return False
        if self._host_non is None or self._guest_non is None:
            return False
        return now - self._host_non >= self.end_s and now - self._guest_non >= self.end_s

    def _rematch(self) -> list[UiAction]:
        return [
            _click("ok", OK, "host"),
            _click("ok", OK, "guest"),
            *_level_eleven("host"),
            _click("accept", ACCEPT, "guest"),
        ]

    def _recover(self, side: str) -> list[UiAction]:
        if side == "host":
            return [
                _click("wake", WAKE, "host"),
                _click("ok", OK, "host"),
                *_level_eleven("host"),
                _click("accept", ACCEPT, "guest"),
            ]
        return [
            _click("wake", WAKE, "guest"),
            _click("ok", OK, "guest"),
            _click("accept", ACCEPT, "guest"),
            *_level_eleven("host"),
        ]


def _level_eleven(side: str) -> list[UiAction]:
    """私人部落友誼戰：錦標賽標準、卡牌 11 等。"""

    return [
        _click("friendly", FRIENDLY, side),
        _click("tournament", TOURNAMENT, side),
        _click("level11", LEVEL_11, side),
    ]


def _credit(steps: list[dict], spells: SpellLedger, previous, state) -> None:
    if previous is None or not steps:
        return
    steps[-1]["reward"] += step_reward(previous, state).total
    for index, penalty in spells.advance(state):
        if 0 <= index < len(steps):
            steps[index]["reward"] += penalty


class BattleTrace:
    """對戰幀的特徵、實際動作，以及落到下一幀的密集獎勵。"""

    def __init__(self, card_index: dict[str, int]) -> None:
        self.card_index = dict(card_index)
        self.steps: list[dict] = []
        self.last_state = None
        self.spells = SpellLedger()
        self._prev = None

    def push(self, state, action) -> None:
        if state.screen != "battle":
            return
        self.last_state = state
        _credit(self.steps, self.spells, self._prev, state)
        self.steps.append(
            {
                "features": featurize(state, self.card_index),
                "label": label_from_command(action),
                "reward": 0.0,
                "done": False,
            }
        )
        self.spells.open_from(state, action, len(self.steps) - 1)
        self._prev = state

    def finish(self) -> list[dict]:
        steps = self.steps
        self.steps = []
        self._prev = None
        self.spells.reset()
        if steps:
            steps[-1]["done"] = True
        return steps


class VisionTrace:
    """雙開實戰的純視覺軌跡：V4 觀測、行為機率、密集獎勵。"""

    def __init__(self, policy) -> None:
        self.policy = policy
        self.steps: list[dict] = []
        self.spells = SpellLedger()
        self._prev = None
        self.last_state = None
        self.policy.rollout_sink = []

    def push(self, state, action) -> None:
        if state.screen != "battle":
            return
        self.last_state = state
        _credit(self.steps, self.spells, self._prev, state)
        captured = list(self.policy.rollout_sink or [])
        if self.policy.rollout_sink is not None:
            self.policy.rollout_sink.clear()
        if captured:
            for item in captured:
                self.steps.append(
                    {
                        "batch": item["batch"],
                        "action": item["action"],
                        "old_log_prob": float(item["old_log_prob"]),
                        "state": item.get("state"),
                        "reward": 0.0,
                        "done": False,
                        "kind": "play" if getattr(action, "kind", "wait") == "play" else "wait",
                    }
                )
            self.spells.open_from(state, action, len(self.steps) - 1)
        elif getattr(action, "kind", "") == "play":
            self.steps.append({"reward": 0.0, "done": False, "skip": True})
            self.spells.open_from(state, action, len(self.steps) - 1)
        self._prev = state

    def finish(self) -> list[dict]:
        steps = self.steps
        self.steps = []
        self._prev = None
        self.spells.reset()
        if self.policy.rollout_sink is not None:
            self.policy.rollout_sink.clear()
        if steps:
            steps[-1]["done"] = True
        return steps


class UpdateSession:
    """累積 N 場後更新一次，每 checkpoint_every 場另存 bc_ep<N>.pt。"""

    def __init__(
        self,
        policy,
        weights: Path | str,
        *,
        update_every: int = 5,
        checkpoint_every: int = 20,
        device: str = "cpu",
        lr: float = 3e-4,
        kind: str = "bc",
        teacher=None,
        kl_coef: float = 0.05,
        anchor_path: str | Path | None = None,
        checkpoint_root: str | Path | None = None,
        peers: list | None = None,
    ) -> None:
        self.policy = policy
        self.weights = Path(weights)
        self.update_every = max(1, int(update_every))
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.device = device
        self.lr = lr
        self.kind = kind
        self.teacher = teacher
        self.kl_coef = float(kl_coef)
        self.anchor_path = None if anchor_path is None else Path(anchor_path)
        self.checkpoint_root = None if checkpoint_root is None else Path(checkpoint_root)
        self.peers = list(peers or [])
        self.episodes = 0
        self._since = 0
        self._batch: list[dict] = []
        self.optimizer = None

    def add_match(self, episodes: list[list[dict]]) -> dict | None:
        chunks: list[dict] = []
        for steps in episodes:
            if not steps:
                continue
            tagged = [dict(step) for step in steps]
            tagged[-1]["done"] = True
            chunks.extend(tagged)
        if not chunks:
            return None
        self._batch.extend(chunks)
        self._since += 1
        self.episodes += 1
        result: dict | None = None
        if self._since >= self.update_every and self._batch:
            result = self._update_batch()
            self._batch = []
            self._since = 0
        if self.episodes % self.checkpoint_every == 0:
            checkpoint = self._write_checkpoint()
            if result is None:
                result = {"checkpoint": str(checkpoint)}
            else:
                result["checkpoint"] = str(checkpoint)
        return result

    def _update_batch(self) -> dict:
        if self.kind == "firstlight":
            from cr_agent.policy.firstlight_update import export_firstlight, firstlight_policy_gradient_step

            usable = [step for step in self._batch if step.get("batch") is not None and step.get("action") is not None]
            if not usable:
                return {"steps": 0, "saved": str(self.weights)}
            result = firstlight_policy_gradient_step(
                self.policy.net,
                usable,
                teacher=self.teacher,
                lr=self.lr,
                kl_coef=self.kl_coef,
                device=self.device,
                optimizer=self.optimizer,
            )
            self.optimizer = result.pop("optimizer")
            if self.anchor_path is not None:
                export_firstlight(self.policy.net, self.anchor_path, self.weights, stage="vision-rl", kl_coef=self.kl_coef)
            result["saved"] = str(self.weights)
            self._clear_execution()
            return result
        result = policy_gradient_step(
            self.policy,
            self._batch,
            lr=self.lr,
            device=self.device,
            optimizer=self.optimizer,
        )
        self.optimizer = result.pop("optimizer")
        self.policy.save(str(self.weights))
        result["saved"] = str(self.weights)
        return result

    def _write_checkpoint(self) -> Path:
        if self.kind == "firstlight":
            from cr_agent.policy.firstlight_update import export_firstlight

            folder = self.checkpoint_root or (ROOT / "models" / "checkpoints")
            checkpoint = Path(folder) / f"firstlight_ep{self.episodes}.pt"
            if self.anchor_path is not None:
                export_firstlight(
                    self.policy.net,
                    self.anchor_path,
                    checkpoint,
                    stage="vision-rl",
                    kl_coef=self.kl_coef,
                )
            return checkpoint
        checkpoint = self.weights.parent / "checkpoints" / f"bc_ep{self.episodes}.pt"
        self.policy.save(str(checkpoint))
        return checkpoint

    def _clear_execution(self) -> None:
        for policy in [self.policy, *self.peers]:
            clear = getattr(policy, "clear_execution_cache", None)
            if clear is not None:
                clear()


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


def perform(driver, action: UiAction) -> None:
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


def crown_winner(state) -> int | None:
    """0 是主機（學習者）國王還在、對手國王倒了。兩邊同態當和局。"""

    if state is None:
        return None

    def dead(tower) -> bool:
        if tower is None:
            return False
        ratio = tower.hp_ratio
        if ratio is not None and float(ratio) <= 0.05:
            return True
        hp = tower.hp
        return hp is not None and float(hp) <= 0.05

    towers = getattr(state, "towers", {}) or {}
    ally = dead(towers.get("ally_king"))
    enemy = dead(towers.get("enemy_king"))
    if enemy and not ally:
        return 0
    if ally and not enemy:
        return 1
    return None


def learner_result(state, decisions: int):
    from training.native_self_play.gate import GameResult

    winner = crown_winner(state)
    if winner is None:
        terminal = 0.0
    else:
        terminal = 1.0 if winner == 0 else -1.0
    return GameResult(
        learner_owner=0,
        winner=winner,
        terminal_return=terminal,
        truncated=False,
        opponent_name="everlight",
        decisions=int(decisions),
    )


def reset_match(engine) -> None:
    engine.reset_match()
    inner = getattr(engine.policy, "inner", engine.policy)
    if hasattr(inner, "_memory"):
        inner._memory.clear()
        inner._last_t = -1.0


def _note(result: dict | None) -> None:
    if not result:
        return
    if "loss" in result:
        print(f"更新 loss {result['loss']:.4f}，{result['steps']} 步，裝置 {result['device']}")
    if result.get("saved"):
        print(f"權重 {result['saved']}")
    if result.get("checkpoint"):
        print(f"備份 {result['checkpoint']}")


def run_training_camp(
    *,
    capture,
    clicker,
    engine,
    flow: CampFlow,
    trace: BattleTrace,
    session: UpdateSession,
    clock=time.perf_counter,
    sleep=time.sleep,
    stop=lambda: False,
    max_matches: int = 0,
) -> int:
    origin = None
    updates = 0
    try:
        if hasattr(capture, "open"):
            capture.open()
        while True:
            if stop():
                print("停止訓練")
                return 0
            if max_matches > 0 and session.episodes >= max_matches:
                print(f"達到 {max_matches} 場")
                return 0
            frame = capture.grab()
            if frame is None:
                print("畫面中斷")
                return 0
            now = float(clock())
            screen = detect_screen_state(getattr(frame, "image", frame))
            if screen == "battle":
                if origin is None:
                    reset_match(engine)
                    origin = now
                result = engine.tick_frame(baseline_frame(frame, now), now - origin)
                trace.push(result.state, result.action)
            action = flow.update(screen, now)
            if flow.consume_finished():
                previous = session.episodes
                update = session.add_match([trace.finish()])
                _note(update)
                if flow.manual_lobby and session.episodes > previous:
                    print(f"已完成 {session.episodes} 場", flush=True)
                    if update and "loss" in update:
                        updates += 1
                        print(f"累計更新 {updates} 次", flush=True)
                origin = None
                reset_match(engine)
                if max_matches > 0 and session.episodes >= max_matches:
                    print(f"達到 {max_matches} 場")
                    return 0
            if action is not None and not flow.manual_lobby:
                print(f"點擊 {action.name} ({action.x:.0f}, {action.y:.0f})")
                perform(clicker, action)
                sleep(0.7)
            else:
                sleep(0.02)
    finally:
        try:
            if flow.manual_lobby and callable(release := getattr(clicker, "release", None)):
                release()
        finally:
            close = getattr(capture, "close", None)
            if close is not None:
                close()


def run_dual_friendly(
    *,
    host_capture,
    guest_capture,
    host_click,
    guest_click,
    host_engine,
    guest_engine,
    flow: FriendlyFlow,
    host_trace: BattleTrace,
    guest_trace: BattleTrace,
    session: UpdateSession,
    clock=time.perf_counter,
    sleep=time.sleep,
    stop=lambda: False,
    max_matches: int = 0,
    eval_every: int = 0,
    eval_games: int = 4,
    frozen_policy=None,
    opponent_policies: list | None = None,
    on_eval=None,
) -> int:
    import random

    for source in (host_capture, guest_capture):
        if hasattr(source, "open"):
            source.open()
    host_origin = None
    guest_origin = None
    self_play = 0
    eval_left = 0
    eval_rows: list = []
    bound = None

    def use_guest(policy) -> None:
        nonlocal bound
        if policy is None or bound is policy:
            return
        guest_engine.policy = policy
        reset = getattr(policy, "_reset_memory", None)
        if reset is not None:
            reset()
        bound = policy

    try:
        while True:
            if stop():
                print("停止訓練")
                return 0
            if max_matches > 0 and session.episodes >= max_matches:
                print(f"達到 {max_matches} 場")
                return 0
            host_frame = host_capture.grab()
            guest_frame = guest_capture.grab()
            if host_frame is None or guest_frame is None:
                print("畫面中斷")
                return 0
            now = float(clock())
            host_screen = detect_screen_state(getattr(host_frame, "image", host_frame))
            guest_screen = detect_screen_state(getattr(guest_frame, "image", guest_frame))
            if host_screen == "battle":
                if host_origin is None:
                    if eval_left > 0 and frozen_policy is not None:
                        use_guest(frozen_policy)
                    elif opponent_policies:
                        use_guest(random.choice(opponent_policies))
                    reset_match(host_engine)
                    host_origin = now
                result = host_engine.tick_frame(baseline_frame(host_frame, now), now - host_origin)
                host_trace.push(result.state, result.action)
            if guest_screen == "battle":
                if guest_origin is None:
                    reset_match(guest_engine)
                    guest_origin = now
                result = guest_engine.tick_frame(baseline_frame(guest_frame, now), now - guest_origin)
                guest_trace.push(result.state, result.action)
            action = flow.update(host_screen, guest_screen, now)
            if flow.consume_finished():
                host_steps = host_trace.finish()
                guest_steps = guest_trace.finish()
                if eval_left > 0:
                    eval_rows.append(learner_result(host_trace.last_state, len(host_steps)))
                    eval_left -= 1
                    if eval_left == 0 and on_eval is not None:
                        on_eval(eval_rows, self_play)
                        eval_rows = []
                else:
                    episodes = [host_steps] if opponent_policies else [host_steps, guest_steps]
                    _note(session.add_match(episodes))
                    self_play += 1
                    if eval_every > 0 and frozen_policy is not None and self_play % int(eval_every) == 0:
                        eval_left = max(1, int(eval_games))
                host_origin = None
                guest_origin = None
                reset_match(host_engine)
                reset_match(guest_engine)
                if max_matches > 0 and session.episodes >= max_matches:
                    print(f"達到 {max_matches} 場")
                    return 0
            if action is not None:
                driver = host_click if action.side != "guest" else guest_click
                print(f"{action.side} 點擊 {action.name} ({action.x:.0f}, {action.y:.0f})")
                perform(driver, action)
                sleep(0.7)
            else:
                sleep(0.02)
    finally:
        for source in (host_capture, guest_capture):
            close = getattr(source, "close", None)
            if close is not None:
                close()


def torch_device(name: str) -> str:
    text = str(name).strip().lower()
    if text in {"gpu", "cuda"}:
        return "cuda"
    if text.isdigit():
        return f"cuda:{text}"
    return str(name)


def chosen_window(args) -> str:
    return args.window_1 or args.window


def build_driver(kind: str, arena, window: str, serial: str | None, port: int):
    from cr_agent.exec.input_driver import (
        ADB_SWIPE_MS,
        MaatouchDriver,
        SendInputDriver,
        preferred_emulator_serial,
        resolve_adb,
        run_adb,
    )

    if kind == "adb":
        chosen = serial or preferred_emulator_serial(lambda command: run_adb(command), resolve_adb())
        driver = MaatouchDriver("127.0.0.1", port, arena.screen_to_device, adb_serial=chosen)
        driver._mode = "swipe"
        driver.device_size = driver._query_device_size()
        print(f"ADB {chosen}，拖牌 {ADB_SWIPE_MS} ms")
        return driver
    return SendInputDriver(window, arena.viewport_crop)


def build_engine(policy, catalog, arena, driver, *, execute: bool, detector_weights=None, deck=()):
    from cr_agent.estimator.belief_engine import BeliefEngine
    from cr_agent.exec.humanizer import Humanizer
    from cr_agent.loop.engine import Engine
    from cr_agent.perception.detector import select_detector
    from cr_agent.perception.hud_reader import HudReader, LiveCardClassifier, TemplateCardClassifier, build_card_classifier
    from cr_agent.policy.tactical_guard import TacticalGuard

    guard = TacticalGuard(
        policy,
        catalog,
        arena.anchors,
        snap_radius=arena.snap_radius,
        spread_radius=arena.spread_radius,
        spread_distance=arena.spread_distance,
        kite_cards=arena.kite_cards,
        building_cards=arena.building_cards,
        bypass_geometry_snap=True,
    )
    classifier = (build_card_classifier(ROOT / "assets/cards") if deck
                  else TemplateCardClassifier(ROOT / "assets/cards"))
    if detector_weights:
        from cr_agent.perception.detector import YOLODetector

        detector = YOLODetector(detector_weights, threshold=0.35)
        detector.load()
    else:
        detector = select_detector(calibration=arena)
    return Engine(
        BeliefEngine(catalog.costs(), catalog.evo_map(), catalog.crown_table()),
        guard,
        catalog,
        arena,
        detector=detector,
        hud=HudReader(catalog, LiveCardClassifier(deck, classifier) if deck else classifier),
        humanizer=Humanizer() if execute else None,
        driver=driver if execute else None,
        execute=execute,
        pace=execute,
        bc_weights=None,
        own_deck=deck,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="訓練營或雙開友誼戰的 24 小時自我對弈")
    parser.add_argument("--mode", choices=("training-camp", "dual-friendly"), required=True)
    parser.add_argument("--update-every", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--max-matches", type=int, default=0, help="0 表示一直打到手動停止")
    parser.add_argument("--window", "--window-title", dest="window", default="Android Device-1")
    parser.add_argument("--window-1", default=None, help="預設沿用 --window")
    parser.add_argument("--serial-1", default=None, help="未指定時優先 emulator-5556")
    parser.add_argument("--window-2", default=None)
    parser.add_argument("--serial-2", default=None)
    parser.add_argument("--policy", choices=("bc", "firstlight"), default=None)
    parser.add_argument("--weights", default=str(ROOT / "models" / "bc_policy.pt"))
    parser.add_argument("--firstlight-init", default=str(ROOT / "models" / "firstlight" / "everlight_vision_ft.pt"))
    parser.add_argument("--firstlight-out", default=str(ROOT / "models" / "firstlight" / "everlight_vision_ft.pt"))
    parser.add_argument("--anchor", default=None, help="KL 錨點。未指定時用實際載入的初始權重")
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--opponent-pool", default=None, help="逗號分隔的 checkpoint。預設是 everlight.pt 加 league snapshot")
    parser.add_argument("--eval-every", type=int, default=4, help="每累積這麼多場 self-play 就跟凍結 everlight 打一組評估")
    parser.add_argument("--eval-games", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "models" / "firstlight" / "everlight_vision_ft.pt"))
    parser.add_argument("--league-dir", default=str(ROOT / "runs" / "rl_self_play" / "league"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--stuck-seconds", type=float, default=60.0)
    parser.add_argument("--end-seconds", type=float, default=2.0)
    parser.add_argument("--capture", choices=("window", "mumu"), default="window")
    parser.add_argument("--driver", choices=("sendinput", "adb", "mumu"), default="sendinput")
    parser.add_argument("--detector")
    parser.add_argument("--deck")
    parser.add_argument("--manual-lobby", action="store_true")
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--arena", default=str(ROOT / "configs" / "arena_calibration.yaml"))
    parser.add_argument("--cards", default=str(ROOT / "configs" / "cards.yaml"))
    return parser


def resolve_policy_name(requested: str | None, root: str | Path) -> str:
    if requested in {"bc", "firstlight"}:
        return str(requested)
    folder = Path(root) / "models" / "firstlight"
    if (folder / "everlight.pt").is_file() and (folder / "catalog_bundle.pt").is_file():
        return "firstlight"
    return "bc"


def resolve_firstlight_init(requested: str | Path, root: str | Path) -> Path:
    path = Path(requested)
    if path.is_file():
        return path
    fallback = Path(root) / "models" / "firstlight" / "everlight.pt"
    if fallback.is_file():
        return fallback
    return path


def make_trace(policy):
    from cr_agent.policy.firstlight_policy import FirstLightPolicy

    if isinstance(policy, FirstLightPolicy):
        return VisionTrace(policy)
    return BattleTrace(policy.card_index)


def publish_vision_eval(
    results,
    *,
    played: int,
    best: float | None,
    best_path: Path,
    out: Path,
    anchor: Path,
    kl_coef: float,
    learner,
    league_dir: Path,
    run_dir: Path,
) -> float:
    import json

    from cr_agent.policy.firstlight_update import export_firstlight
    from training.native_self_play.gate import consider_publish, eval_record_name, format_eval, snapshot_name, summarize

    summary = summarize(results)
    publish, stored = consider_publish(summary["win_rate"], best)
    published_to = None
    if best_path.is_file():
        published_to = json.loads(best_path.read_text(encoding="utf-8")).get("published_to")
    if publish:
        export_firstlight(learner.net, anchor, out, stage="vision-rl", kl_coef=kl_coef)
        league_dir.mkdir(parents=True, exist_ok=True)
        snapshot = league_dir / snapshot_name(int(played))
        snapshot.write_bytes(Path(out).read_bytes())
        published_to = str(out)
    best_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.write_text(
        json.dumps({"best_win_rate": stored, "published_to": published_to, "games": int(played)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    record = {
        "self_play_games": int(played),
        "kl_coef": float(kl_coef),
        "published": publish,
        "published_to": str(out) if publish else None,
        "best_win_rate": stored,
        **summary,
    }
    record_path = run_dir / "eval" / eval_record_name(int(played))
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_eval(summary, publish=publish), flush=True)
    return stored


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if (args.capture == "mumu") != (args.driver == "mumu"):
        parser.error("請同時指定 --capture mumu --driver mumu，確保擷取與觸控同一個實例。")
    if args.mode != "training-camp" and (args.capture == "mumu" or args.manual_lobby or args.detector or args.deck):
        parser.error("MuMu、手動大廳、專用偵測權重與牌組參數僅適用訓練營。")
    window_1 = chosen_window(args)
    if args.mode == "dual-friendly" and not args.window_2:
        print("雙開友誼戰需要 --window-2")
        return 2
    kind = resolve_policy_name(args.policy, ROOT)
    weights = Path(args.weights)
    if kind == "bc" and not weights.is_file():
        print(f"找不到預訓練權重 {weights}。先跑 scripts/train_bc.py。")
        return 2
    try:
        import torch
    except ImportError:
        print("尚未安裝 PyTorch。py -3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        return 2
    device = torch_device(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("torch.cuda.is_available() 為 False，這台機器的 CUDA 沒有被 PyTorch 看到")
        return 2
    from cr_agent.exec.input_driver import emergency_stop_requested
    from cr_agent.perception.capture import WindowCaptureSource
    from cr_agent.policy.bc_policy import BCPolicy
    from cr_agent.state.tables import load_arena, load_catalog

    arena = load_arena(args.arena)
    catalog = load_catalog(args.cards)
    guest = None
    if kind == "firstlight":
        from cr_agent.policy.firstlight_policy import FirstLightPolicy
        from cr_agent.policy.firstlight_v4.build import load_firstlight_model

        init = resolve_firstlight_init(args.firstlight_init, ROOT)
        if not init.is_file():
            print(f"找不到 FirstLight 權重 {init}")
            return 2
        anchor = Path(args.anchor) if args.anchor else init
        if not anchor.is_file():
            print(f"找不到 KL 錨點 {anchor}")
            return 2
        weights = Path(args.firstlight_out)
        if args.mode == "dual-friendly":
            weights = ROOT / "runs" / "rl_self_play" / "working.pt"
        policy = FirstLightPolicy.load(str(init), catalog=catalog, device=device)
        teacher = load_firstlight_model(str(anchor), bundle_path=init.parent / "catalog_bundle.pt", device=device)
        session = UpdateSession(
            policy,
            weights,
            update_every=args.update_every,
            checkpoint_every=args.checkpoint_every,
            device=device,
            lr=args.lr,
            kind="firstlight",
            teacher=teacher,
            kl_coef=args.kl_coef,
            anchor_path=init,
            checkpoint_root=args.checkpoint_root or (ROOT / "runs" / "rl_self_play" / "checkpoints"),
        )
        print(
            f"FirstLight 初始權重 {init}，錨點 {anchor}，工作檔 {weights}"
            + (f"，評估通過才寫 {args.out}" if args.mode == "dual-friendly" else "")
        )
    else:
        policy = BCPolicy.load(str(weights), device=device)
        session = UpdateSession(
            policy,
            weights,
            update_every=args.update_every,
            checkpoint_every=args.checkpoint_every,
            device=device,
            lr=args.lr,
        )
    try:
        if args.mode == "training-camp":
            if __package__:
                from .start import validate_deck
            else:
                from start import validate_deck

            deck = tuple(validate_deck(args.deck, cards_path=args.cards)) if args.deck else ()
            if args.capture == "mumu":
                from cr_agent.exec.input_driver import MumuDriver
                from cr_agent.mumu_ipc import load_mumu
                from cr_agent.perception.capture import MumuCaptureSource

                connection = load_mumu(None, window_1, None)
                capture = MumuCaptureSource(connection)
                driver = MumuDriver(connection, arena.screen_to_device)
            else:
                capture = WindowCaptureSource(window_1, viewport_crop=arena.viewport_crop)
                driver = build_driver(args.driver, arena, window_1, args.serial_1, 1111)
            engine = build_engine(policy, catalog, arena, driver, execute=True,
                                  detector_weights=args.detector, deck=deck)
            return run_training_camp(capture=capture, clicker=driver, engine=engine,
                                     flow=CampFlow(end_s=args.end_seconds, stuck_s=args.stuck_seconds,
                                                   manual_lobby=args.manual_lobby),
                                     trace=make_trace(policy), session=session,
                                     stop=emergency_stop_requested, max_matches=args.max_matches)
        frozen_policy = None
        opponent_policies = None
        on_eval = None
        if kind == "firstlight":
            from cr_agent.policy.firstlight_policy import FirstLightPolicy
            from training.native_self_play.gate import assert_out_is_not_anchor, resolve_pool, split_pool_argument

            frozen_path = ROOT / "models" / "firstlight" / "everlight.pt"
            out = Path(args.out)
            league_dir = Path(args.league_dir)
            try:
                assert_out_is_not_anchor(out, frozen_path)
                if int(args.eval_every) < 1 or int(args.eval_games) < 1:
                    print("eval-every 與 eval-games 都要是正整數")
                    return 2
                members = resolve_pool(frozen_path, split_pool_argument(args.opponent_pool), league_dir)
            except (OSError, ValueError, FileNotFoundError) as exc:
                print(exc)
                return 2
            cache = {}

            def load_member(path: Path):
                resolved = Path(path).resolve()
                if resolved not in cache:
                    cache[resolved] = FirstLightPolicy.load(str(resolved), catalog=catalog, device=device)
                return cache[resolved]

            opponent_policies = [load_member(member.path) for member in members]
            frozen_policy = cache[frozen_path.resolve()]
            best_path = ROOT / "runs" / "rl_self_play" / "best_win_rate.json"
            best_box = {"value": None}
            if best_path.is_file():
                import json

                best_box["value"] = json.loads(best_path.read_text(encoding="utf-8")).get("best_win_rate")

            def on_eval(results, played, _policy=policy, _best=best_box):
                _best["value"] = publish_vision_eval(
                    results,
                    played=int(played),
                    best=_best["value"],
                    best_path=best_path,
                    out=out,
                    anchor=frozen_path,
                    kl_coef=float(args.kl_coef),
                    learner=_policy,
                    league_dir=league_dir,
                    run_dir=ROOT / "runs" / "rl_self_play",
                )

            guest = frozen_policy
            print("對手池 " + ", ".join(member.name for member in members))
        else:
            guest = BCPolicy(policy.net, policy.card_index)
        session.peers = [guest]
        host_driver = build_driver(args.driver, arena, window_1, args.serial_1, 1111)
        guest_driver = build_driver(args.driver, arena, args.window_2, args.serial_2, 1112)
        return run_dual_friendly(
            host_capture=WindowCaptureSource(window_1, viewport_crop=arena.viewport_crop),
            guest_capture=WindowCaptureSource(args.window_2, viewport_crop=arena.viewport_crop),
            host_click=host_driver,
            guest_click=guest_driver,
            host_engine=build_engine(policy, catalog, arena, host_driver, execute=True),
            guest_engine=build_engine(guest, catalog, arena, guest_driver, execute=True),
            flow=FriendlyFlow(end_s=args.end_seconds, stuck_s=args.stuck_seconds),
            host_trace=make_trace(policy),
            guest_trace=make_trace(guest),
            session=session,
            stop=emergency_stop_requested,
            max_matches=args.max_matches,
            eval_every=int(args.eval_every) if kind == "firstlight" else 0,
            eval_games=int(args.eval_games),
            frozen_policy=frozen_policy,
            opponent_policies=opponent_policies,
            on_eval=on_eval,
        )
    except KeyboardInterrupt:
        print("中斷")
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
