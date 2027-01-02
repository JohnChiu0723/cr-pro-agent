"""自動連打：進場、打完、收結算、再開下一場。

出牌仍由 run_live.py 負責，一場一個子程序；這支只負責對戰外的畫面。
看不懂的畫面不會亂點：存圖後重開遊戲再試，連續三次救不回來才停。
在輸出資料夾放一個 STOP 檔就會停。按 F12 或滑鼠到左上角預設不會停（CR_EMERGENCY_STOP=1 才會）。
"""

from __future__ import annotations

import os
import argparse
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cr_agent.loop.game_recovery import GameControl, RecoveryError  # noqa: E402
from cr_agent.loop.match_nav import TAPS, Navigator, PageReader  # noqa: E402
from cr_agent.mumu_ipc import MumuError  # noqa: E402

# 強制結束用顯示卡的程序，曾讓同時在跑的訓練驗收一起當掉。
# 所以子程序收到 Ctrl+Break 時走 KeyboardInterrupt，由 run_live 自己收尾。
CHILD_BOOT = (
    "import runpy, signal, sys; "
    "signal.signal(signal.SIGBREAK, signal.default_int_handler); "
    "sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)


# 停在這幾頁就能接著打。
RESTING = ("lobby", "trophy_road", "battle_result")
CLOSABLE = ("chest", "news")
SETTLED_S, RESCUE_S = 8.0, 180.0
RELEASE_S = 10.0  # 停在不認得的畫面這麼久，就再送一次「放開」
# 出牌程式載入模型要 7 到 10 秒，和等大廳安靜同時進行；大廳先穩定這麼久才開始載入。
PREPARE_S = 1.0
BLINK_S = 5.0  # 斷線圖示會閃，這麼久沒看到才算連上了。
OFFLINE_S = 60.0  # 斷線時每隔這麼久重開遊戲重新連線一次。


def player_active(within_s: float = 60.0) -> bool:
    """模擬器視窗在最前面，而且 within_s 秒內有人動過滑鼠或鍵盤。"""
    import ctypes

    class LastInput(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("tick", ctypes.c_uint)]

    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    title = ctypes.create_unicode_buffer(256)
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.GetWindowTextW(ctypes.c_void_p(user32.GetForegroundWindow()), title, 256)
    if not any(name in title.value for name in ("Android Device", "MuMu")):
        return False
    last = LastInput(ctypes.sizeof(LastInput))
    user32.GetLastInputInfo(ctypes.byref(last))
    return ((kernel32.GetTickCount() - last.tick) & 0xFFFFFFFF) / 1000 < within_s


def child_command(play_command: list[str], run_dir: Path, training: Path | None = None,
                  policy_device: str | None = None, weights: Path | None = None,
                  deck: str | None = None, evolutions: str | None = None, full_view: bool = False,
                  lead_tower_up: bool = False, laugh: bool = False) -> list[str]:
    """把 start.py 組好的實戰命令改成只打一場，紀錄寫進 run_dir。training 換掉跟隨的訓練目錄。"""
    args = list(play_command[play_command.index("scripts/run_live.py"):])
    args[args.index("--metrics-log") + 1] = str(run_dir / "metrics.jsonl")
    if training is not None or weights is not None:
        for name in ("--follow-training", "--deck-training"):
            if name in args:
                at = args.index(name)
                del args[at:at + 2]
        if training is not None:
            args += ["--follow-training", str(training)]
        else:
            args[args.index("--firstlight-weights") + 1] = str(weights)
            if "--temperature" in args:
                args[args.index("--temperature") + 1] = "0"  # 作者的預設：永遠選機率最高的，不抽籤。
    if deck is not None:
        if "--deck" in args:
            at = args.index("--deck")
            del args[at:at + 2]
        args += ["--deck", deck]
    if evolutions is not None:
        args += ["--evolutions", evolutions]
    if policy_device is not None:
        args += ["--policy-device", policy_device]
    if full_view:
        args += ["--full-view"]
    if lead_tower_up:
        args += ["--lead-tower-up"]
    if laugh:
        args += ["--laugh"]
    args += ["--max-matches", "1", "--decision-trace", str(run_dir / "decision.jsonl")]
    return [sys.executable, "-u", "-c", CHILD_BOOT, *args]


def read_match(run_dir: Path, kind: str = "match") -> dict | None:
    """這一場最後一筆結算列（或指定種類的列）；沒有就回 None。"""
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        if row.get("kind") == kind:
            return row
    return None


# 正常每秒看 4 次；12/26 變慢那幾場只有 3.75 次，不能當模型強度。
MIN_LOOKS_PER_S = 3.95


def reading_problem(run_dir: Path) -> str | None:
    """這一場有沒有手牌讀不到、或判斷變慢。有的話不該再打下去。"""
    import check_hand_reading as hand

    path = run_dir / "decision.jsonl"
    if not path.is_file():
        return None
    if not hand.COST:
        hand.COST.update(hand._costs())
    looks, deck = hand.load(path)
    seconds = looks[-1].t - looks[0].t if looks else 0.0
    if seconds < hand.MIN_MATCH_S:
        return None
    speed = (len(looks) - 1) / seconds
    if speed < MIN_LOOKS_PER_S:
        return f"每秒只看 {speed:.2f} 次（要 {MIN_LOOKS_PER_S} 次以上）"
    report = hand.analyse(looks, deck)
    if report is None:
        return "讀不到整副手牌"
    if bad := hand.unread_cards(report):
        return "手牌讀不到：" + "、".join(f"{name} {share:.0%}" for name, share in bad.items())
    return None


def summarize(outcomes: list[str | None]) -> str:
    wins, losses = outcomes.count("victory"), outcomes.count("defeat")
    known = wins + losses
    rate = f"，勝率 {wins / known:.0%}" if known else ""
    other = len(outcomes) - known
    return f"{len(outcomes)} 場：{wins} 勝 {losses} 敗" + (f" {other} 場平手或未讀到" if other else "") + rate


MAX_FAILURES = 3
MIN_FREE_GB = 20
# 出牌程式約用 3 GB 實體、5 GB 認可記憶體；和訓練同時跑時曾把記憶體用光，讓桌面當掉。
MIN_RAM_GB, MIN_COMMIT_GB = 6.0, 15.0
# 顯示卡記憶體滿的時候，偵測模型載入會卡住好幾分鐘。
MIN_VRAM_GB = 1.5
# 讓出牌程式看不到顯示卡，偵測和決策都改用處理器。
CPU_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "4"}


def free_vram_gb() -> float:
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout
        return float(text.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return float("inf")  # 讀不到就不擋


def free_memory_gb() -> tuple[float, float, float]:
    """(可用實體記憶體, 還能認可的記憶體, 可用顯示卡記憶體)。"""
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in ("total", "free", "commit_total", "commit_free", "virtual", "virtual_free", "extended")
        ]

    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.free / 2**30, status.commit_free / 2**30, free_vram_gb()


class StopRun(Exception):
    """不該自動重試的停止原因。"""


class Stuck(Exception):
    """這一場沒打成，重開遊戲可能救得回來。"""


class LiveChild:
    """一場 run_live。印出第一行 fps 狀態才算就緒。"""

    def __init__(self, command: list[str], log_path: Path, env: dict | None = None) -> None:
        self.ready = threading.Event()
        self.stopped_by_user = False
        self.process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        self._log = log_path.open("w", encoding="utf-8")
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self) -> None:
        with self._log:
            for line in self.process.stdout:
                self._log.write(line)
                self._log.flush()
                if line.startswith("緊急停止"):
                    self.stopped_by_user = True
                if line.startswith("fps=") and "capture_failed" not in line:
                    self.ready.set()

    def running(self) -> bool:
        return self.process.poll() is None

    def stop(self, timeout_s: float = 30.0) -> bool:
        """請它自己收尾。逾時也不強制結束，回傳是否已結束。"""
        if self.running():
            self.process.send_signal(signal.CTRL_BREAK_EVENT)
            try:
                self.process.wait(timeout_s)
            except subprocess.TimeoutExpired:
                return False
        self._reader.join(5)
        return True


class AutoBattle:
    def __init__(self, *, reader, navigator, grab, tap, screen_state, start_child, out: Path,
                 matches: int, deadline: float, match_timeout_s: float = 900.0,
                 clock=time.monotonic, sleep=time.sleep, emergency=lambda: False, save=None,
                 recover=None, record=None, frame_s=1.0, memory=lambda: (1e9, 1e9, 1e9),
                 idle_s: float = 0.0, start_now: bool = False, player_active=lambda: False,
                 check=lambda run_dir: None, release=lambda: None) -> None:
        self.check = check
        self.release = release
        self.reader, self.navigator = reader, navigator
        self.grab, self.tap, self.screen_state = grab, tap, screen_state
        self.start_child, self.out = start_child, Path(out)
        self.matches, self.deadline, self.match_timeout_s = matches, deadline, match_timeout_s
        self.clock, self.sleep, self.emergency = clock, sleep, emergency
        self.save = save or (lambda image, name: None)
        self.recover = recover
        self.frame_s = frame_s
        self.record = record or (lambda image, run_dir, seconds: None)
        self.memory = memory
        self.idle_s, self.start_now, self.player_active = idle_s, start_now, player_active
        self.attempts = 0
        self.recoveries = 0
        self.outcomes: list[str | None] = []
        self._last_page = ""
        self.problem: str | None = None
        self.offline_at = -BLINK_S
        self.prepared = None  # 等大廳安靜時先開好的 (資料夾, 出牌程式)

    def read_page(self, image) -> str:
        page = self.reader.page(image)
        if page == "unknown" and self.screen_state(image) == "battle":
            page = "battle"
        if page == "offline":
            self.offline_at = self.clock()
        elif page in ("lobby", "trophy_road") and self.clock() - self.offline_at < BLINK_S:
            page = "offline"
        if page != self._last_page:
            self._last_page = page
            self.save(image, f"{int(self.clock()):08d}_{page}")
        return page

    def run(self) -> str:
        try:
            reason = self._run()
        except BaseException:
            # 截圖失敗或 Ctrl+C 也不能留下一支沒人管的出牌程式。
            self.drop_prepared()
            raise
        try:
            self.drop_prepared()
        except StopRun as unfinished:
            return f"{reason}；{unfinished}"
        return reason

    def _run(self) -> str:
        failures = 0
        try:
            if not self.start_now:
                self.wait_for_idle(prepare=True)
        except StopRun as exc:
            return str(exc)
        while len(self.outcomes) < self.matches:
            try:
                if self.clock() >= self.deadline:
                    self.drop_prepared()
                    self.collect_result()
                    return "到了指定時間"
                if (self.out / "STOP").exists():
                    self.drop_prepared()
                    self.collect_result()
                    return "收到 STOP 檔"
                self.play_one()
                failures = 0
                if self.problem:
                    self.collect_result()
                    return f"停打，{self.problem}"
            except StopRun as exc:
                return str(exc)
            except (Stuck, MumuError) as exc:
                failures += 1
                print(f"沒打成（{failures}/{MAX_FAILURES}）：{exc}", flush=True)
                if self.recover is None or failures >= MAX_FAILURES:
                    return str(exc)
                try:
                    self.recover()
                except RecoveryError as error:
                    return f"{exc}；重開遊戲也失敗：{error}"
                self.recoveries += 1
                self.navigator.reset()
        self.collect_result()
        return "已打完指定場數"

    def wait_for_memory(self, timeout_s: float = 7200.0) -> None:
        end = self.clock() + timeout_s
        told = False
        while True:
            ram, commit, vram = self.memory()
            if ram >= MIN_RAM_GB and commit >= MIN_COMMIT_GB and vram >= MIN_VRAM_GB:
                return
            if self.emergency():
                raise StopRun("使用者按了緊急停止")
            if (self.out / "STOP").exists():
                raise StopRun("收到 STOP 檔")
            if self.clock() >= end:
                raise StopRun(f"記憶體不足（剩 {ram:.1f} GB，顯示卡 {vram:.1f} GB），等了 {timeout_s / 60:.0f} 分鐘")
            if not told:
                told = True
                print(f"記憶體剩 {ram:.1f} GB、顯示卡 {vram:.1f} GB，先等別的程式釋放再開下一場。", flush=True)
            self.pause(5)

    def pause(self, seconds: float) -> None:
        """等待時也常看緊急停止：它要連續看到兩次才算，隔太久看一次會漏掉。"""
        for _ in range(round(seconds * 10)):
            self.sleep(0.1)
            if self.emergency():
                raise StopRun("使用者按了緊急停止")

    def open_child(self):
        self.attempts += 1
        run_dir = self.out / f"match{self.attempts:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir, self.start_child(run_dir)

    def drop_prepared(self) -> None:
        """有人在用遊戲：先開好的出牌程式要關掉，免得替他出牌。"""
        if self.prepared is None:
            return
        (_run_dir, child), self.prepared = self.prepared, None
        self.attempts -= 1
        if not child.stop():
            raise StopRun("出牌程式沒有在時限內結束，請手動確認")

    def enough_memory(self) -> bool:
        ram, commit, vram = self.memory()
        return ram >= MIN_RAM_GB and commit >= MIN_COMMIT_GB and vram >= MIN_VRAM_GB

    def wait_for_idle(self, timeout_s: float = 7200.0, somebody: bool = False, prepare: bool = False) -> None:
        """有人在用遊戲時不搶，沒人用就馬上接著打。

        停在大廳、獎盃之路或上一場的結算頁 SETTLED_S 秒沒換過畫面就開打。等待中有人換過頁，
        才改等滿 idle_s 秒。寶箱和公告沒人在操作也一樣。停在其他任何畫面超過 RESCUE_S 秒、又沒人在操作模擬器，就重開遊戲回大廳，
        不用認得那是什麼畫面，也不點它。"""
        if not self.idle_s:
            return
        settled = self.idle_s if somebody else min(SETTLED_S, self.idle_s)
        print(f"大廳安靜 {settled:.0f} 秒就開打；有人在換頁就等滿 {self.idle_s / 60:g} 分鐘。", flush=True)
        since, resting, lost, need, rescues = None, None, None, settled, 0
        released = False
        end = self.clock() + timeout_s
        while self.clock() < end:
            if self.emergency():
                raise StopRun("使用者按了緊急停止")
            if (self.out / "STOP").exists():
                raise StopRun("收到 STOP 檔")
            now, page = self.clock(), self.read_page(self.grab())
            # 寶箱會晚一步蓋上大廳，公告在重開遊戲後跳出來，重開救不掉。都認得，沒人在操作就照平常收掉。
            if page in RESTING or page in CLOSABLE and not self.player_active():
                lost = None
                if since is None or page != resting:
                    since, resting = now, page
                elif now - since >= need:
                    self.navigator.reset()
                    return
                if (prepare and self.prepared is None and page == "lobby"
                        and need - PREPARE_S - SETTLED_S <= now - since >= PREPARE_S and self.enough_memory()):
                    self.prepared = self.open_child()
            elif page == "offline" and not self.player_active():
                # 網路或伺服器的問題，等它恢復：不算有人在用，也不算重開失敗。
                self.drop_prepared()
                since, resting = None, None
                lost = now if lost is None else lost
                if now - lost >= OFFLINE_S and self.recover is not None:
                    print("遊戲斷線，重開遊戲重新連線。", flush=True)
                    try:
                        self.recover()
                    except RecoveryError as error:
                        print(f"重開遊戲失敗，過一會再試：{error}", flush=True)
                    self.recoveries += 1
                    self.navigator.reset()
                    lost = None
            else:
                self.drop_prepared()
                if resting is not None and need < self.idle_s:
                    need = self.idle_s
                    print("畫面被換過，可能有人在用遊戲，等久一點。", flush=True)
                since = None
                lost = now if lost is None or page == "battle" or self.player_active() else lost
                if page == "unknown" and not released and now - lost >= RELEASE_S:
                    # 上一下的「放開」偶爾沒送到，按鈕會一直停在按住的樣子。只放開，不點任何東西。
                    released = True
                    print("停在不認得的畫面，再送一次放開。", flush=True)
                    self.release()
                if now - lost >= RESCUE_S and self.recover is not None:
                    if rescues >= MAX_FAILURES:
                        raise StopRun(f"重開遊戲 {rescues} 次，還是回不到大廳")
                    print(f"停在不認得的畫面 {RESCUE_S:.0f} 秒，沒人在操作，重開遊戲回大廳。", flush=True)
                    try:
                        self.recover()
                    except RecoveryError as error:
                        raise StopRun(f"停在不認得的畫面，重開遊戲也失敗：{error}") from error
                    rescues += 1
                    self.recoveries += 1
                    self.navigator.reset()
                    resting, lost, need = None, None, settled
            self.pause(1)
        raise StopRun(f"等了 {timeout_s / 60:.0f} 分鐘，遊戲一直沒有停在大廳")

    def play_one(self) -> None:
        index = len(self.outcomes) + 1
        if self.prepared is None:
            self.wait_for_memory()
            self.prepared = self.open_child()
        (run_dir, child), self.prepared = self.prepared, None
        started = self.clock()
        fought = False
        clean = False
        searching = left_lobby = False
        strange = 0
        try:
            while child.running():
                if self.emergency():
                    raise StopRun("使用者按了緊急停止")
                now = self.clock()
                if now - started > self.match_timeout_s:
                    raise Stuck(f"這一場超過 {self.match_timeout_s / 60:.0f} 分鐘沒有結束")
                image = self.grab()
                page = self.read_page(image)
                fought = fought or page == "battle"
                if fought:
                    self.record(image, run_dir, now - started)
                # 打過以後，結算頁要留給 run_live 讀勝負，等它結束才收。
                if not fought:
                    # 滑動換頁的瞬間名牌會跑位，連看三次都不對才算換了帳號。
                    if page == "lobby" and not self.reader.is_expected_account(image):
                        strange += 1
                        if strange >= 3:
                            raise StopRun("目前登入的帳號不是設定的小號")
                        self.sleep(0.5)
                        continue
                    strange = 0
                    left_lobby = left_lobby or (searching and page != "lobby")
                    cancelled = left_lobby and page == "lobby"
                    if self.idle_s and (cancelled or page == "offline"):
                        print("配對被取消，可能有人在用遊戲。" if cancelled else "遊戲斷線，先等連線恢復。", flush=True)
                        searching = left_lobby = False
                        # 等的時候有人換頁，這個程式就要關掉，免得他自己開打時替他出牌。
                        self.prepared = run_dir, child
                        self.wait_for_idle(somebody=cancelled)
                        if self.prepared is None:
                            self.prepared = self.open_child()
                        (run_dir, child), self.prepared = self.prepared, None
                        started = self.clock()
                        continue
                    name = self.navigator.step(page, now, ready=child.ready.is_set())
                    if self.navigator.stop_reason:
                        raise Stuck(self.navigator.stop_reason)
                    if name:
                        self.tap(name)
                        searching = searching or name == "battle_button"
                # 需要密集截圖時，在兩次認頁之間多存幾張。
                if fought and self.frame_s < 0.5:
                    for _ in range(round(0.5 / self.frame_s)):
                        self.sleep(self.frame_s)
                        self.record(self.grab(), run_dir, self.clock() - started)
                else:
                    self.sleep(0.5)
        finally:
            clean = child.stop()
            if not clean:
                # 兩個出牌程式不能同時在跑，也不能強制關掉用顯示卡的程序。
                raise StopRun("出牌程式沒有在時限內結束，請手動確認")
        if child.stopped_by_user:
            raise StopRun("使用者按了緊急停止")
        row = read_match(run_dir)
        if row is None:
            raise Stuck(f"出牌程式結束了，但沒有打完一場（看 {run_dir / 'console.log'}）")
        self.outcomes.append(row.get("outcome"))
        model = read_match(run_dir, "model") or {}
        record = {"match": index, "folder": run_dir.name, "ended_at": datetime.now().isoformat(timespec="seconds"),
                  "mode": self.navigator.mode, "outcome": row.get("outcome"),
                  "plays": row.get("plays"), "legal_plays": row.get("legal_plays"),
                  "round": model.get("round"), "model_sha": model.get("sha256"),
                  "react_ms_p50": row.get("react_ms_p50")}
        with (self.out / "matches.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(summarize(self.outcomes), flush=True)
        if problem := self.check(run_dir):
            self.problem = problem

    def collect_result(self, timeout_s: float = 75.0) -> None:
        """最後一場打完，把結算頁收掉，停在大廳。"""
        if self.navigator.mode == "friend":
            return
        end = self.clock() + timeout_s
        while self.clock() < end and not self.emergency():
            page = self.read_page(self.grab())
            if page == "lobby":
                return
            name = self.navigator.step(page, self.clock(), ready=False)
            if self.navigator.stop_reason:
                return
            if name:
                self.tap(name)
            self.sleep(0.5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("battle", "camp", "friend"), required=True,
                        help="battle 是配對真人的一般對戰，camp 是訓練營，friend 是友誼賽："
                             "不點任何對戰外的畫面，等人自己接受邀請，只打一場。")
    parser.add_argument("--matches", type=int, default=1, help="打幾場，預設 1。")
    parser.add_argument("--idle-minutes", type=float, default=0.0,
                        help="開打前、或配對被人取消後，等大廳連續幾分鐘沒人動才（繼續）打。0 是不等。")
    parser.add_argument("--start-now", action="store_true", help="這次開打不等，之後配對被取消才照 --idle-minutes 等。")
    parser.add_argument("--hours", type=float, default=2.0, help="最多跑幾小時，時間到就不再開新局。")
    parser.add_argument("--training", type=Path, default=None, metavar="DIR",
                        help="訓練輸出目錄，每場用它目前採用的模型；預設同 start.py。")
    parser.add_argument("--weights", type=Path, default=None, help="固定用這個決策權重檔，不跟訓練版。")
    parser.add_argument("--deck", default=None, help="自己的 8 張牌，逗號分隔。")
    parser.add_argument("--evolutions", default=None, help="放在進化格的牌，逗號分隔。")
    parser.add_argument("--full-view", action="store_true", help="同 run_live.py，只給練過這些資訊的版本用。")
    parser.add_argument("--lead-tower-up", action="store_true", help="同 run_live.py，領先一塔的最後 35 秒照常出牌。")
    parser.add_argument("--laugh", action="store_true", help="同 run_live.py，不忙的時候隨機發大笑的表情。預設關。")
    parser.add_argument("--differs", action="append", default=[], metavar="項目=理由",
                        help="實機設定和模型練的時候不同時，為什麼可以開打（見 live_preflight.py）。")
    parser.add_argument("--policy-device", choices=("cpu", "cuda"), default=None,
                        help="訓練同時在跑時用 cpu，免得搶顯示卡而變慢。")
    parser.add_argument("--cpu", action="store_true",
                        help="出牌程式完全不用顯示卡，給訓練占滿顯存時用。反應約慢 0.1 秒。")
    parser.add_argument("--no-frames", action="store_true", help="不存對戰畫面（預設每秒存一張）。")
    parser.add_argument("--frame-seconds", type=float, default=1.0, help="幾秒存一張對戰畫面。核對落兵時鐘用 0.25。")
    parser.add_argument("--no-recover", action="store_true", help="卡住時直接停，不重開遊戲。")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def plays_full_view(weights: Path, asked: bool, root: Path = ROOT) -> bool:
    """對局實際會不會開完整資訊：命令指定，或 live_models.json 寫明。和 run_live.sees_all 同一個規則。"""
    from cr_agent.policy.trained_model import live_models, live_options

    return asked or live_options(weights, live_models(root)).get("full_view") is True


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if not 0.1 <= args.frame_seconds <= 10:
        build_parser().error("--frame-seconds 要在 0.1 到 10 之間")
    if args.mode == "friend":
        args.matches = 1
    if PageReader().account is None:
        print("找不到 assets/nav/account.png，無法確認帳號，不開打。", file=sys.stderr, flush=True)
        return 1
    if args.training is not None and args.weights is not None:
        build_parser().error("--training 和 --weights 只能選一個")
    if args.training is not None:
        from cr_agent.policy.trained_model import read_adopted

        # 找不到就停，免得默默用基礎模型打完才發現。
        adopted = read_adopted(args.training)
        if adopted is None:
            print(f"{args.training} 沒有採用中的模型。", file=sys.stderr, flush=True)
            return 1

    import cv2
    import start
    from cr_agent.exec.input_driver import emergency_stop_requested
    from cr_agent.mumu_ipc import MANAGER, load_mumu
    from cr_agent.perception.capture import MumuCaptureSource
    from cr_agent.perception.hud_reader import detect_screen_state

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or ROOT / "runs" / "autoplay" / stamp
    weights = args.weights if args.weights is not None else adopted.path if args.training is not None else None
    if weights is not None:  # 沒指定模型時由 start.py 決定，那是一般玩法，不核對。
        import live_preflight

        if reason := live_preflight.problem(weights, out, full_view=plays_full_view(weights, args.full_view), deck=args.deck, reasons=args.differs):
            print(f"不開打，設定和模型練的時候不一樣：{reason}", file=sys.stderr, flush=True)
            return 3
    pages = out / "pages"
    pages.mkdir(parents=True, exist_ok=True)

    def write_jpg(image, path):
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            path.write_bytes(data.tobytes())

    def save(image, name):
        write_jpg(image, pages / f"{name}.jpg")

    last_frame = {"slot": -1}

    # 由這支程式存圖，不佔出牌程式的時間。
    def record(image, run_dir, seconds):
        # 留一點餘裕，迴圈剛好早一點醒來時才不會整格漏掉。
        slot = int(seconds / args.frame_seconds + 0.2)
        if slot == last_frame["slot"]:
            return
        last_frame["slot"] = slot
        if shutil.disk_usage(out).free < MIN_FREE_GB * 2**30:
            return
        folder = run_dir / "frames"
        folder.mkdir(exist_ok=True)
        write_jpg(image, folder / f"{datetime.now():%H%M%S_%f}.jpg")

    mumu = None
    try:
        mumu = load_mumu(None, start.WINDOW_TITLE)
        source = MumuCaptureSource(mumu)
        source.open()
        control = GameControl(Path(mumu.root) / MANAGER, mumu.index)

        def recover():
            print("重開遊戲。", flush=True)
            mumu.close()
            control.restart_game()

        def tap(name):
            print(f"點 {name}", flush=True)
            mumu.touch_down(*TAPS[name])
            time.sleep(0.08)
            mumu.touch_up()

        def release():
            try:
                mumu.touch_up()
            except MumuError as error:
                print(f"放開沒有成功：{error}", flush=True)

        def start_child(run_dir):
            command = child_command(start.play_command("live"), run_dir, args.training, args.policy_device,
                                    args.weights, args.deck, args.evolutions, args.full_view, args.lead_tower_up,
                                    args.laugh)
            return LiveChild(command, run_dir / "console.log", CPU_ENV if args.cpu else None)

        runner = AutoBattle(
            reader=PageReader(), navigator=Navigator(args.mode),
            grab=lambda: source.grab().image, tap=tap, screen_state=detect_screen_state,
            start_child=start_child, out=out, matches=args.matches,
            deadline=time.monotonic() + args.hours * 3600,
            emergency=emergency_stop_requested, save=save,
            # 等人邀請可能要一陣子，也不能在等的時候重開遊戲。
            match_timeout_s=3600.0 if args.mode == "friend" else 900.0,
            recover=None if args.no_recover or args.mode == "friend" else recover,
            record=None if args.no_frames else record, frame_s=args.frame_seconds,
            idle_s=0.0 if args.mode == "friend" else args.idle_minutes * 60,
            start_now=args.start_now, check=reading_problem, player_active=player_active,
            release=release,
            memory=(lambda: (*free_memory_gb()[:2], float("inf"))) if args.cpu else free_memory_gb,
        )
        reason = runner.run()
        print(f"停止：{reason}。{summarize(runner.outcomes)}，重開遊戲 {runner.recoveries} 次"
              f"\n紀錄：{out}", flush=True)
        return 2 if runner.problem else 0 if len(runner.outcomes) >= args.matches else 1
    except MumuError as exc:
        print(f"MuMu 無法使用：{exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if mumu is not None:
            mumu.close()


if __name__ == "__main__":
    raise SystemExit(main())
