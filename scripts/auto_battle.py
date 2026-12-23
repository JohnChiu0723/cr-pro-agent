"""自動連打：進場、打完、收結算、再開下一場。

出牌仍由 run_live.py 負責，一場一個子程序；這支只負責對戰外的畫面。
看不懂的畫面不會亂點，存圖後停下。F12 或把滑鼠移到左上角會停。
"""

from __future__ import annotations

import argparse
import json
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

from cr_agent.loop.match_nav import TAPS, Navigator, PageReader  # noqa: E402

# 強制結束用顯示卡的程序，曾讓同時在跑的訓練驗收一起當掉。
# 所以子程序收到 Ctrl+Break 時走 KeyboardInterrupt，由 run_live 自己收尾。
CHILD_BOOT = (
    "import runpy, signal, sys; "
    "signal.signal(signal.SIGBREAK, signal.default_int_handler); "
    "sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)


def child_command(play_command: list[str], run_dir: Path, *, record: bool = False) -> list[str]:
    """把 start.py 組好的實戰命令改成只打一場，紀錄寫進 run_dir。"""
    args = list(play_command[play_command.index("scripts/run_live.py"):])
    args[args.index("--metrics-log") + 1] = str(run_dir / "metrics.jsonl")
    args += ["--max-matches", "1", "--decision-trace", str(run_dir / "decision.jsonl")]
    if record:
        args += ["--overlay-dir", str(run_dir / "overlay")]
    return [sys.executable, "-u", "-c", CHILD_BOOT, *args]


def read_match(run_dir: Path) -> dict | None:
    """這一場的結算列；沒打完就沒有。"""
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        if row.get("kind") == "match":
            return row
    return None


def summarize(outcomes: list[str | None]) -> str:
    wins, losses = outcomes.count("victory"), outcomes.count("defeat")
    known = wins + losses
    rate = f"，勝率 {wins / known:.0%}" if known else ""
    other = len(outcomes) - known
    return f"{len(outcomes)} 場：{wins} 勝 {losses} 敗" + (f" {other} 場平手或未讀到" if other else "") + rate


class LiveChild:
    """一場 run_live。印出第一行 fps 狀態才算就緒。"""

    def __init__(self, command: list[str], log_path: Path) -> None:
        self.ready = threading.Event()
        self.process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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
                 clock=time.monotonic, sleep=time.sleep, emergency=lambda: False, save=None) -> None:
        self.reader, self.navigator = reader, navigator
        self.grab, self.tap, self.screen_state = grab, tap, screen_state
        self.start_child, self.out = start_child, Path(out)
        self.matches, self.deadline, self.match_timeout_s = matches, deadline, match_timeout_s
        self.clock, self.sleep, self.emergency = clock, sleep, emergency
        self.save = save or (lambda image, name: None)
        self.outcomes: list[str | None] = []
        self._last_page = ""

    def read_page(self, image) -> str:
        page = self.reader.page(image)
        if page == "unknown" and self.screen_state(image) == "battle":
            page = "battle"
        if page != self._last_page:
            self._last_page = page
            self.save(image, f"{int(self.clock()):08d}_{page}")
        return page

    def run(self) -> str:
        reason = "已打完指定場數"
        while len(self.outcomes) < self.matches:
            if self.clock() >= self.deadline:
                reason = "到了指定時間"
                break
            stopped = self.play_one()
            if stopped:
                reason = stopped
                break
        else:
            self.collect_result()
        return reason

    def play_one(self) -> str | None:
        index = len(self.outcomes) + 1
        run_dir = self.out / f"match{index:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        child = self.start_child(run_dir)
        started = self.clock()
        fought = False
        try:
            while child.running():
                if self.emergency():
                    return "使用者按了緊急停止"
                now = self.clock()
                if now - started > self.match_timeout_s:
                    return f"這一場超過 {self.match_timeout_s / 60:.0f} 分鐘沒有結束"
                image = self.grab()
                page = self.read_page(image)
                fought = fought or page == "battle"
                # 打過以後，結算頁要留給 run_live 讀勝負，等它結束才收。
                if not fought:
                    if page == "lobby" and not self.reader.is_expected_account(image):
                        return "目前登入的帳號不是設定的小號"
                    name = self.navigator.step(page, now, ready=child.ready.is_set())
                    if self.navigator.stop_reason:
                        return self.navigator.stop_reason
                    if name:
                        self.tap(name)
                self.sleep(0.5)
        finally:
            clean = child.stop()
            if not clean:
                print("出牌程式沒有在時限內結束，沒有強制關閉。", flush=True)
        row = read_match(run_dir)
        if row is None:
            return "出牌程式結束了，但沒有打完一場（看該場的 console.log）"
        self.outcomes.append(row.get("outcome"))
        record = {"match": index, "ended_at": datetime.now().isoformat(timespec="seconds"),
                  "mode": self.navigator.mode, "outcome": row.get("outcome"),
                  "plays": row.get("plays"), "legal_plays": row.get("legal_plays")}
        with (self.out / "matches.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(summarize(self.outcomes), flush=True)
        return None

    def collect_result(self, timeout_s: float = 30.0) -> None:
        """最後一場打完，把結算頁收掉，停在大廳。"""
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
    parser.add_argument("--mode", choices=("battle", "camp"), required=True,
                        help="battle 是配對真人的一般對戰，camp 是訓練營。")
    parser.add_argument("--matches", type=int, default=1, help="打幾場，預設 1。")
    parser.add_argument("--hours", type=float, default=2.0, help="最多跑幾小時，時間到就不再開新局。")
    parser.add_argument("--record", action="store_true", help="另存對戰畫面，供檢查辨識用。")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)

    import cv2
    import start
    from cr_agent.exec.input_driver import emergency_stop_requested
    from cr_agent.mumu_ipc import MumuError, load_mumu
    from cr_agent.perception.capture import MumuCaptureSource
    from cr_agent.perception.hud_reader import detect_screen_state

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or ROOT / "runs" / "autoplay" / stamp
    pages = out / "pages"
    pages.mkdir(parents=True, exist_ok=True)

    def save(image, name):
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if ok:
            (pages / f"{name}.jpg").write_bytes(data.tobytes())

    mumu = None
    try:
        mumu = load_mumu(None, start.WINDOW_TITLE)
        source = MumuCaptureSource(mumu)
        source.open()

        def tap(name):
            print(f"點 {name}", flush=True)
            mumu.touch_down(*TAPS[name])
            time.sleep(0.08)
            mumu.touch_up()

        def start_child(run_dir):
            command = child_command(start.play_command("live"), run_dir, record=args.record)
            return LiveChild(command, run_dir / "console.log")

        runner = AutoBattle(
            reader=PageReader(), navigator=Navigator(args.mode),
            grab=lambda: source.grab().image, tap=tap, screen_state=detect_screen_state,
            start_child=start_child, out=out, matches=args.matches,
            deadline=time.monotonic() + args.hours * 3600,
            emergency=emergency_stop_requested, save=save,
        )
        reason = runner.run()
        print(f"停止：{reason}。{summarize(runner.outcomes)}\n紀錄：{out}", flush=True)
        return 0 if len(runner.outcomes) >= args.matches else 1
    except MumuError as exc:
        print(f"MuMu 無法使用：{exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if mumu is not None:
            mumu.close()


if __name__ == "__main__":
    raise SystemExit(main())
