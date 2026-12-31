"""Offline, loopback-only launcher. No gameplay dependencies are loaded here."""
from __future__ import annotations

import argparse
import hmac
import http.client
import importlib
import json
import math
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import contextmanager, nullcontext
from datetime import datetime
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

if __name__ == "__main__" and "--read-only" in sys.argv:
    sys.dont_write_bytecode = True

if __package__:
    from . import start
    from .launcher_cards import CardBook
    from .launcher_data import MatchBook, open_shared, rows
    from .launcher_training import TrainingMonitor
else:
    import start
    from launcher_cards import CardBook
    from launcher_data import MatchBook, open_shared, rows
    from launcher_training import TrainingMonitor

from cr_agent.policy.trained_model import live_models, read_adopted, read_last_deck, training_for  # noqa: E402  (start sets the path)

CODE_ROOT = Path(__file__).resolve().parents[1]
UI = CODE_ROOT / "scripts/launcher_ui"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
JOB_ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{10}-(live|dry-run|train|real-train|spectate)")
REPLAY_ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{10}")
CLIENT_ID = re.compile(r"[a-f0-9-]{36}")
RUN_LIVE = re.compile(r'(?:^|[\s/\\"])run_live\.py(?=\s|"|$)', re.IGNORECASE)
REAL_TRAIN = re.compile(r'(?:^|[\s/\\"])auto_rl_train\.py(?=\s|"|$)', re.IGNORECASE)




class Failure(Exception):
    def __init__(self, status, message, *, code=None):
        self.status, self.message, self.code = status, message, code


class WindowLease:
    """Keep serving a profile handoff, but allow a closed page to retire promptly."""

    idle_limit = 150
    reload_grace = 10

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.last_request = clock()
        self.closed = None
        self.clients = {}
        self.lock = threading.Lock()

    def touch(self, client=None):
        with self.lock:
            now = self.clock()
            self.last_request = now
            self.clients = {key: seen for key, seen in self.clients.items() if now - seen < self.idle_limit}
            if client:
                self.clients[client] = now
                self.closed = None

    def depart(self, client):
        with self.lock:
            if self.clients.pop(client, None) is not None:
                self.closed = self.clock()

    def expired(self, *, browser_exited):
        with self.lock:
            now = self.clock()
            if self.closed is not None and not any(now - ts < self.idle_limit for ts in self.clients.values()):
                if now - max(self.closed, self.last_request) >= self.reload_grace:
                    return True
            return browser_exited and now - self.last_request >= self.idle_limit


def card_image(path):
    try:
        with path.open("rb") as stream:
            header = stream.read(24)
    except OSError:
        return False
    return (len(header) == 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR"
            and min(int.from_bytes(header[i:i+4], "big") for i in (16, 20)) >= 90)


def wrap_command(command, stop, parent=None):
    target = command[2:] if Path(command[0]).stem.lower() == "py" and command[1:2] == ["-3.12"] else command[1:]
    python = Path(sys.executable)
    if python.stem.lower() == "pythonw" and python.with_name("python.exe").is_file():
        python = python.with_name("python.exe")
    result = [str(python), str(CODE_ROOT / "scripts/launcher_child.py"), "--stop-file", str(stop)]
    if parent is not None:
        result += ["--parent-pid", str(parent)]
    return result + ["--", *target]


def gpu_snapshot():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3,
            creationflags=NO_WINDOW, check=True)
        load, used, total, temp = map(int, result.stdout.splitlines()[0].split(","))
        return dict(load=load, used=used, total=total, temperature=temp)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def memory_snapshot():
    """Physical memory in MB. Running out of it has crashed this computer before, so the page shows it."""
    if os.name != "nt":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("total", "free", "page_total", "page_free", "virtual_total",
                                                    "virtual_free", "extended")]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return dict(used=(status.total - status.free) >> 20, total=status.total >> 20)


def mumu_clients():
    """Pids of programs that currently hold MuMu's capture and touch library."""
    if os.name != "nt":
        return []
    try:
        result = subprocess.run(["tasklist", "/M", "external_renderer_ipc.dll", "/FO", "CSV", "/NH"],
                                capture_output=True, text=True, errors="replace", timeout=5, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(pid) for pid in re.findall(r'^"[^"]*","(\d+)"', result.stdout, re.MULTILINE)]


def read_increment(path, offset, limit=65536):
    try:
        with open_shared(path) as file:
            size = os.fstat(file.fileno()).st_size
            if offset > size:
                offset = 0
            file.seek(offset)
            data = file.read(limit + 1)
    except FileNotFoundError:
        return b"", 0
    # Only deliver complete lines; a writer may still be finishing the next line.
    end = data.rfind(b"\n", 0, limit)
    if end < 0 and len(data) <= limit:
        return b"", offset
    count = end + 1 if end >= 0 else limit
    return data[:count], offset + count


class LiveFeed:
    """The training battle being played right now, sent here by the trainer (training/crforge_rl/live_view.py).

    The trainer only sends while the request file is fresh, and that is only while a page is showing the battle.
    """

    wait = 8  # seconds one reading may wait for the next tick

    def __init__(self, request):
        self.request, self.key, self.asked = request, secrets.token_hex(8), 0
        self.socket, self.count, self.frames, self.news = None, 0, [], threading.Condition()

    def ask(self):
        if self.request is None or time.monotonic() - self.asked < 2:
            return
        self.asked = time.monotonic()
        if self.socket is None:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            self.socket.bind(("127.0.0.1", 0))
            threading.Thread(target=self.listen, daemon=True).start()
            self.request.parent.mkdir(parents=True, exist_ok=True)
            self.request.write_text(json.dumps(dict(port=self.socket.getsockname()[1], key=self.key)), encoding="utf-8")
        try:
            os.utime(self.request)
        except OSError:
            self.request.write_text(json.dumps(dict(port=self.socket.getsockname()[1], key=self.key)), encoding="utf-8")

    def listen(self):
        while True:
            try:
                frame = json.loads(self.socket.recv(65535))
                if frame.pop("key") != self.key or not isinstance(frame["game"], str):
                    continue
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            except OSError:
                return
            self.add(frame)

    def add(self, frame):
        with self.news:
            if self.frames and frame["game"] != self.frames[-1]["game"]:
                last = self.frames[-1]["game"]  # its end may not have been read yet
                self.frames = [f for f in self.frames if f["game"] == last][-20:]
            self.count += 1
            self.frames.append({**frame, "n": self.count, "at": time.time()})
            self.news.notify_all()

    def read(self, after):
        """The frames after number ``after``; a page that has just opened gets the current battle so far."""
        self.ask()
        with self.news:
            if after > self.count:  # the page was talking to an earlier launcher
                after = 0
            self.news.wait_for(lambda: self.count > after, self.wait)
            frames = [f for f in self.frames if f["n"] > after]
            if not after and frames:
                frames = [f for f in frames if f["game"] == frames[-1]["game"]]
            return {"frames": frames, "now": time.time()}

    def close(self):
        if self.socket:
            self.request.unlink(missing_ok=True)
            self.socket.close()


class Launcher:
    def __init__(self, root, read_only=False, *, probe=True):
        from cr_agent.state.tables import load_catalog

        self.root = Path(root).resolve()
        self.read_only = read_only
        self.token = secrets.token_urlsafe(32)
        self.store = self.root / "runs/ui"
        self.base = self.root / start.TRAIN_OUT
        self.lock = threading.RLock()
        self.jobs = {}
        self.live = LiveFeed(None if read_only else self.store / "live-view.json")
        self.window = WindowLease()
        self.processes = None if probe else []
        self.gpu = None
        self.stop_probing = threading.Event()
        catalog = load_catalog(str(self.root / "configs/cards.yaml"))
        try:
            translations = json.loads((CODE_ROOT / "configs/card_names_zh.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            translations = {}
        self.card_assets = assets = (CODE_ROOT / "assets").resolve()
        self.translations = translations
        self.local_images = {}
        for key in catalog.cards:
            if re.fullmatch(r"[a-z0-9_]+", key):
                # live_cards 是逐張核對過的實機裁圖，優先使用；cards 裡有幾張內容不對。
                for folder in ("live_cards", "cards"):
                    path = (assets / folder / f"{key}.png").resolve()
                    if path.is_relative_to(assets) and card_image(path):
                        self.local_images[key] = path
                        break
        self.known_cards = {key: card for key, card in catalog.cards.items() if card.counts_as_play}
        # 沒有標記過時，先把實機截到的手牌和已存的牌組當成已擁有。
        starters = {path.stem for path in (assets / "live_cards").glob("*.png")}
        try:
            starters |= set(start.load_play_config(root=self.root, create=False)["deck"] or [])
        except (OSError, ValueError):
            pass
        self.book = CardBook(self.store / "cards", catalog.cards, self.local_images.__contains__,
                             starters & set(self.known_cards))
        self.cards_revision = None
        self.build_cards()
        self.monitor = TrainingMonitor(self.root)
        self.matches = MatchBook(self.root)
        self.match_lock = threading.Lock()
        if probe:
            threading.Thread(target=self.probe, daemon=True).start()
            if not read_only:
                threading.Thread(target=self.watch_cards, daemon=True).start()

    def build_cards(self):
        with self.book.lock:
            revision, owned, removed = self.book.revision, self.book.owned, self.book.removed()
            if revision == self.cards_revision:
                return
            rows = [dict(id=key, name=key.replace("_", " ").title(), cost=card.cost, type=card.kind, known=True)
                    for key, card in self.known_cards.items()]
            rows += [dict(id=row["id"], name=str(row.get("name")), cost=row.get("cost"), type=row.get("type"),
                          known=False) for row in self.book.new_cards()]
        images = dict(self.local_images)
        for row in rows:
            key = row["id"]
            if key not in images and card_image(self.book.picture(key)):
                images[key] = self.book.picture(key)
            row.update(zh=self.translations.get(key), image=key in images, owned=key in owned,
                       removed=key in removed)
        self.card_images, self.cards, self.cards_revision = images, rows, revision

    def watch_cards(self):
        while not self.stop_probing.is_set():
            if self.book.due():
                self.book.update()
            self.stop_probing.wait(60 if self.book.error is None else 600)

    def probe(self):
        while not self.stop_probing.is_set():
            processes = start.list_process_commands()
            with self.lock:
                self.processes = processes or None
            self.remember_training()
            self.gpu = gpu_snapshot()
            self.stop_probing.wait(5)

    def trainer(self):
        return start.find_any_training(self.processes or [])

    def remember_training(self):
        """Keep the options of the training that is running, so 開始訓練 can continue the same line later."""
        if self.read_only:
            return
        for name, value in (("train-command.json", self.monitor.resume_command(self.processes)),
                            ("training.json", self.monitor.setup)):
            text, path = json.dumps(value), self.store / name
            try:
                if value and (not path.is_file() or path.read_text(encoding="utf-8") != text):
                    self.store.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, encoding="utf-8")
            except OSError:
                pass

    def deck_of(self, focus):
        """The cards of the deck a training is about."""
        if not focus:
            return None
        if str(CODE_ROOT) not in sys.path:
            sys.path.append(str(CODE_ROOT))
        from training.crforge_rl import decks

        if focus not in decks.FOCUS_DECKS:  # 啟動器開著時才加的牌組
            decks = importlib.reload(decks)
        FOCUS_DECKS = decks.FOCUS_DECKS
        return list(FOCUS_DECKS[focus].cards) if focus in FOCUS_DECKS else None

    def train_command(self, hours):
        try:
            command = json.loads((self.store / "train-command.json").read_text(encoding="utf-8"))
            at = command.index("--hours") + 1
            if command[0] != "scripts/train_overnight.py" or not self.monitor.out_folder(command):
                raise ValueError
        except (OSError, ValueError, TypeError, AttributeError):
            raise Failure(409, "還沒有可以接續的訓練設定。訓練在執行時開著啟動器，就會記下它的設定。") from None
        for name in ("--base", "--anchor"):
            if name in command and not (self.root / command[command.index(name) + 1]).is_file():
                raise Failure(409, f"找不到上次訓練用的模型：{command[command.index(name) + 1]}")
        return start.python_command() + command[:at] + [f"{hours:g}"] + command[at + 1:]

    def config(self):
        config = start.load_play_config(root=self.root, create=False)
        if not finite(config["temperature"]):
            raise ValueError("決策溫度必須是有限數值。")
        return config

    def play_config(self, config):
        if config["policy_weights"] != "best":
            return config
        deck = config["deck"] or read_last_deck(self.root / "runs/last_deck.json")
        out = training_for(deck, self.base, self.root / start.DECK_TRAIN_OUT, live_models(self.root))
        if out != self.base:
            path = read_adopted(out).path  # 從工作樹開啟時，現用版本在主資料夾，不在 self.root 底下。
            return {**config, "policy_weights": (path.relative_to(self.root) if path.is_relative_to(self.root) else path).as_posix()}
        if adopted := read_adopted(self.base):
            return {**config, "policy_weights": adopted.path.relative_to(self.root).as_posix()}
        base_exists = (self.root / start.TRAIN_BASE).is_file()
        return {**config, "policy_weights": start.TRAIN_BASE if base_exists else start.DEFAULT_POLICY_WEIGHTS,
                "temperature": config["temperature"] if base_exists else 0.0}

    def owned_train(self, processes=None):
        try:
            job = json.loads((self.store / "train-job.json").read_text(encoding="utf-8"))
            job_id, pid = job["id"], job["pid"]
            if not JOB_ID.fullmatch(job_id) or not job_id.endswith("-train") or type(pid) is not int:
                return None
            stop = str(self.stop_path(job_id))
            if job["stop_file"] != stop:
                return None
            pattern = r'(?:^|\s)--stop-file\s+(?:"' + re.escape(stop) + r'"|' + re.escape(stop) + r')(?=\s|$)'
            for candidate, cmd in ((self.processes or []) if processes is None else processes):
                if (candidate == pid and "launcher_child.py" in cmd
                        and re.search(pattern, cmd, re.IGNORECASE)
                        and start.find_any_training([(pid, cmd)])):
                    return job
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def stop_path(self, job_id):
        return self.store / "jobs" / f"{job_id}.stop"

    def active(self, *kinds):
        return next((job for kind in kinds if (job := self.jobs.get(kind)) and job["process"].poll() is None), None)

    def job_view(self, job):
        process = job.get("process")
        return dict(id=job["id"], kind=job["kind"], pid=job["pid"], started=job["started"],
                    exit=process.poll() if process else None, stopping=self.stop_path(job["id"]).exists())

    def state(self):
        with self.lock:
            config_error = None
            self.build_cards()
            try:
                config = self.config()
            except (ValueError, OSError) as exc:
                config, config_error = start.default_play_config(), str(exc)
            training = self.monitor.status(self.processes)
            training["deck"] = self.deck_of(training.get("focus"))
            pid = self.trainer()
            own = self.active("train") or self.owned_train()
            training.update(running=bool(pid or own), owned=bool(own), job=self.job_view(own) if own else None)
            detector = start.detector_in_use(self.root) or next((p for p in (Path("models/detector.engine"), Path("models/detector.pt"))
                             if (self.root / p).is_file()), Path("models/detector.pt"))
            policy = start.policy_weights_arg(self.play_config(config))
            with_name = re.compile(r"(?:mumuplayer|mumunxdevice|mumuvmmheadless|mumuheadless|nemuplayer)\.exe\b", re.I)
            work = {k: self.job_view(j) for k, j in self.jobs.items()}
            if own:
                work["train"] = self.job_view(own)
            return dict(read_only=self.read_only, config=config, config_error=config_error,
                        cards=self.cards, cards_revision=self.cards_revision, card_check=self.book.status(),
                        training=training, jobs=work, gpu=self.gpu, now=time.time(),
                        memory=memory_snapshot(),
                        environment=dict(mumu=None if self.processes is None else any(
                            with_name.search(cmd) for _, cmd in self.processes),
                            detector=dict(path=detector.as_posix(), exists=(self.root / detector).is_file()),
                            policy=dict(path=policy, exists=(self.root / policy).is_file())))

    def launch(self, kind, command, *, job_id=None):
        job_id = job_id or self.new_id(kind)
        stop = self.stop_path(job_id)
        stop.parent.mkdir(parents=True, exist_ok=True)
        wrapped = wrap_command(command, stop, None if kind == "train" else os.getpid())
        flags = NO_WINDOW
        if kind == "spectate":
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        with (stop.parent / f"{job_id}.log").open("xb") as log:
            process = subprocess.Popen(wrapped, cwd=self.root, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, creationflags=flags,
                                       env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
        job = dict(id=job_id, pid=process.pid, kind=kind, process=process,
                   started=time.time(), stop_file=str(stop))
        self.jobs[kind] = job
        if kind == "train":
            temp = self.store / f"{job_id}.json"
            temp.write_text(json.dumps({k: v for k, v in job.items() if k != "process"}), encoding="utf-8")
            temp.replace(self.store / "train-job.json")
        return self.job_view(job)

    @staticmethod
    def new_id(kind):
        return datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(5) + "-" + kind

    @staticmethod
    def ended(path):
        try:
            with open_shared(path) as file:
                file.seek(max(0, os.fstat(file.fileno()).st_size - 60))
                return b'"result":' in file.read()
        except OSError:
            return False

    def replay(self, replay, offset):
        folder = self.store / "spectate"
        ids = sorted((p.name for p in folder.iterdir() if REPLAY_ID.fullmatch(p.name)), reverse=True)[:5] if folder.is_dir() else []
        if not ids:
            return {"id": None, "games": [], "frames": [], "offset": 0}
        # A game cut short by closing the launcher has no end; only the one being recorded may lack it.
        done = [name for name in ids if self.ended(folder / name / "frames.jsonl")]
        ids = [name for name in ids if name in done or (name == ids[0] and self.active("spectate"))]
        if not ids:
            return {"id": None, "games": [], "frames": [], "offset": 0}
        selected = replay if replay in ids else (done or ids)[0]
        target = folder / selected / "frames.jsonl"
        if not target.resolve().is_relative_to(folder.resolve()):
            raise Failure(404, "找不到示範對局。")
        data, end = read_increment(target, offset if selected == replay else 0, 262144)
        return {"id": selected, "games": ids, "frames": list(rows(data.splitlines())), "offset": end}

    def action(self, name, body):
        if self.read_only:
            raise Failure(403, "唯讀預覽：不能啟動工作或修改設定。")
        fields = {
            "play": {"mode", "confirm_training", "check"}, "train": {"hours"},
            "real-train": {"confirm_training", "check"},
            "stop": {"job"}, "deck": {"deck"}, "settings": {"temperature", "policy_weights"},
            "spectate": {"speed", "next"}, "owned": {"card", "owned"}, "check-cards": set(),
        }
        if name not in fields:
            raise Failure(404, "沒有這個動作。")
        if set(body) - fields[name]:
            raise Failure(400, "有不認得的設定，請重新整理後再試。")
        with self.lock:
            return self._action(name, body)

    def conflicts(self):
        """Why starting something on MuMu now would disturb other work on this computer."""
        found = []
        scripts = {pid: re.search(r"([\w-]+\.py)\b", cmd.partition(" -- ")[2] or cmd) for pid, cmd in self.processes or []}
        users = [scripts[pid][1] if scripts.get(pid) else f"程序 {pid}" for pid in mumu_clients()]
        hold = self.store / "mumu-hold.txt"  # 其他工作可以把用途寫在這裡，30 分鐘內有效
        try:
            if time.time() - hold.stat().st_mtime < 1800:
                users.append(hold.read_text(encoding="utf-8-sig", errors="replace").strip()[:80] or "其他工作")
        except OSError:
            pass
        if users:
            found.append(f"MuMu 正在使用中：{'、'.join(users)}。現在開始會互相干擾。")
        if self.trainer() or self.active("train"):
            found.append("模擬訓練正在用顯示卡，現在開始兩邊都會變慢。")
        return found

    def _action(self, name, body):
        if name == "deck":
            deck = body["deck"]
            if deck is not None and (not isinstance(deck, list) or any(type(card) is not str for card in deck)):
                raise ValueError("請選擇 8 張不同的牌，或改回自動辨識。")
            config = start.update_deck(deck, root=self.root)
            self.book.set_owned(config["deck"] or [])
            return {"config": config}
        if name == "owned":
            card, owned = body["card"], body["owned"]
            if type(owned) is not bool or card not in [row["id"] for row in self.cards]:
                raise ValueError("找不到這張牌。")
            self.book.set_owned([card], owned)
            return {}
        if name == "check-cards":
            threading.Thread(target=self.book.update, daemon=True).start()
            return {}
        if name == "settings":
            temp, policy = body["temperature"], body["policy_weights"]
            if not finite(temp) or temp < 0 or policy not in ("best", None):
                raise ValueError("請填有效的非負溫度，並選擇支援的模型。")
            return {"config": start.write_play_config(
                {**self.config(), "temperature": temp, "policy_weights": policy}, root=self.root)}
        if name == "stop":
            value = body["job"]
            if not isinstance(value, str):
                raise ValueError("工作名稱不正確。")
            eligible = self.active("train") or self.owned_train() if value == "train" else next(
                (job for kind in self.jobs if (job := self.active(kind)) and job["id"] == value), None)
            if not eligible:
                own = self.owned_train()
                eligible = own if own and own["id"] == value else None
            if not eligible:
                raise Failure(403, "無法停止由其他視窗啟動或已結束的工作。")
            self.stop_path(eligible["id"]).touch()
            return {"job": self.job_view(eligible)}
        if name == "spectate":
            speed = body.get("speed", 1)
            skip = body.get("next", False)
            if type(speed) is not int or speed not in (1, 2, 4) or type(skip) is not bool:
                raise ValueError("示範速度只能選 1、2 或 4 倍。")
            job, line = self.active(name), self.monitor.contestants()
            busy = self.trainer() or any(RUN_LIVE.search(cmd) for _, cmd in self.processes or [])
            if job:
                if "speed" in body:
                    (self.store / "spectate/speed").write_text(str(speed), encoding="ascii")
                if skip:
                    folder = self.store / "spectate"
                    game = max((p for p in folder.iterdir() if REPLAY_ID.fullmatch(p.name) and not p.is_symlink()),
                               default=None)
                    if game is not None and game.is_dir():
                        (game / "next").touch()
                return {"job": self.job_view(job)}
            if skip:
                raise Failure(409, "示範尚未啟動，請先按開始示範。")
            if self.active("live", "dry-run"):
                raise Failure(409, "對戰正在進行，錄示範會拖慢反應，請打完再開始。")
            # Training and ladder battles need the processor more: one game, only on time nothing else wants.
            gentle = ["--games", "1", "--gentle"] if busy or self.active("train", "real-train") else []
            if line:
                gentle += ["--training", line["folder"], "--base", str(self.root / line["base"]), "--focus", line["focus"]]
            replay = self.store / "spectate"
            replay.mkdir(parents=True, exist_ok=True)
            (replay / "speed").write_text(str(speed), encoding="ascii")
            return {"job": self.launch(name, [sys.executable, str(CODE_ROOT / "scripts/launcher_spectate.py"),
                                              "--root", str(self.root), "--assets-root", str(self.root), *gentle]),
                    "single": "--gentle" in gentle}
        if self.processes is None and name in ("train", "real-train", "play"):
            raise Failure(503, "正在確認現有工作，等幾秒後再試。")
        sim = self.trainer() or self.active("train")
        real = self.active("real-train") or any(REAL_TRAIN.search(line) for _, line in self.processes or [])
        play = self.active("live", "dry-run") or any(RUN_LIVE.search(line) for _, line in self.processes or [])
        if real:
            raise Failure(409, "真實環境訓練正在進行，請先停止再試。")
        check, confirmed = body.get("check", False), body.get("confirm_training", False)
        if type(check) is not bool or type(confirmed) is not bool:
            raise ValueError("確認欄位不正確。")
        if name == "play":
            mode = body["mode"]
            if mode not in ("live", "dry-run"):
                raise ValueError("請選擇開戰或只看不點。")
            if play:
                raise Failure(409, "已有一個對戰工作，請先停止再試。")
            if check:
                return {"warnings": self.conflicts()}
            if not confirmed and (warnings := self.conflicts()):
                raise Failure(409, "".join(warnings), code="confirm_training")
            if demo := self.active("spectate"):  # 錄示範會搶處理器，拖慢對戰反應
                self.stop_path(demo["id"]).touch()
            # "best" 交給 start.py 解析，才會帶上 --follow-training、局間自動換新版。
            return {"job": self.launch(mode, start.build_run_live_command(self.config(), mode, root=self.root))}
        if name == "train":
            hours = body["hours"]
            if not finite(hours) or not 0 < hours <= 168:
                raise ValueError("訓練時數必須大於 0，最多 168 小時。")
            if sim:
                raise Failure(409, "模擬訓練或正式比較已在進行，不能再開一個。")
            return {"job": self.launch(name, self.train_command(hours))}
        if sim or play:
            raise Failure(409, "請先停止模擬訓練或對戰，再開始真實環境訓練。")
        if check:
            return {"warnings": self.conflicts()}
        if not confirmed and (warnings := self.conflicts()):
            raise Failure(409, "".join(warnings), code="confirm_training")
        job_id = self.new_id(name)
        out = Path("runs/real_training") / job_id
        cmd = start.python_command() + [
            "scripts/auto_rl_train.py", "--mode", "training-camp", "--policy", "firstlight",
            "--firstlight-init", "models/firstlight/everlight.pt", "--firstlight-out", (out / "candidate.pt").as_posix(),
            "--checkpoint-root", out.as_posix(), "--capture", "mumu", "--driver", "mumu", "--manual-lobby",
            "--window", start.WINDOW_TITLE,
        ]
        if (detector := start.detector_in_use(self.root)) is not None:
            cmd += ["--detector", detector.as_posix()]
        if deck := self.config()["deck"]:
            cmd += ["--deck", ",".join(deck)]
        return {"job": self.launch(name, cmd, job_id=job_id)}


def finite(number):
    try:
        return type(number) in (int, float) and math.isfinite(number)
    except OverflowError:
        return False


def make_server(app, port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def log_message(self, fmt, *args):
            pass  # Never log bootstrap URLs or cookies.

        def send(self, status, data=b"", mime="application/json; charset=utf-8", headers=()):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(data)))
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def json(self, result, status=200):
            self.send(status, json.dumps(result, ensure_ascii=False).encode("utf-8"))

        def authorized(self):
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie", ""))
                value = cookie.get(self.cookie)
                return bool(value and value.value.isascii() and hmac.compare_digest(value.value, app.token))
            except CookieError:
                return False

        @property
        def cookie(self):
            return f"cr_launcher_{self.server.server_port}"

        def post_body(self):
            lengths = self.headers.get_all("Content-Length") or []
            if (len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,6}", lengths[0])
                    or self.headers.get("Transfer-Encoding")):
                raise Failure(400, "請求格式不正確。")
            length = int(lengths[0])
            self.connection.settimeout(5)
            if length > 8192:
                self.rfile.read(min(length, 65536))  # 先讀掉，否則 Windows 會在回應送達前重設連線
                raise Failure(413, "設定資料過大。")
            return self.rfile.read(length)

        def dispatch(self, post):
            payload = self.post_body() if post else None
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get_all("Host") != [host]:
                raise Failure(403, "只接受本機啟動器的網址。")
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if url.path.startswith("/api/"):
                if not self.authorized():
                    raise Failure(403, "連線已失效，請從啟動器重新開啟視窗。")
                if url.path == "/api/ping":
                    if post:
                        if self.headers.get_all("Origin") != ["http://" + host]:
                            raise Failure(403, "請從這個啟動器視窗操作。")
                        if self.headers.get_content_type() != "application/json":
                            raise Failure(415, "只接受 JSON 設定。")
                        data = json.loads(payload)
                        client = data.get("client") if isinstance(data, dict) else None
                    else:
                        client = query.get("client", [""])[0]
                    if not isinstance(client, str) or not CLIENT_ID.fullmatch(client):
                        raise Failure(400, "視窗識別碼不正確。")
                    if post:
                        app.window.depart(client)
                    else:
                        app.window.touch(client)
                    return self.send(204)
                app.window.touch()
                if post:
                    if self.headers.get_all("Origin") != ["http://" + host]:
                        raise Failure(403, "請從這個啟動器視窗操作。")
                    if app.read_only:
                        raise Failure(403, "唯讀預覽：不能啟動工作或修改設定。")
                    if self.headers.get_content_type() != "application/json":
                        raise Failure(415, "只接受 JSON 設定。")
                    body = json.loads(payload, parse_constant=lambda _: None)
                    if not isinstance(body, dict):
                        raise ValueError("請求必須是 JSON 物件。")
                    return self.json(app.action(url.path[5:], body))
                if url.path == "/api/state":
                    return self.json(app.state())
                if url.path == "/api/matches":
                    with app.match_lock:
                        return self.json(app.matches.read())
                if url.path == "/api/live":
                    return self.json(app.live.read(int(query.get("after", ["0"])[0])))
                if url.path == "/api/training":
                    return self.json(app.monitor.history())
                if url.path in ("/api/log", "/api/replay"):
                    offset = int(query.get("offset", ["0"])[0])
                    if not 0 <= offset <= 2**53 - 1:
                        raise ValueError("讀取位置不正確。")
                    if url.path == "/api/replay":
                        return self.json(app.replay(query.get("id", [""])[0], offset))
                    job = query.get("job", [""])[0]
                    if not JOB_ID.fullmatch(job):
                        raise Failure(404, "找不到工作輸出。")
                    folder = app.store / "jobs"
                    path = folder / f"{job}.log"
                    if not path.resolve().is_relative_to(folder.resolve()):
                        raise Failure(404, "找不到工作輸出。")
                    data, end = read_increment(path, offset)
                    return self.json({"text": data.decode("utf-8", errors="replace"), "offset": end})
                raise Failure(404, "找不到這個頁面。")
            if post:
                raise Failure(404, "找不到這個頁面。")
            if url.path == "/" and "token" in query:
                value = query["token"][0]
                if not value.isascii() or not hmac.compare_digest(value, app.token):
                    raise Failure(403, "啟動連結無效，請重新開啟啟動器。")
                app.window.touch()
                return self.send(303, headers=(("Location", "/"), ("Set-Cookie",
                    f"{self.cookie}={app.token}; HttpOnly; SameSite=Strict; Path=/")))
            static = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/replay.js": ("replay.js", "text/javascript; charset=utf-8"),
                "/arena3d.js": ("arena3d.js", "text/javascript; charset=utf-8"),
                "/training.js": ("training.js", "text/javascript; charset=utf-8"),
                "/favicon.svg": ("favicon.svg", "image/svg+xml"),
            }
            if url.path in static:
                file, mime = static[url.path]
                if url.path == "/" and self.authorized():
                    app.window.touch()
                return self.send(200, (UI / file).read_bytes(), mime)
            if match := re.fullmatch(r"/cards/([a-z0-9_]+)\.png", unquote(url.path)):
                if path := app.card_images.get(match[1]):
                    path = path.resolve()
                    if (path.is_relative_to(app.card_assets) or path.is_relative_to(app.book.folder.resolve())) and path.is_file():
                        return self.send(200, path.read_bytes(), "image/png")
            raise Failure(404, "找不到這個檔案。")

        def handle_request(self, post=False):
            try:
                self.dispatch(post)
            except Failure as exc:
                self.json({"error": exc.message, "code": exc.code}, exc.status)
            except (ValueError, TypeError, KeyError, RecursionError) as exc:
                self.json({"error": f"無法讀取資料，請檢查設定後再試。{exc}"}, 400)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                return
            except OSError as exc:
                self.json({"error": f"無法讀寫檔案或啟動工作，請確認檔案存在且有權限。{exc}"}, 500)

        do_GET = handle_request

        def do_POST(self):
            self.handle_request(True)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def browser_executable():
    for name, brand in (("msedge", "Microsoft/Edge"), ("chrome", "Google/Chrome")):
        if found := shutil.which(name):
            return found
        for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            path = Path(os.environ.get(key, ".")) / brand / "Application" / f"{name}.exe"
            if path.is_file():
                return str(path)
    return None


def window_file(root):
    return Path(root).resolve() / "runs/ui/window.json"


def show_window():
    """Bring the launcher's own window to the front; False when there is none."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    user = ctypes.WinDLL("user32", use_last_error=True)
    user.FindWindowExW.argtypes = (wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR)
    user.FindWindowExW.restype = wintypes.HWND
    for call in (user.IsWindowVisible, user.IsIconic, user.SetForegroundWindow):
        call.argtypes = (wintypes.HWND,)
    user.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
    window = None
    while window := user.FindWindowExW(None, window, "Chrome_WidgetWin_1", "cr-pro-agent"):
        if user.IsWindowVisible(window):
            if user.IsIconic(window):
                user.ShowWindow(window, 9)  # SW_RESTORE
            user.SetForegroundWindow(window)
            return True
    return False


def reopen(root):
    """Another launcher is running: show its window, or open a new one on it. False when it does not answer.

    A launcher outlives its window for a moment, or for minutes after a crash of the browser.
    Opening again in that time used to end with a message and no window.
    """
    if show_window():
        return True
    try:
        address = json.loads(window_file(root).read_text(encoding="utf-8"))
        url = f"http://127.0.0.1:{int(address['port'])}/?token={address['token']}"
        connection = http.client.HTTPConnection("127.0.0.1", int(address["port"]), timeout=2)
        try:
            connection.request("GET", url[url.index("/?"):])  # also keeps that launcher from retiring now
            if connection.getresponse().status != 303:
                return False
        finally:
            connection.close()
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        return False
    if browser := browser_executable():
        subprocess.Popen(browser_command(browser, url, Path(root).resolve() / "runs/ui/browser-profile"))
        return True
    return webbrowser.open(url)


class AlreadyOpen(Exception):
    pass


@contextmanager
def launcher_lock(root):
    """One writable launcher per data root; never let two launchers race jobs."""
    folder = Path(root) / "runs/ui"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "launcher.lock").open("a+b") as file:
        file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise AlreadyOpen from exc
        yield


def say(message, stream=None):
    if stream is not None:
        print(message, file=stream, flush=True)


def desktop_message(message, *, fallback=False):
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "cr-pro-agent", 0x30 if fallback else 0x40)
        if fallback:
            subprocess.Popen([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", "啟動.bat", "文字"],
                             cwd=CODE_ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)


def serve_window(app, server, *, no_window, desktop=False):
    url = f"http://127.0.0.1:{server.server_port}/?token={app.token}"
    say(url, sys.stdout)
    browser = None if no_window or app.read_only else browser_executable()
    try:
        if browser or (desktop and not no_window):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                return monitor_window(app, url, browser)
            finally:
                server.shutdown()
                thread.join()
        if not no_window and not webbrowser.open(url):
            return 1
        server.serve_forever()
    finally:
        app.stop_probing.set()
    return 0


def browser_command(browser, url, profile):
    return [browser, f"--app={url}", f"--user-data-dir={profile}", "--window-size=1280,820", "--no-first-run",
            "--no-default-browser-check", "--disable-background-networking", "--disable-background-mode",
            "--disable-sync", "--disable-gpu"]


def monitor_window(app, url, browser):
    launched = time.monotonic()
    process = None
    if browser:
        profile = app.store / "browser-profile"
        profile.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(browser_command(browser, url, profile))
    elif not webbrowser.open(url):
        raise OSError("找不到可用的瀏覽器")
    while True:
        code = process.poll() if process else 0
        if code not in (None, 0) and time.monotonic() - launched >= 15 and app.window.last_request <= launched:
            raise OSError(f"瀏覽器無法開啟視窗（代碼 {code}）")
        if app.window.expired(browser_exited=code is not None):
            if app.window.last_request <= launched:
                raise OSError("瀏覽器沒有連上啟動器")
            return 0
        time.sleep(.25)


def run(args):
    app = Launcher(args.root, args.read_only, probe=not args.no_probe)
    note = None if args.read_only else window_file(app.root)
    try:
        with make_server(app, args.port) as server:
            if note:
                note.write_text(json.dumps(dict(port=server.server_port, token=app.token)), encoding="utf-8")
            return serve_window(app, server, no_window=args.no_window, desktop=args.desktop)
    finally:
        app.stop_probing.set()
        app.live.close()
        if note:
            note.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="cr-pro-agent 桌面啟動器")
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--no-probe", action="store_true", help="不查詢本機程序及顯示卡（離線驗收）")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535 or (args.no_probe and not args.read_only):
        parser.error("連接埠必須介於 0 到 65535；--no-probe 僅供唯讀使用。")
    try:
        for attempt in range(30):
            try:
                with (nullcontext() if args.read_only else launcher_lock(args.root)):
                    return run(args)
            except AlreadyOpen:
                if reopen(args.root):
                    return 0
                time.sleep(.5)  # it may be closing: then the lock is free in a moment
        message = "啟動器已經在執行，但是沒有回應。請在工作管理員結束 pythonw.exe，再開一次。"
        if args.desktop:
            desktop_message(message)
        say(message, sys.stdout)
        return 1
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        message = f"無法開啟啟動器：{exc}"
        if args.desktop:
            desktop_message(message + "\n\n關閉此訊息後會開啟文字選單。", fallback=True)
        elif not isinstance(exc, (OSError, ValueError)):
            raise
        say(message, sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
