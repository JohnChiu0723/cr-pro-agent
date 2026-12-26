"""Read-only view of the PPO training line: every finished round, the running round, and version comparisons.

Nothing here writes under runs/crforge or opens a checkpoint. metrics.jsonl and the logs are only
appended to by the trainer; checkpoints are only stat'ed for their time.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import threading
import time
from datetime import datetime
from pathlib import Path

if __package__:
    from .launcher_data import open_shared, read_shared
else:
    from launcher_data import open_shared, read_shared

SUPERVISOR = re.compile(r'(?:^|[\s/\\"])train_overnight\.py(?=\s|"|$)', re.I)
TRAINER = re.compile(r"(?:^|\s)training\.crforge_rl\.train_ppo(?=\s|$)")
ARENA = re.compile(r"(?:^|\s)training\.crforge_rl\.arena(?=\s|$)")
ENDED = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d) training block ended .*-> (-?\d+)$")
ARENA_LINE = re.compile(r"^\[arena\] (\d+)/(\d+) games, (\d+)/hour", re.M)
OPPONENTS = {"everlight": "fixed", "current": "self", "snapshot": "past", "rush": "rush", "turtle": "turtle",
             "saver": "saver", "push_left": "push", "push_right": "push"}
METRICS = {"plays": "plays_per_game", "wait": "full_elixir_wait_ratio", "value": "explained_variance",
           "drift": "post_update_reference_kl", "speed": "decisions_per_second"}
CONTINUING = re.compile(r"\(continuing at (\d+),")
STARTUP = 180  # seconds a restarted trainer may take before its first collection


def split_command(line):
    if os.name != "nt":
        return shlex.split(line)
    import ctypes
    from ctypes import wintypes

    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int))
    parse.restype = ctypes.POINTER(wintypes.LPWSTR)
    count = ctypes.c_int()
    result = parse(line, ctypes.byref(count))
    if not result:
        return []
    try:
        return result[:count.value]
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes = (ctypes.c_void_p,)
        free(ctypes.cast(result, ctypes.c_void_p))


def option(argv, name):
    try:
        return argv[argv.index(name) + 1]
    except (ValueError, IndexError):
        return None


def process_started(pid):
    """Unix time a process was created, or None."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *map(ctypes.byref, times)):
            return None
        return ((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime) / 1e7 - 11644473600
    finally:
        kernel.CloseHandle(handle)


def number(value, digits=4):
    return round(value, digits) if type(value) in (int, float) and abs(value) < 1e12 else None


def compact(row):
    """The few numbers the page draws from one metrics.jsonl line."""
    versus = {}
    for name, counts in (row.get("opponent_results") or {}).items():
        key = OPPONENTS.get(name)
        if key and isinstance(counts, dict):
            won, played = versus.get(key, (0, 0))
            versus[key] = (won + counts.get("win", 0), played + sum(counts.values()))
    stage = row.get("stage_seconds") or {}
    return dict(versus=versus, games=row.get("games") or 0, decisions=row.get("decisions") or 0,
                seconds=number(stage.get("total"), 1), collect=number(stage.get("collect"), 1),
                **{key: number(row.get(name)) for key, name in METRICS.items()})


class TrainingMonitor:
    def __init__(self, root, clock=time.time):
        self.root = Path(root).resolve()
        self.base = self.root / "runs/crforge"
        self.clock = clock
        self.lock = threading.RLock()
        self.folder = None
        self.setup = {}
        self.reset()
        self.cache = {}
        self.births = {}

    def reset(self):
        self.offset, self.rounds, self.revision = 0, {}, getattr(self, "revision", 0) + 1

    def cached(self, path, parse):
        """parse(text) once per file version; the file is closed before parsing."""
        try:
            stat = path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            if self.cache.get(path, (None,))[0] != key:
                self.cache[path] = (key, parse(read_shared(path)))
            return self.cache[path][1]
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None

    # --- processes -------------------------------------------------------------------------------
    def find(self, processes):
        """(supervisor, trainer, arena) as (pid, argv) or None each."""
        found = [None, None, None]
        for pid, line in processes or []:
            for slot, pattern in enumerate((SUPERVISOR, TRAINER, ARENA)):
                if found[slot] is None and pattern.search(line) and "python" in line[:200].lower():
                    argv = split_command(line)
                    if "launcher_child.py" not in line or slot == 0:
                        found[slot] = (pid, argv)
        return found

    def out_path(self, argv):
        value = option(argv, "--out")
        return (self.root / value).resolve() if value else None

    def out_folder(self, argv):
        path = self.out_path(argv)
        return path if path and path.is_relative_to(self.base.resolve()) else None

    def born(self, pid):
        if pid not in self.births:
            self.births = {pid: process_started(pid), **dict(list(self.births.items())[-4:])}
        return self.births[pid]

    def choose(self, supervisor, trainer, arena=None):
        """The folder of the running training; else the line being compared; else the last one that trained."""
        for item in (trainer, supervisor):
            if item and (folder := self.out_folder(item[1])):
                return folder
        if arena and (report := self.out_folder(arena[1])) and report.parent.name == "arena":
            return self.newest(report.parent.parent, "*/metrics.jsonl") or report.parent.parent
        return self.newest(self.base, "*/metrics.jsonl", "*/*/metrics.jsonl")

    @staticmethod
    def newest(base, *patterns):
        found = [(at, path) for pattern in patterns for path in base.glob(pattern)
                 if (at := TrainingMonitor.stamp(path))]
        return max(found)[1].parent.resolve() if found else None

    @property
    def line(self):
        """The folder that holds this training together with its own comparisons, or None for the account's line."""
        folder = self.folder
        for path in (folder, folder.parent):
            if path != self.base.resolve() and (path / "arena").is_dir():
                return path
        return None

    @property
    def log(self):
        """The trainer's output, kept beside or just above its folder."""
        return next((path for folder in (self.folder, self.folder.parent) if (path := folder / "train.log").is_file()),
                    self.folder / "train.log")

    def remember(self, supervisor, trainer):
        """The deck and the starting model of this training. They are only on the command line, so keep them."""
        path = self.root / "runs/ui/training.json"
        item = trainer or supervisor
        if item and option(item[1], "--base"):
            self.setup = dict(out=str(self.folder), base=option(item[1], "--base"),
                              focus=option(item[1], "--focus-deck") or "account")
        elif self.setup.get("out") != str(self.folder):
            known = self.cached(path, json.loads)
            self.setup = known if isinstance(known, dict) and known.get("out") == str(self.folder) else {}

    def contestants(self):
        """What a shown game needs: this training's folder, its starting model and its deck."""
        with self.lock:
            if not self.folder or not self.setup.get("base") or not self.rounds or not (self.folder / "policy.pt").is_file():
                return None
            return dict(folder=str(self.folder), round=max(self.rounds), base=self.setup["base"], focus=self.setup["focus"])

    # --- finished rounds ---------------------------------------------------------------------------
    def update(self):
        path = self.folder / "metrics.jsonl"
        try:
            with open_shared(path) as file:
                if os.fstat(file.fileno()).st_size < self.offset:
                    self.reset()
                file.seek(self.offset)
                data = file.read()
        except OSError:
            return
        end = data.rfind(b"\n") + 1
        if not end:
            return
        self.offset += end
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
                iteration = row["iteration"]
                if type(iteration) is int:
                    self.rounds[iteration] = compact(row)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
        self.revision += 1

    def blocks(self):
        """[(end time, last iteration, whether the plan ended there)] from the supervisor's log."""
        path = self.folder / "supervisor.log"

        def parse(text):
            year = datetime.fromtimestamp(path.stat().st_mtime).year
            result = []
            for line in text.splitlines():
                if match := ENDED.match(line.strip()):
                    at = datetime.strptime(f"{year}-{match[1]}", "%Y-%m-%d %H:%M:%S").timestamp()
                    if at > self.clock() + 86400:  # written before New Year
                        at -= 365 * 86400
                    result.append([at, int(match[2]), False])
                elif line.rstrip().endswith("time is up") and result:
                    result[-1][2] = True
            return result

        return self.cached(path, parse) or []

    # --- comparisons -------------------------------------------------------------------------------
    @staticmethod
    def comparison(text):
        """One item per new version. A report lists a new version, the current one, then any other new versions."""
        first, current, *others = json.loads(text)["results"]

        def side(r):
            return dict(rate=r["win_rate"], games=r["valid_games"], wins=r["wins"], ci=r.get("win_rate_paired_bootstrap_95"))

        return [dict(player=r["player"], old=TrainingMonitor.version_of(current["player"]), new=side(r), base=side(current))
                for r in (first, *others)]

    @staticmethod
    def title(player):
        """A short name for a checkpoint path."""
        path = Path(player.replace("\\", "/"))
        if match := re.fullmatch(r"(block|snapshot)-(\d+)", path.stem):
            return f"第 {match[2]} {'段' if match[1] == 'block' else '輪'}"
        if match := re.fullmatch(r"round-(\d+)", path.parent.name):
            return f"{'原牌組' if path.parent.parent.name == 'account' else '通用'}第 {match[1]} 版"
        return {"everlight": "原始 Everlight", "everlight_sharp": "調整過的 Everlight", "best": "最好的一段"}.get(path.stem, path.stem)

    def line_versions(self, line):
        """A line with its own arena folder: the choice of its starting point, then one scorecard per block."""
        best = self.cached(line / "best.txt", lambda text: int(text)) if (line / "best.txt").is_file() else None
        chosen = Path(self.setup.get("base", "")).as_posix().lower()

        def parse(text):
            results = json.loads(text)["results"]
            if any(Path(r["player"]).is_relative_to(line) for r in results):
                return self.comparison(text)
            return [dict(player=r["player"], rate=r["win_rate"], games=r["valid_games"]) for r in results]

        start, items = None, []
        for path in sorted((line / "arena").glob("*.json"), key=lambda p: self.stamp(p) or 0):
            found = self.cached(path, parse) or []
            if found and "new" not in found[0]:
                start = [dict(name=self.title(r["player"]), rate=r["rate"], games=r["games"],
                              used=bool(chosen) and Path(r["player"]).as_posix().lower().endswith(chosen)) for r in found]
                continue
            for item in found:
                block = re.fullmatch(r"block-(\d+)", Path(item["player"]).stem)
                items.append({**{k: item[k] for k in ("new", "base")}, "old": None, "version": None, "round": None,
                              "name": "最後考試" if path.stem == "final" else self.title(item["player"]),
                              "best": bool(block) and int(block[1]) == best, "at": self.stamp(path)})
        return dict(best=None, deck=None, items=items, start=start, own=True)

    @staticmethod
    def version_of(player):
        match = re.search(r"/account/round-(\d+)/", player.replace("\\", "/"))
        return int(match[1]) if match else None  # None is the model this line started from

    def versions(self):
        """Every adopted version with the comparison that let it in, then comparisons not adopted yet."""
        if line := self.line:
            return self.line_versions(line)
        account = self.base / "account"
        state = self.cached(account / "state.json", json.loads) or {}
        best = state.get("best_round")
        result, seen = [], set()

        def key(item):  # the adopted report is a reordered copy of the comparison
            return item["player"], item["new"]["wins"], item["new"]["games"]

        for path in sorted(account.glob("arena-*.json"), key=lambda p: (len(p.name), p.name)):
            if (found := self.cached(path, self.comparison)) and (match := re.search(r"(\d+)", path.name)):
                result.append({**found[0], "version": int(match[1]), "at": self.stamp(path)})  # the adopted one is first
                seen.update(key(item) for item in found)
        for path in (self.root / "runs/arena").glob("account-*.json"):
            for item in self.cached(path, self.comparison) or []:
                # Reports about a version already in use are exams, not a step of this line.
                if key(item) not in seen and self.version_of(item["player"]) is None:
                    result.append({**item, "version": None, "name": Path(item["player"]).stem, "at": self.stamp(path)})
        for item in result:
            weights = Path(item.pop("player"))  # made elsewhere, its date says nothing about this line's rounds
            item["round"] = self.round_at(self.stamp(weights)) if weights.is_relative_to(self.folder) else None
        return dict(best=best if type(best) is int else None, deck=state.get("deck"), items=result)

    @staticmethod
    def stamp(path):
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    def breaks(self):
        """Last rounds before the training changed: a plan ended, or learning moved out of the rounds."""
        found = {iteration for _, iteration, plan in self.blocks() if plan and iteration in self.rounds}
        order = sorted(self.rounds)
        found.update(a for a, b in zip(order, order[1:])
                     if (self.rounds[a]["drift"] is None) != (self.rounds[b]["drift"] is None))
        return sorted(found)

    def round_at(self, at):
        ends = [iteration for ended, iteration, _ in self.blocks() if at is not None and ended <= at + 5]
        return ends[-1] if ends else None

    # --- the running round ---------------------------------------------------------------------------
    def live(self, trainer, supervisor):
        last = max(self.rounds, default=None)
        recent = [self.rounds[i] for i in sorted(self.rounds)[-6:]]
        mean = lambda key: (lambda v: sum(v) / len(v) if v else None)([r[key] for r in recent if r[key]])
        now, finished = self.clock(), self.stamp(self.folder / "metrics.jsonl")
        born = self.born(trainer[0])
        actors = int(option(trainer[1], "--actors") or 0)
        envs = int(option(trainer[1], "--envs") or 0)
        collect, total = mean("collect"), mean("seconds")
        begin = finished or now
        stage = "collect"
        if born and born > begin:  # restarted since the last finished round
            log = self.cached(self.log, lambda text: text)
            begin = born
            tail = (log or "").rpartition("[train] resumed from")[2]
            if "actor(s) ready" not in tail and now - born < STARTUP:
                stage = "start"
            elif ready := self.stamp(self.log):
                begin = max(born, min(ready, now))
        stamps = [self.stamp(self.folder / "scratch" / f"actor-{i}.pt") for i in range(actors)]
        done = [at for at in stamps if at and at > begin]
        if stage == "collect" and actors and len(done) == actors:
            stage, since = "learn", max(done)
            span = total - collect if total and collect else None
        else:
            since, span = begin, collect
        elapsed = max(0, now - since)
        result = dict(stage=stage, iteration=None if last is None else last + 1, elapsed=elapsed, span=span,
                      actors=actors, envs=envs, since=since,
                      done=[i for i, at in enumerate(stamps) if at and at > begin],
                      round_elapsed=max(0, now - begin), round_span=total)
        if supervisor and (hours := option(supervisor[1], "--hours")) and (born := self.born(supervisor[0])):
            try:
                result["plan_end"] = born + float(hours) * 3600
            except ValueError:
                pass
        elif total and stage != "start" and (rounds := option(trainer[1], "--iterations")) and rounds.isdecimal():
            starts = self.cached(self.log, CONTINUING.findall) or [0]
            left = int(starts[-1]) + int(rounds) - result["iteration"] if last is not None else int(rounds)
            if left > 0:
                result["plan_end"] = begin + total * left
        return result

    def compare_progress(self, argv):
        path = self.out_path(argv)
        result = dict(stage="compare")
        if path:
            if path.parent.name == "arena" and self.out_folder(argv):  # a training line's own comparison
                result.update(stage="choose" if path.stem.startswith("base") else "compare",
                              name="最後考試" if path.stem == "final" else self.title(path.stem))
            found = self.cached(path.with_suffix(".log"), ARENA_LINE.findall)
            if found:
                done, total, rate = map(int, found[-1])
                result.update(done=done, total=total, rate=rate)
        return result

    # --- API ---------------------------------------------------------------------------------------
    def status(self, processes):
        with self.lock:
            supervisor, trainer, arena = self.find(processes)
            folder = self.choose(supervisor, trainer, arena)
            if folder != self.folder:
                self.folder = folder
                self.reset()
            if folder is None:
                return dict(running=False, live=None, revision=self.revision, iteration=None, name=None)
            self.remember(supervisor, trainer)
            self.update()
            live = None
            if trainer:
                live = self.live(trainer, supervisor)
            elif arena:
                live = self.compare_progress(arena[1])
            elif supervisor:
                live = dict(stage="start")
            rows = self.rounds.values()
            return dict(running=bool(live), live=live, revision=self.revision, name=folder.name,
                        focus=self.setup.get("focus"), base=self.title(self.setup["base"]) if self.setup.get("base") else None,
                        iteration=max(self.rounds, default=None),
                        finished=self.stamp(folder / "metrics.jsonl"),
                        games=sum(r["games"] for r in rows), decisions=sum(r["decisions"] for r in rows),
                        versions=self.versions())

    def history(self):
        with self.lock:
            order = sorted(self.rounds)
            rows = [self.rounds[i] for i in order]
            keys = list(dict.fromkeys(OPPONENTS.values()))
            return dict(revision=self.revision, rounds=order, games=[r["games"] for r in rows],
                        versus={k: [list(r["versus"].get(k, (0, 0))) for r in rows] for k in keys},
                        metrics={k: [r[k] for r in rows] for k in (*METRICS, "seconds")},
                        breaks=self.breaks(),
                        ) if self.folder else dict(revision=self.revision, rounds=[], games=[], versus={}, metrics={}, breaks=[])

    def resume_command(self, processes):
        """The script and options of the running supervisor, so the same line can be continued later."""
        supervisor = self.find(processes)[0]
        if not supervisor or not self.out_folder(supervisor[1]):
            return None
        argv = supervisor[1]
        start = next((i for i, part in enumerate(argv) if SUPERVISOR.search(part)), None)
        return None if start is None or option(argv, "--hours") is None else ["scripts/train_overnight.py", *argv[start + 1:]]
