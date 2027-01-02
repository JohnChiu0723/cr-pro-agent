"""The long chain: practise, exam, look where it is stuck, try one thing, keep it only if it helps, and again.

The plan is in docs/TRAINING_CHAIN.md and the list of things to try in configs/training_chain.json. Everything that
happened is in runs/chain/state.json, so starting this file again goes on from there. It never deletes or overwrites a
saved version: a step back means going on from an older save in a new folder.

py -3.12 scripts/training_chain.py            go on (one copy at a time)
py -3.12 scripts/training_chain.py --status   what it is doing
py -3.12 scripts/training_chain.py --resume-tests   after a review: try things from the list again
A file runs/chain/PAUSE stops the work until it is removed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAIN, RUNS, VERIFY = ROOT / "runs/chain", ROOT / "runs/crforge", ROOT / "runs/verify"
LIVE = ROOT / "runs/live_loop"  # Files shared with the thread that plays the live matches.
CONFIG = ROOT / "configs/training_chain.json"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
BASE = RUNS / "deck_hog/ppo_v4/block-5.pt"
LONG = RUNS / "deck_hog_cycle/long_v1"
PYTHON = [sys.executable, "-u"]
# Windows looks into System32 first, where another "bash" may be.
BASH = next((p for p in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")) if p and Path(p).is_file()), "bash")
OPPONENTS = [RUNS / "lookahead_v1/round-2/policy.pt", RUNS / "base/everlight_sharp.pt"]
MATCH = "--focus-deck hog_cycle --live-delay --live-levels 1 --live-decks 0.7 --delay-mix 0.22 0.77 0.01 --live-noise measured".split()
LEARN = ("--account-deck --full-view --vision-noise --explore 2 1.5 --actor-threads 1 --actor-device server --critic units --trainable all "
         "--replay-chunk 16 --sequence-length 32 --minibatch-sequences 256 --epochs 1 --critic-lr 3e-5 --clip 0.2 --target-kl 0.015 "
         "--entropy-coef 0.001 --gamma 0.999 --lam 0.99 --actors 10 --envs 96 --decisions-per-actor 9216").split()
LEAGUE = ("--deck-mix 0.1 0.3 0.6 --league 0.4 0.3 0.3 0 --opponent-styles self=6 push=2 rush=1 turtle=1 saver=1 "
          "--policy-lr 1e-5 --kl-initial 0.02 --kl-min 0.02 --kl-target 0.10 --past-selves 20").split()
LEVELS = "level lead of the opponent=written in docs/TRAINING_CHAIN.md: the chain tests and sets it apart for training and exams"
GUEST = "guest opponent=a policy trained to find weaknesses, which passed the line in runs/verify/seeker/standard.md"
STALL_S, FREE_GB = 40 * 60, 5


class NeedsJudgement(Exception):
    """This step cannot go on without a look by the person or Claude in charge."""


class Halt(NeedsJudgement):
    """The computer is in trouble, not the step: everything waits and nothing is given up."""


class Paused(Exception):
    pass


def read(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part, path)


def rows_of(folder) -> list[dict]:
    path, rows = Path(folder) / "metrics.jsonl", {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.endswith("}"):
                row = json.loads(line)
                rows[row["iteration"]] = row
    return [rows[i] for i in sorted(rows)]


def judge(gain, margin, earlier=()) -> str:
    """The lines of the long training (2026-12-31): percent points against the version to beat."""
    if gain - margin > 0:
        return "formal"
    if gain <= -5 or (gain + margin < 0 and earlier and sum(earlier[-1]) < 0):
        return "back"
    return "stuck"


def by_lead(report) -> dict:
    """Win rate at our levels by how far the opponent's towers are ahead."""
    found = {}
    for player in report["results"][:2]:
        for game in player["per_game"]:
            if game["group"].endswith("wide"):
                continue
            levels = game["seat_levels"]
            found.setdefault(levels[1 - game["seat"]][0] - levels[game["seat"]][0], []).append(game["result"] == "win")
    return {lead: (sum(won) / len(won), len(won)) for lead, won in sorted(found.items())}


def only_luck(rows, problems) -> bool:
    """Whether a stop for losing to one kind of opponent is no more than chance (the false stop at round 597)."""
    for problem in problems:
        if " against " not in problem:
            return False
        kind = problem.split(" against ")[1].split(",")[0]
        counts = [(sum(r["opponent_results"].get(kind, {}).values()), r["opponent_results"].get(kind, {}).get("win", 0)) for r in rows]
        (n1, w1), (n0, w0) = (tuple(map(sum, zip(*part))) if part else (0, 0) for part in (counts[-20:], counts[-120:-20]))
        if n0 < 300 or not 0 < w0 < n0:
            return False
        p = w0 / n0
        if (w1 / n1 - p) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n0)) < -3.5:
            return False
    return True


class Chain:
    poll = 60

    def __init__(self, home=CHAIN, config=CONFIG):
        self.home, self.config = Path(home), read(config)
        self.home.mkdir(parents=True, exist_ok=True)
        self.state = read(self.home / "state.json") or {
            "phase": "handover", "main": {"folder": str(LONG)}, "good": None, "rival": str(BASE), "exams": [], "profile": {"train": "old", "exam": "old"},
            "extra": [], "item": None, "done": {}, "fails": 0, "review": False, "stops": 0, "seed": 0, "told": []}

    # --- records

    def save(self, **changes):
        self.state.update(changes)
        write(self.home / "state.json", self.state)
        self.beat()

    def beat(self, doing=None):
        s = self.state
        self.doing = doing or getattr(self, "doing", "")
        (self.home / "heartbeat").write_text(time.strftime("%F %T"), encoding="utf-8")
        item = s["item"] and next((i["title"] for i in self.items() if i["id"] == s["item"]["id"]), s["item"]["id"])
        rows = [f"更新：{time.strftime('%F %T')}", f"現在：{PHASES[s['phase']]}{f'（{item}）' if item else ''} {self.doing}", f"主線：{s['main']['folder']}",
                f"要打贏的版本：{s['rival']}", f"練習／考試的對手等級：{s['profile']['train']}／{s['profile']['exam']}", f"連續沒用的項目：{s['fails']}"
                + ("，已停止加小修改，要重新檢查整個練法" if s["review"] else ""), "", "考試：", *(f"- {json.dumps(e, ensure_ascii=False)}" for e in s["exams"]),
                "", "待試清單：", *(f"- {i['title']}：{s['done'].get(i['id']) or ('等人處理：' + i['blocked_by'] if i.get('blocked_by') else '還沒做')}" for i in self.items())]
        (self.home / "status.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    def tell(self, text, once=None):
        """A line for whoever looks in on the chain."""
        if once in self.state["told"]:
            return
        if once:
            self.state["told"].append(once)
        with open(self.home / "notices.md", "a", encoding="utf-8") as out:
            out.write(f"- {time.strftime('%F %T')} {text}\n")
        print(text, flush=True)

    def items(self) -> list[dict]:
        """The list, then whatever other threads put into runs/chain/queue (one JSON file for each item)."""
        more = []
        for path in sorted((self.home / "queue").glob("*.json")):
            try:
                item = read(path)
                needed = {"id", "title", "kind", "pass_line"} | ({"steps", "decide", "adopt"} if item["kind"] == "test" and not item.get("blocked_by") else set())
                assert needed <= item.keys() and item["kind"] in ("test", "report") and item["id"] not in {i["id"] for i in self.config["items"] + more}
                more.append(item)
            except (ValueError, KeyError, TypeError, AssertionError) as error:
                self.tell(f"待試清單讀不懂 {path.name}：{error!r}", once=f"queue-{path.name}-{path.stat().st_mtime_ns}")
        return self.config["items"] + more

    def seed(self, first) -> int:
        """Every exam gets battles that no exam had before."""
        self.save(seed=self.state["seed"] + 1)
        return first + self.state["seed"]

    # --- running programs

    def run(self, command, log, watch=None, profile="old"):
        """Run one program to its end. ``watch`` may return a reason to stop it."""
        if (self.home / "PAUSE").exists():
            raise Paused
        if shutil.disk_usage(ROOT).free < FREE_GB << 30:
            raise Halt(f"硬碟剩不到 {FREE_GB} GB")
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        environment = {k: v for k, v in os.environ.items() if k != "CHAIN_MODE"} | {"CHAIN_PROFILE": profile, "PYTHONPATH": "src;.", "PYTHONUTF8": "1"}
        with open(log, "a", encoding="utf-8") as out:
            command = [BASH if c == "bash" else str(c) for c in command]
            child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            try:
                while True:
                    try:
                        return child.wait(self.poll), None
                    except subprocess.TimeoutExpired:
                        pass
                    self.beat()
                    if (self.home / "PAUSE").exists():
                        raise Paused
                    if watch and (reason := watch()):
                        return None, reason
            finally:
                if child.poll() is None:
                    stop_tree(child.pid)

    def folder(self, name, source, latest, before) -> Path:
        """A new folder that goes on from a save. The older selves are shared with the old folder, not copied."""
        home, again = RUNS / "deck_hog_cycle/chain", 1
        out = home / name
        while (out / "latest.pt").is_file():  # Going back to the same round twice must not end up in the version that failed.
            again += 1
            out = home / f"{name}-{again}"
        out.mkdir(parents=True, exist_ok=True)
        for one in Path(source).glob("snapshot-*.pt"):
            if int(one.stem.split("-")[1]) < before and not (out / one.name).exists():
                os.link(one, out / one.name)
        if (selves := Path(source) / "past-selves.json").is_file() and Path(latest).name == "latest.pt":
            shutil.copy(selves, out)
        shutil.copy(latest, out / "latest.part")
        os.replace(out / "latest.part", out / "latest.pt")
        return out

    def next_round(self, folder) -> int:
        import torch
        return torch.load(Path(folder) / "latest.pt", map_location="cpu", weights_only=True)["iteration"] + 1

    def learn(self, folder, target, mode="train", profile=None, extra=(), arguments=None):
        """Train to round ``target``. Returns None when it got there, else why it must go back."""
        folder, early = Path(folder), 0
        profile = profile or self.state["profile"]["train"]
        while True:
            start = self.next_round(folder) if (folder / "latest.pt").is_file() else 0
            if start >= target:
                return None
            with open(folder / "starts.txt", "a") as out:
                out.write(f"{start}\n")
            with open(folder / "profiles.txt", "a") as out:
                out.write(f"{start} {profile}\n")
            differs = (["--differs", LEVELS] if profile != "old" else []) + (["--differs", GUEST] if "--guest" in extra else [])
            began, seen = time.time(), [None]

            def watch():
                rows = rows_of(folder)
                at = rows[-1]["iteration"] if rows else start
                self.beat(f"第 {at} 輪，目標第 {target - 1} 輪")
                if at != seen[0]:
                    seen[:] = [at]
                    if mode == "train" and (found := self.problems(folder, rows, profile)):
                        return found
                newest = max([p.stat().st_mtime for p in folder.iterdir()] + [began])
                return "stall" if time.time() - newest > STALL_S else None

            code, reason = self.run([*PYTHON, ROOT / "scripts/chain_run.py", mode, "--base", BASE, "--anchor", BASE, "--resume", *MATCH, *LEARN, *LEAGUE,
                                     "--critic-warmup", 6, "--snapshot-every", 20, *extra] + [*differs, "--iterations", target - start, "--out", folder]
                                    if arguments is None else
                                    [*PYTHON, ROOT / "scripts/chain_run.py", mode, *arguments, *MATCH, *LEARN, *differs, "--iterations", target - start, "--out", folder],
                                    folder / "train.log", watch, profile)
            if isinstance(reason, list):
                if only_luck(rows_of(folder), reason):
                    self.tell(f"自動檢查停了一次，查過是運氣，從存檔接著練：{reason}（{folder.name}）")
                    with open(folder / "luck.txt", "a") as out:
                        out.write(f"{seen[0]}\n")
                    continue
                return f"自動檢查停下：{reason}"
            if code != 0:
                early += 1
                self.tell(f"訓練提早停了（第 {early} 次，{reason or code}），從存檔重開：{folder}")
                if early >= 3:
                    raise NeedsJudgement(f"訓練連續三次提早停：{folder / 'train.log'}")
                time.sleep(min(self.poll, 60))

    def problems(self, folder, rows, profile):
        """guard.py's checks. What is normal against each kind of opponent comes from this folder once it has 90 steady rounds."""
        spec = importlib.util.spec_from_file_location("guard", VERIFY / "hog_cycle/guard.py")
        guard = importlib.util.module_from_spec(spec)
        sys.argv, kept = ["guard.py", str(folder)], sys.argv
        try:
            spec.loader.exec_module(guard)
        finally:
            sys.argv = kept
        starts = [int(x) for x in (Path(folder) / "starts.txt").read_text().split()]
        since = None
        for line in (Path(folder) / "profiles.txt").read_text().splitlines():  # Other levels make another normal.
            at, name = line.split()
            since = (int(at), name) if since is None or since[1] != name else since
        steady = [r for r in rows if r["iteration"] >= since[0] and not any(s <= r["iteration"] < s + 10 for s in starts)]
        lucky = [int(x) for x in (Path(folder) / "luck.txt").read_text().split()] if (Path(folder) / "luck.txt").is_file() else []
        kinds, floor = {}, None
        if Path(folder) != LONG and len(steady) >= 100:
            first = steady[:80]
            for kind in guard.NORMAL:
                n = sum(sum(r["opponent_results"].get(kind, {}).values()) for r in first)
                kinds[kind] = sum(r["opponent_results"].get(kind, {}).get("win", 0) for r in first) / max(1, n)
            floor = .75 * sum(r["wins"] for r in first) / max(1, sum(r["games"] for r in first))
        elif profile == "old":
            kinds = guard.NORMAL
        guard.NORMAL = kinds
        found = [p for p in guard.problems(rows, starts) if not p.endswith("below 17%") or (floor is None and profile == "old")]
        last = steady[-20:]
        if floor and len(last) == 20 and (rate := sum(r["wins"] for r in last) / max(1, sum(r["games"] for r in last))) < floor:
            found.append(f"wins {rate:.1%}, normal {floor / .75:.1%}")
        # After a stop that was luck the same 20 rounds must not stop it again.
        return [p for p in found if not (" against " in p and lucky and rows[-1]["iteration"] < lucky[-1] + 20)]

    def exam(self, name, new, old, pairs, seed, staged=False) -> dict:
        out = self.home / "exams" / f"{name}.json"
        profile = self.state["profile"]["exam"]
        for attempt in range(3):
            if out.is_file():
                break
            self.beat(f"考試 {name}")
            self.run([*PYTHON, ROOT / "scripts/chain_run.py", "exam", "--account", old, "--weights", new, "--opponents", *OPPONENTS, *MATCH, "--full-view", new, old,
                      *(["--staged"] if staged else ["--pairs", pairs]), "--seed", seed, "--workers", 6, *(["--differs", LEVELS] if profile != "old" else []),
                      "--out", out], out.with_suffix(".log"), profile=profile)
        else:
            if not out.is_file():
                raise NeedsJudgement(f"考試開不起來：{out.with_suffix('.log')}")
        report = read(out)
        gain, games = report["results"][0]["gain"]["all"], [r["valid_games"] + r["faults"] for r in report["results"][:2]]
        if sum(r["faults"] for r in report["results"][:2]) > .01 * sum(games):
            os.replace(out, bad := out.with_name(f"{out.stem}-faulty-{int(time.time())}.json"))  # A retry plays it again.
            raise NeedsJudgement(f"考試壞掉的對局超過 1%：{bad}")
        return {"name": name, "gain": round(100 * gain["mean"], 1), "margin": round(100 * gain["margin_95"], 1), "pairs": gain["pairs"],
                "profile": profile, "accepted": report["results"][0].get("accepted"), "file": str(out)}

    # --- the steps of one turn; each can be started again

    def handover(self):
        """Tonight's exam and deck comparison still belong to runs/verify/hog_cycle/long.sh."""
        verdict = read(LONG / "verdict.json", {"gains": []})
        if len(verdict["gains"]) >= 2 and not running("long.sh"):
            compare = VERIFY / "deck_compare/main.json"
            if not compare.is_file():
                self.beat("換牌比較")
                self.run(["bash", VERIFY / "deck_compare/after_exam.sh", LONG / "exam-2.log", LONG / "round-680.pt"], VERIFY / "deck_compare/after_exam.txt")
                if not compare.is_file():
                    self.tell("換牌比較沒有結果，先往下走，要人看 runs/verify/deck_compare/after_exam.txt")
            (g1, e1), (g, e) = verdict["gains"][:2]
            self.state["exams"] = [{"name": "exam-1", "gain": g1, "margin": e1, "profile": "old"}, {"name": "exam-2", "gain": g, "margin": e, "profile": "old", "file": str(LONG / "exam-2.json")}]
            self.state["good"] = {"folder": str(LONG), "latest": str(LONG / "latest-400.pt"), "policy": str(LONG / "round-400.pt"), "round": 400}
            self.tell(f"接手：第二次考試 {g:+.1f} ± {e:.1f}，{judge(g, e, [(g1, e1)])}")
            return self.after_exam(LONG, 680, judge(g, e, [(g1, e1)]))
        if running("long.sh"):
            # After exam 2 verdict.py hands over. Had this program been closed then, long.sh went on by itself.
            self.late = getattr(self, "late", 0) + 1 if len(verdict["gains"]) >= 2 else 0
            if self.late >= 5:
                self.tell("長訓練在考試後自己接著練了，現在停下它來接手，進度在存檔裡")
                stop_script("long.sh")
            self.beat("等第二次考試和換牌比較")
            time.sleep(self.poll)
            return "handover"
        if stop := read(LONG / "guard.json"):
            if not only_luck(rows_of(LONG), stop["problems"]):
                raise NeedsJudgement(f"長訓練被自動檢查停下，不像運氣：{stop}")
            os.replace(LONG / "guard.json", LONG / f"guard-{stop['iteration']}.json")
            self.tell(f"長訓練被自動檢查停下，查過是運氣，從存檔接回：{stop}")
        self.beat("重開長訓練")
        code, _ = self.run(["bash", VERIFY / "hog_cycle/long.sh", "plain"], self.home / "long.log", watch=self.beat)
        if len(read(LONG / "verdict.json", {"gains": []})["gains"]) < 2 and not (LONG / "guard.json").is_file():
            raise NeedsJudgement(f"長訓練停了（{code}），看 runs/chain/long.log")
        return "handover"

    def after_exam(self, folder, at, result):
        folder = Path(folder)
        if result == "back":
            good = self.state["good"]
            self.tell(f"考試明顯退步，回到第 {good['round']} 輪的存檔")
            back = self.folder(f"back-{at}-to-{good['round']}", good["folder"], good["latest"], good["round"])
            self.state["main"] = {"folder": str(back)}
            return "pick"
        kept = folder / f"latest-{at}.pt"
        if not kept.is_file():
            shutil.copy(folder / "latest.pt", kept.with_suffix(".part"))
            os.replace(kept.with_suffix(".part"), kept)
        self.state["good"] = {"folder": str(folder), "latest": str(kept), "policy": str(folder / f"round-{at}.pt"), "round": at}
        return "formal" if result == "formal" else "pick"

    def train(self):
        main = self.state["main"]
        if "target" not in main:
            main["target"] = self.next_round(main["folder"]) + self.config["rounds"]
            self.save()
        if why := self.learn(main["folder"], main["target"], extra=self.state["extra"]):
            good, stops = self.state["good"], self.state["stops"] + 1
            self.state["stops"] = stops
            if stops >= 2:
                raise NeedsJudgement(f"主線在同一段被停下兩次。{why}")
            self.tell(f"{why}。回到第 {good['round']} 輪的存檔重練")
            back = self.folder(f"stop-{main['target']}-to-{good['round']}", good["folder"], good["latest"], good["round"])
            self.state["main"] = {"folder": str(back)}
            return "train"
        return "exam"

    def frozen(self, folder, at) -> Path:
        """The version a folder has reached, kept under its round."""
        kept = Path(folder) / f"round-{at}.pt"
        if not kept.is_file():
            shutil.copy(Path(folder) / "policy.pt", kept.with_suffix(".part"))
            os.replace(kept.with_suffix(".part"), kept)
        return kept

    def exam_main(self):
        main = self.state["main"]
        at = main.get("target") or self.next_round(main["folder"])
        if "exam_seed" not in main:
            main["exam_seed"] = self.seed(20010)
            self.save()
        new = self.frozen(main["folder"], at)
        found = self.exam(f"main-{at}-{main['exam_seed']}", new, self.state["rival"], self.config["exam_pairs"], main["exam_seed"])
        earlier = [(e["gain"], e["margin"]) for e in self.state["exams"] if e["profile"] == found["profile"] and e.get("rival", str(BASE)) == self.state["rival"]]
        result = judge(found["gain"], found["margin"], earlier)
        self.state["exams"].append(found | {"rival": self.state["rival"], "result": result})
        self.tell(f"第 {at} 輪考試：{found['gain']:+.1f} ± {found['margin']:.1f}，{result}")
        folder = main["folder"]
        self.state["main"], self.state["stops"] = {"folder": folder}, 0
        return self.after_exam(folder, at, result)

    def formal(self):
        good = self.state["good"]
        if "formal_seed" not in good:
            good["formal_seed"] = self.seed(30000)
            self.save()
        found = self.exam(f"formal-{good['round']}-{good['formal_seed']}", good["policy"], self.state["rival"], None, good["formal_seed"], staged=True)
        self.state["exams"].append(found | {"rival": self.state["rival"]})
        if not found["accepted"]:
            self.tell(f"第 {good['round']} 輪正式考試沒過：{found['gain']:+.1f} ± {found['margin']:.1f}")
            return "pick"
        passed = self.home / "passed" / f"round-{good['round']}-{good['formal_seed']}.pt"
        passed.parent.mkdir(exist_ok=True)
        shutil.copy(good["policy"], passed)
        self.state["rival"] = str(passed)
        text = f"對前一版 {found['gain']:+.1f} ± {found['margin']:.1f} 個百分點，{found['pairs']} 組模擬對局"
        self.tell(f"新版過了正式考試：{text}，存在 {passed}。之後改成要打贏這一版")
        self.offer(passed, good["round"], text, found["file"])
        return "train"

    def offer(self, passed, at, text, report):
        """Put the version where the live side looks for it. That side tries it in real matches and decides."""
        from training.crforge_rl.decks import FOCUS_DECKS
        folder = RUNS / "deck_hog_cycle" / f"live_{passed.stem}"
        (folder / "round-1").mkdir(parents=True, exist_ok=True)
        shutil.copy(passed, folder / "round-1/policy.pt")
        if (checked := Path(report).with_name(f"{Path(report).stem}-live-check.json")).is_file():
            shutil.copy(checked, folder / "round-1/live-check.json")
        write(folder / "state.json", {"best_round": 1, "deck": list(FOCUS_DECKS["hog_cycle"].cards)})
        # The view is the one it was examined with.
        self.state["offer"] = {"folder": folder.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(passed.read_bytes()).hexdigest()[:16],
                               "round": at, "full_view": True, "lead_tower_up": False, "plain_own_hand": False, "exam": text, "passed": True}
        self.send_offer()

    def send_offer(self):
        """Never during a live trial: then the offer waits, and a newer version takes its place."""
        if not self.state.get("offer"):
            return
        if (read(LIVE / "trial.json") or {}).get("state") in ("smoke", "compare"):
            self.tell("實機正在試打別的版本，新版先等", once=f"wait-{self.state['offer']['sha256']}")
            return
        write(LIVE / "candidate.json", self.state.pop("offer"))

    def weakest(self):
        """Tell once what the newest live matches show; a cause has to be made in the simulator before it can be practised."""
        found = read(LIVE / "training.json") or {}
        likely = [w for w in found.get("weaknesses", ()) if w.get("confidence") in ("確定有關", "可能有關") and (w.get("loses") or 0) > 0]
        if likely:
            top = max(likely, key=lambda w: w["loses"])
            self.tell(f"實機最明顯的弱點：{top['name']}，少贏 {100 * top['loses']:.0f} 個百分點（{top['confidence']}，不等於造成）。要先寫出能重現的局面才能練", once=f"weak-{top['id']}-{top['confidence']}")

    def fits(self, item) -> bool:
        when = item.get("when")
        if when == "too_hard":
            last = next((e["file"] for e in reversed(self.state["exams"]) if e.get("file") and "formal" not in e["name"]), None)
            leads = by_lead(read(last)) if last else {}
            n = sum(count for lead, (_, count) in leads.items() if lead >= 1)
            return bool(n) and sum(rate * count for lead, (rate, count) in leads.items() if lead >= 1) / n < .10
        if when == "decks_below_10":
            rates = deck_rates()
            return bool(rates) and max(rates) < .10
        return True

    def pick(self):
        """The first thing on the list that was not done and can be started; otherwise more practice."""
        self.weakest()
        for item in self.items():
            if item["id"] in self.state["done"] or (self.state["review"] and item["kind"] != "report"):
                continue
            if item.get("blocked_by"):
                self.tell(f"跳過「{item['title']}」：{item['blocked_by']}。主訓練照跑", once=f"blocked-{item['id']}")
                continue
            if not self.fits(item):
                continue
            self.state["item"] = {"id": item["id"], "step": 0}
            self.tell(f"開始試「{item['title']}」。過關線：{item['pass_line']}")
            return "item"
        return "train"

    def finish(self, item, result, useful=None):
        """Write down how it ended. Three useless ones in a row stop the small changes."""
        self.state["done"][item["id"]] = result
        self.state["item"] = None
        self.tell(f"「{item['title']}」：{result}")
        if useful is not None:
            self.state["fails"] = 0 if useful else self.state["fails"] + 1
        if self.state["fails"] >= self.config["fails_before_review"] and not self.state["review"]:
            self.state["review"] = True
            self.tell("連續 3 項都沒用：停止加小修改。要重新檢查整個練法，先看失敗紀錄和別人的做法。主訓練照跑")

    def item(self):
        here = self.state["item"]
        if (item := self.listed(here)) is None:
            return "pick"
        if item["kind"] == "levels":
            return self.set_levels(item)
        out = self.home / "items" / item["id"]
        out.mkdir(parents=True, exist_ok=True)
        names = {"out": str(out), "version": self.state["good"]["policy"], "save": self.state["good"]["latest"], "seeds": str(50000)}
        try:
            for index, step in enumerate(item.get("steps", ())[here["step"]:], here["step"]):
                if ended := self.step(item, step, out, names):
                    self.finish(item, ended, useful=False if item["kind"] == "test" else None)
                    return "pick"
                here["step"] = index + 1
                self.save()
            if item["kind"] == "report":
                self.finish(item, f"做完，結果在 {out}")
                return "pick"
            useful, text = self.decide(item, out, names)
        except Halt:
            raise
        except NeedsJudgement as error:
            self.finish(item, f"停下，要人看：{error}")
            return "train"
        if not useful:
            self.finish(item, f"沒過：{text}", useful=False)
            return "pick"
        self.tell(f"「{item['title']}」過了第一關：{text}。接著放進長訓練 {self.config['rounds']} 輪")
        here["text"] = text
        return "trial"

    def step(self, item, step, out, names) -> str | None:
        """One step of an item. Returns text when the item ends here."""
        fill = lambda text: str(text).format(**names)
        good = self.state["good"]
        if step["kind"] == "run":
            for _ in range(3):
                if Path(fill(step["done"])).is_file():
                    return None
                self.beat(step["name"])
                self.run([fill(c) for c in step["cmd"]], out / f"{step['name']}.log")
            if not Path(fill(step["done"])).is_file():
                raise NeedsJudgement(f"{step['name']} 沒有結果，看 {out / step['name']}.log")
        elif step["kind"] == "signal":
            done = lambda: (read(out / f"{step['name']}.json") or {}).get("rounds") == 28
            for attempt in range(3):
                if done():
                    return None
                self.beat(f"量訊號：{step['name']}")
                folder = self.folder(f"{item['id']}-{step['name']}-{int(time.time())}", good["folder"], good["latest"], good["round"])
                self.run([*PYTHON, ROOT / "scripts/chain_run.py", "signal", out / f"{step['name']}.json", 8, "--base", BASE, "--anchor", BASE, "--resume", *MATCH, *LEARN,
                          *LEAGUE, "--critic-warmup", 0, "--snapshot-every", 0, "--differs", LEVELS, "--iterations", 36, "--out", folder],
                         out / f"{step['name']}.log", profile=step["profile"])
            if not done():
                raise NeedsJudgement(f"訊號量不完，看 {out / step['name']}.log")
        elif step["kind"] == "seeker":
            target = Path(names["version"])
            (out / "seeker").mkdir(exist_ok=True)
            if why := self.learn(out / "seeker", step["rounds"], mode="seeker", arguments=["--base", target, "--exploit", target, "--resume",
                                 "--opponent-noise", "--league", 0, 0, 0, 0, "--policy-lr", 3e-5, "--kl-initial", 0, "--kl-min", 0, "--critic-warmup", 6]):
                raise NeedsJudgement(why)
            shutil.copy(out / "seeker/policy.pt", out / f"{step['name']}.pt")
        elif step["kind"] == "versus":
            legs = self.versus(out, step, names)
            if (limit := step.get("stop_below_itself")) and legs["itself"]["mean"] <= -limit:
                return f"練到一半比固定版本自己還低：{legs['itself']}"
        else:
            raise NeedsJudgement(f"不認得的步驟 {step['kind']}")
        return None

    def versus(self, out, step, names) -> dict:
        """How much harder the seeker is for the frozen version than each present opponent, in the same battles."""
        report, profile = out / f"{step['name']}.json", self.state["profile"]["train"]  # The levels it was trained at.
        past = out / "past.pt"
        if not past.is_file():
            import torch
            stats = read(Path(self.state["good"]["folder"]) / "past-selves.json", {"stats": {}})["stats"]
            rate = {n: s["win"] / sum(s.values()) for n, s in stats.items() if sum(s.values()) >= 100 and (Path(self.state["good"]["folder"]) / n).is_file()}
            if not rate:
                raise NeedsJudgement("沒有過去版本的勝率")
            load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
            weights = load(Path(self.state["good"]["folder"]) / min(rate, key=rate.get))["model_state_dict"]
            torch.save({**load(names["version"]), "model_state_dict": weights}, out / "past.part")
            os.replace(out / "past.part", past)
        seeker, target = out / f"{step['name'].replace('look', 'train')}.pt", names["version"]
        for _ in range(3):
            if report.is_file():
                break
            self.beat(f"考試 {step['name']}")
            self.run([*PYTHON, ROOT / "scripts/chain_run.py", "versus", "--weights", seeker, "--account", target, "--also", past, BASE, "--opponents", target, *MATCH,
                      "--full-view", target, seeker, past, "--pairs", step["pairs"], "--seed", 22000 + int(step["name"][-1]), "--workers", 6,
                      *(["--differs", LEVELS] if profile != "old" else []), "--out", report], report.with_suffix(".log"), profile=profile)
        if not report.is_file():
            raise NeedsJudgement(f"考試開不起來：{report.with_suffix('.log')}")
        return harder(read(report))

    def decide(self, item, out, names) -> tuple[bool, str]:
        rule = item["decide"]
        if rule == "signal":
            old, new = (read(out / f"{n}.json")["stats"]["adam/all"] for n in ("old", "new"))
            gain, margin = new["rho_round"] - old["rho_round"], 1.96 * math.hypot(old["rho_round_se"], new["rho_round_se"])
            return gain - margin > 0, f"訊號比例 {old['rho_round']:.3f} 變 {new['rho_round']:.3f}，差 {gain:+.3f} ± {margin:.3f}"
        if rule == "versus":
            legs = harder(read(out / "look2.json"))
            worst = min(legs.values(), key=lambda leg: leg["mean"])
            return worst["mean"] >= 5 and worst["mean"] - worst["margin"] > 0, f"比最強的現有對手多贏 {worst['mean']:+.1f} ± {worst['margin']:.1f}"
        if isinstance(rule, list):  # A program that prints one JSON line: {"useful": true or false, "text": "..."}.
            done = subprocess.run([c.format(**names) for c in rule], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600)
            try:
                found = json.loads(done.stdout.strip().splitlines()[-1])
                return bool(found["useful"]), str(found["text"])
            except (ValueError, KeyError, IndexError):
                raise NeedsJudgement(f"判斷程式沒有結果：{done.stderr[-300:]}") from None
        raise NeedsJudgement(f"不認得的判斷 {rule}")

    def listed(self, here):
        """The item that is being tried, or None when somebody took it off the list."""
        item = next((i for i in self.items() if i["id"] == here["id"]), None)
        if item is None:
            self.tell(f"「{here['id']}」已經不在清單裡，不做了")
            self.state["item"] = None
        return item

    def set_levels(self, item):
        rates, profile = deck_rates(), self.state["profile"]
        if not rates:
            self.finish(item, "沒有換牌比較的結果，不換")
            return "train"
        practise = max(rates) >= .15 and profile["train"] == "old"
        profile["exam"] = "live"
        if practise:
            profile["train"] = "live"
        self.finish(item, f"考試改用實機等級，練習{'也改' if practise else '不改'}（兩副牌勝率 {rates[0]:.1%}、{rates[1]:.1%}）。之後的分數不能和以前比")
        return "train"

    def trial(self):
        """Practise with the change in a folder of its own; the main line stays where it was."""
        here, good = self.state["item"], self.state["good"]
        if (item := self.listed(here)) is None:
            return "pick"
        if "folder" not in here:
            here |= {"folder": str(self.folder(f"trial-{item['id']}-{good['round']}", good["folder"], good["latest"], good["round"])),
                     "before": good["policy"], "target": good["round"] + item.get("rounds", self.config["rounds"]), "seed": self.seed(40000)}
            self.save()
        profile, extra = self.changed(item)
        if why := self.learn(here["folder"], here["target"], profile=profile, extra=extra):
            self.finish(item, f"放進長訓練後被停下：{why}", useful=False)
            return "pick"
        return "trial_exam"

    def changed(self, item) -> tuple[str, list]:
        adopt, out = item["adopt"], self.home / "items" / item["id"]
        return adopt.get("train_profile", self.state["profile"]["train"]), self.state["extra"] + [a.format(out=out) for a in adopt.get("extra", ())]

    def trial_exam(self):
        here = self.state["item"]
        if (item := self.listed(here)) is None:
            return "pick"
        new = self.frozen(here["folder"], here["target"])
        found = self.exam(f"trial-{item['id']}-{here['seed']}", new, here["before"], self.config["trial_pairs"], here["seed"])
        text = f"{found['gain']:+.1f} ± {found['margin']:.1f}"
        if found["gain"] - found["margin"] <= 0:
            self.finish(item, f"練了 {self.config['rounds']} 輪沒有變強（{text}），退回原本的存檔和設定", useful=False)
            return "pick"
        self.state["profile"]["train"], self.state["extra"] = self.changed(item)
        self.state["main"] = {"folder": here["folder"], "target": here["target"]}
        self.finish(item, f"留下，比加進去之前 {text}", useful=True)
        return "exam"

    def blocked(self):
        time.sleep(self.poll)
        self.beat("停著等人看，原因在 notices.md；處理好後執行 --retry")
        return "blocked"

    def turn(self):
        """One step of the chain; its end is saved before the next begins."""
        phase = self.state["phase"]
        if (self.home / "PAUSE").exists():
            self.beat("暫停中")
            time.sleep(self.poll)
            return
        self.send_offer()
        try:
            following = {"exam": self.exam_main}.get(phase, getattr(self, phase, None))()
        except Paused:
            return
        except NeedsJudgement as error:
            self.tell(f"要人看：{error}")
            self.state["retry"], following = phase, "blocked"
        self.save(phase=following)


PHASES = {"handover": "等今晚的考試和換牌比較", "train": "主訓練", "exam": "考試", "formal": "正式考試", "pick": "挑下一項", "item": "小測試",
          "trial": "放進長訓練試練", "trial_exam": "試練後考試", "blocked": "停著等人看"}


def harder(report) -> dict:
    """For each present opponent: how many more battles the seeker takes from the frozen version, in percent points."""
    points = {"win": 1., "draw": .5, "loss": 0.}
    legs = [{g["pair"]: points.get(g["result"]) for g in r["per_game"]} for r in report["results"]]
    pairs = [p for p in legs[0] if all(leg.get(p) is not None for leg in legs)]
    if len(pairs) < .99 * len(legs[0]):
        raise NeedsJudgement("壞掉的對局超過 1%")
    found = {}
    for name, leg in zip(("itself", "past", "block-5"), legs[1:]):
        x = [leg[p] - legs[0][p] for p in pairs]  # The scores are the frozen version's, so a lower one is a harder opponent.
        mean = sum(x) / len(x)
        found[name] = {"mean": round(100 * mean, 1), "margin": round(196 * math.sqrt(sum((v - mean) ** 2 for v in x) / (len(x) - 1) / len(x)), 1)}
    return found


def deck_rates():
    report = read(VERIFY / "deck_compare/main.json")
    return report and [r["win_rate"] for r in report["results"][:2]]


def named(script) -> list[int]:
    import psutil
    return [p.info["pid"] for p in psutil.process_iter(["pid", "cmdline"])
            if any(str(part).replace("\\", "/").endswith("/" + script) for part in p.info["cmdline"] or ())]


def running(script) -> bool:
    return bool(named(script))


def stop_script(script):
    for pid in named(script):
        stop_tree(pid)


def stop_tree(pid):
    import psutil
    try:
        parent = psutil.Process(pid)
        family = [*parent.children(recursive=True), parent]
    except psutil.NoSuchProcess:
        return
    for one in family:
        try:
            one.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(family, 30)


def clear_orphans():
    """Steps left by a chain that was closed: they hold the graphics card and nobody reads their result.

    While long.sh lives, the exam and the deck comparison are its own.
    """
    if running("long.sh"):
        return
    for script in ("after_exam.sh", "easier.sh", "go.sh", "go_easier.sh", "run_decks.py", "run_easier.py", "go.py", "scene.py"):
        stop_script(script)
    stop_script("chain_run.py")


def autostart(on, startup=None) -> str:
    """Start the chain when this Windows account signs in: one small file in its own Startup folder, no administrator needed."""
    startup = Path(startup or Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup")
    file = startup / "cr-training-chain.cmd"
    if on:
        file.write_text(f'@echo off\ncd /d "{ROOT}"\nset PYTHONUTF8=1\nstart "training chain" /min cmd /c ""{sys.executable}" -u scripts\\training_chain.py >> runs\\chain\\chain.log 2>&1"\n', encoding="mbcs")
    else:
        file.unlink(missing_ok=True)
    return f"{'on' if file.is_file() else 'off'}: {file}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--retry", action="store_true", help="the cause of a stop is solved: do that step again")
    parser.add_argument("--resume-tests", action="store_true", help="the review is done: try things from the list again")
    parser.add_argument("--autostart", choices=("on", "off"), help="start by itself after signing in to Windows, or no longer")
    args = parser.parse_args()
    if args.autostart:
        print(autostart(args.autostart == "on"))
        return 0
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.status:
        print((CHAIN / "status.md").read_text(encoding="utf-8"))
        return 0
    import msvcrt
    CHAIN.mkdir(parents=True, exist_ok=True)
    lock = open(CHAIN / "lock", "a+")  # noqa: SIM115  Held until this process ends.
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("the chain is already running; put changes in after it has stopped")
        return 1
    chain = Chain()
    if args.retry and chain.state["phase"] == "blocked":
        chain.save(phase=chain.state.pop("retry"), stops=0)
    if args.resume_tests:
        chain.save(review=False, fails=0)
    clear_orphans()
    while True:
        chain.turn()


if __name__ == "__main__":
    raise SystemExit(main())
