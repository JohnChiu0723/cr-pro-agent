"""Run an overnight, offline crforge lookahead/distillation loop.

Rerun with the same --out, --base, --mark, --pairs and --eval-seed to resume completed
stages. --hours is the budget for this invocation. --proposal-temperature can change
on resume and applies to new collections. So can --live-delay and --live-levels: they
apply to new collections and to eval-best, which decides; eval-base then stays at level 11
without delay, so it continues the earlier rounds' series. --match-pairs,
--gauntlet-pairs and --opponent-mix can change on resume too. Use one supervisor per OUT; incomplete
attempts are kept under each round for diagnostics, not for training.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import SubprocessError
from threading import Event
from time import monotonic, sleep

if __package__:
    from .train_overnight import EVAL_SHARDS, MAX_FAILURES, ROOT, run_watched, say
else:
    from train_overnight import EVAL_SHARDS, MAX_FAILURES, ROOT, run_watched, say


STAGE_LIMITS = {"bootstrap": 7200, "collect": 7200, "distill": 7200,
                "fit-value": 3600, "eval-best": 2400, "eval-base": 2400}
STAGE_ESTIMATES = {"distill": 60, "fit-value": 60, "eval-best": 120, "eval-base": 120}
PAUSE_FILE = "pause"  # Create this file in --out to stop cleanly before the next stage.
COLLECT_GRACE = 20  # Collector's timed stop plus watchdog polling/exit overhead.
MIN_COLLECTION = 60
ARENA_WORKERS, ARENA_ENVS = 6, 48  # Fastest of 4x48, 6x48 and 10x24 on the RTX 4070.
MATCH_GRACE = 180  # Arena workers leaving by themselves after its time is up.
# Evaluation plays its games in blocks and waits for each block's last game, so
# play a whole shard at once: no stragglers in between, and larger GPU batches.
EVAL_ENVS = 128
ACCEPT_WIN_RATE = .52  # About one standard error above even at 400 games.


class StageError(RuntimeError):
    pass


class Pause(Exception):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, write):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_json(path, data):
    content = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda handle: handle.write(content))


def atomic_copy(source, destination):
    with source.open("rb") as handle:
        atomic_write(destination, lambda target: shutil.copyfileobj(handle, target))


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.deadline = monotonic() + args.hours * 3600
        self.state_path = self.out / "state.json"
        config = {"base": str(args.base.resolve()), "mark": args.mark, "pairs": args.pairs,
                  "eval_seed": args.eval_seed}
        base = self.round_path(0) / "policy.pt"
        if self.state_path.is_file():
            self.state = read_json(self.state_path)
            if self.state["version"] != 1 or self.state["config"] != config:
                raise ValueError("resume requires the same --base, --mark, --pairs and --eval-seed")
            # A fresh invocation permits retries after the previous one hit its failure cap.
            if self.state["failures"] >= MAX_FAILURES:
                self.state["failures"] = 0
                self.save()
        else:
            base.parent.mkdir(exist_ok=True)
            atomic_copy(args.base, base)
            self.state = {"version": 1, "config": config, "round": 0, "stage": "bootstrap",
                          "best_round": 0, "value_round": None, "failures": 0, "timings": {}}
            self.save()
        # state.json is authoritative. A crash between committing state and publishing
        # these aliases is repaired from immutable round artifacts, never from an alias.
        self.publish("best")
        if self.state["value_round"] is not None:
            self.publish("value")

    def save(self):
        atomic_json(self.state_path, self.state)

    def round_path(self, number):
        return self.out / f"round-{number}"

    def publish(self, kind):
        filename = "policy.pt" if kind == "best" else "value.pt"
        atomic_copy(self.round_path(self.state[f"{kind}_round"]) / filename, self.out / f"{kind}.pt")

    def attempt(self, round_dir, stage):
        round_dir.mkdir(exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=f".{stage}-", dir=round_dir))

    def remaining(self):
        return self.deadline - monotonic()

    def watched(self, stage, module, log, *flags, cancel=None, limit=None):
        remaining = self.remaining()
        if remaining <= 0:
            raise Pause("time is up")
        command = [sys.executable, "-u", "-m", f"training.crforge_rl.{module}", *map(str, flags)]
        options = {} if cancel is None else {"cancel": cancel}
        return run_watched(command, log, silence=900, limit=min(remaining, limit or STAGE_LIMITS[stage]), **options)

    def reserve(self, *stages):
        timings = self.state["timings"]
        return sum(max(10, timings[stage] * 1.2) if stage in timings else STAGE_ESTIMATES[stage]
                   for stage in stages)

    def collect(self, round_dir, stage, weights, number):
        target = round_dir / "data"
        if target.is_dir():
            result = read_json(target / "supervisor-collection.json")
            return result, True

        args = self.args
        cap = self.remaining() - COLLECT_GRACE
        flags = ["--envs", args.envs, "--workers", args.workers, "--seed", number, *args.conditions.flags]
        if stage == "bootstrap":
            duration = args.value_minutes * 60
            if cap - self.reserve("fit-value") < duration:
                raise Pause(f"insufficient time for bootstrap ({duration:.0f}s requested)")
            quota = 0
            flags += ["--branch-prob", 0]
        else:
            duration = min(cap - self.reserve("distill", "fit-value", "eval-best", "eval-base"),
                           STAGE_LIMITS[stage] - COLLECT_GRACE)
            if duration < MIN_COLLECTION:
                raise Pause(f"insufficient time for collection ({duration:.0f}s available)")
            quota = args.states_per_round
            seconds_per_state = self.state.get("seconds_per_state")
            if seconds_per_state:
                quota = min(quota, int(duration / (1.15 * seconds_per_state)))
            if quota < 1:
                raise Pause("insufficient time for even one estimated state")
            flags += ["--states", quota, "--options", args.options, "--repeats", args.repeats,
                      "--horizon", args.horizon, "--marks", args.mark,
                      "--proposal-temperature", args.proposal_temperature,
                      "--branch-batch", args.branch_batch]
            if args.opponent_mix:
                flags += ["--opponent-mix", *args.opponent_mix, "--past-weights", *self.earlier_versions()]

        attempt = self.attempt(round_dir, stage)
        staging = attempt / "data"
        staging.mkdir()
        log = attempt / "child.log"
        start = monotonic()
        code = self.watched(stage, "lookahead", log, "--out", staging, "--weights", weights,
                            "--minutes", duration / 60, *flags)
        if code or not any(staging.glob("worker-*.pt")):
            raise StageError(f"code={code} or no collected shards; log={log}")
        states = 0
        if quota:
            progress = re.findall(r"^(\d+)/\d+ states\b", log.read_text(encoding="utf-8", errors="replace"),
                                  flags=re.MULTILINE)
            if not progress or not 1 <= (states := int(progress[-1])) <= quota:
                raise StageError(f"no usable state count for quota={quota}; log={log}")
        result = {"seconds": monotonic() - start, "quota": quota, "states": states,
                  "shards": sum(1 for _ in staging.glob("worker-*.pt"))}
        atomic_json(staging / "supervisor-collection.json", result)
        os.replace(staging, target)
        return result, False

    def earlier_versions(self):
        """The base and every accepted round before the current best."""
        best = self.state["best_round"]
        return [self.round_path(k) / "policy.pt" for k in range(best or 1) if k == 0 or self.accepted(k)]

    def train(self, round_dir, stage, module, filename, *flags):
        target = round_dir / filename
        if target.is_file():
            return True
        attempt = self.attempt(round_dir, stage)
        output, log = attempt / filename, attempt / "child.log"
        code = self.watched(stage, module, log, "--out", output, *flags)
        if code or not output.is_file() or not output.stat().st_size:
            raise StageError(f"code={code} or no checkpoint; log={log}")
        if stage == "distill":
            metrics = output.with_suffix(".metrics.json")
            if not metrics.is_file() or not metrics.stat().st_size:
                raise StageError(f"code={code} but no policy metrics; log={log}")
            os.replace(metrics, target.with_suffix(".metrics.json"))
        # The checkpoint is the commit marker: publish it after the companions.
        os.replace(output, target)
        return False

    def arena(self, round_dir, stage, candidate, target, *flags):
        """Run one arena job under the live conditions and publish its report as ``target``."""
        args = self.args
        minutes = min(args.match_minutes, (self.remaining() - MATCH_GRACE) / 60)
        if minutes <= 0:
            raise Pause("too little time left for a match")
        attempt = self.attempt(round_dir, stage)
        path = attempt / "arena.json"
        code = self.watched(stage, "arena", attempt / "arena.log", *flags, "--weights", candidate, "--out", path,
                            "--workers", ARENA_WORKERS, "--envs", ARENA_ENVS, "--minutes", minutes,
                            *args.conditions.flags, limit=minutes * 60 + MATCH_GRACE)
        if code or not path.is_file():
            raise StageError(f"code={code} or missing arena report; logs={attempt}")
        report = read_json(path)
        if report["results"][0].get("unfinished") and minutes < args.match_minutes:
            raise Pause("time is up before the match was decided")
        os.replace(path, target)
        return report

    def gauntlet(self, round_dir, stage, number, candidate):
        """Play the fixed opponents; the result informs and never decides."""
        from training.crforge_rl.arena import compare

        target = self.out / f"gauntlet-{number}.json"
        recovered = target.is_file()
        try:
            report = read_json(target) if recovered else self.arena(
                round_dir, stage, candidate, target, "--gauntlet", self.round_path(0) / "policy.pt",
                "--pairs", self.args.gauntlet_pairs, "--seed", self.args.eval_seed)
        except StageError as exc:
            if self.remaining() <= MATCH_GRACE:
                raise Pause("time is up before the gauntlet was finished") from None
            return f"gauntlet skipped: {exc}", False
        details = f"gauntlet mean_score={report['mean_score']:.1%}"
        # The version that was best when this round was judged.
        rival = next((k for k in range(number - 1, 0, -1) if self.accepted(k)), 0)
        earlier = self.out / f"gauntlet-{rival}.json"
        if earlier.is_file():
            try:
                change = compare(report, read_json(earlier))
            except ValueError as exc:
                return f"{details} not comparable with round {rival}: {exc}", recovered
            details += f" versus_round_{rival}={change['difference']:+.1%}+-{change['margin_95']:.1%}"
        return details, recovered

    def accepted(self, number):
        path = self.out / f"eval-best-{number}.json"
        return path.is_file() and read_json(path)["results"][0]["accepted"]

    def evaluate(self, round_dir, stage, number, candidate, baseline):
        target = self.out / f"{stage}-{number}.json"
        if target.is_file():
            return read_json(target)["results"][0], True

        from training.crforge_rl.evaluate import EVAL_SEED_START, EVAL_SEED_STOP, _summarize

        args = self.args
        # Only the deciding match follows the live conditions.
        total, conditions = ((args.pairs, args.conditions.flags) if stage == "eval-best"
                             else (args.base_pairs or args.pairs, []))
        seed = args.eval_seed + (number - 1) * 2 * EVAL_SHARDS
        if stage == "eval-base":
            seed += EVAL_SHARDS
        if seed + EVAL_SHARDS > EVAL_SEED_STOP - EVAL_SEED_START:
            raise StageError("evaluation seed namespace exhausted")
        if stage == "eval-best" and args.match_pairs:
            report = self.arena(round_dir, stage, candidate, target, "--versus", baseline, "--sequential",
                                "--pairs", args.match_pairs, "--seed", seed)
            return report["results"][0], False
        attempt = self.attempt(round_dir, stage)
        quota, extra = divmod(total, EVAL_SHARDS)
        shards = [(attempt / f"shard-{i}.json", seed + i, quota + (i < extra))
                  for i in range(EVAL_SHARDS)]
        cancel = Event()

        def play(shard):
            path, shard_seed, pairs = shard
            return self.watched(stage, "evaluate", path.with_suffix(".log"),
                                "--weights", candidate, "--baseline", baseline, "--out", path,
                                "--opponent", "random", "--pairs", pairs, "--seed", shard_seed,
                                "--temperature", 1, "--condition", "clean",
                                "--workers", 1, "--envs", min(2 * pairs, EVAL_ENVS), *conditions, cancel=cancel)

        with ThreadPoolExecutor(EVAL_SHARDS) as pool:
            try:
                codes = list(pool.map(play, shards))
            except KeyboardInterrupt:
                cancel.set()
                raise
        if any(codes) or not all(path.is_file() for path, _, _ in shards):
            raise StageError(f"codes={codes} or missing evaluation reports; logs={attempt}")
        rows, report, offset = [], None, 0
        for path, _, pairs in shards:
            data = read_json(path)
            report = report or data
            games = data["results"][0]["per_game"]
            if (sorted(game["game"] for game in games) != list(range(1, 2 * pairs + 1))
                    or sorted(game["pair"] for game in games) != [i // 2 + 1 for i in range(2 * pairs)]):
                raise StageError(f"incomplete mirrored pairs: {path}")
            rows.extend(game | {"game": game["game"] + 2 * offset, "pair": game["pair"] + offset}
                        for game in games)
            offset += pairs
        result = report["results"][0] | _summarize(rows, seed)
        if result["win_rate"] is None:
            raise StageError(f"no valid games; logs={attempt}")
        if stage == "eval-best":
            result["accepted"] = result["win_rate"] >= ACCEPT_WIN_RATE
        atomic_json(target, report | {
            "pairs_per_cell": total, "seed_offset": seed, "results": [result],
            "shards": [{"seed_offset": s, "pairs": n} for _, s, n in shards],
        })
        return result, False

    def step(self, number, stage):
        """Run or recover exactly one stage; return the next committed state and its log data."""
        round_dir = self.round_path(number)
        best = self.round_path(self.state["best_round"]) / "policy.pt"
        candidate = round_dir / "policy.pt"
        if stage in ("bootstrap", "collect"):
            result, recovered = self.collect(round_dir, stage, best, number)
            change = {"stage": "fit-value" if number == 0 else "distill"}
            if result["states"] and result["seconds"] > 0:
                change["seconds_per_state"] = result["seconds"] / result["states"]
            return change, recovered, (f"states={result['states']}/{result['quota']} "
                                       f"shards={result['shards']} collected_s={result['seconds']:.1f}")
        if stage == "distill":
            dirs = [self.round_path(i) / "data" for i in range(1, number + 1)]
            base = self.round_path(0) / "policy.pt"
            recovered = self.train(round_dir, stage, "adapter", "policy.pt", "--weights", base,
                                   "--data", *dirs, "--value", self.round_path(number - 1) / "value.pt",
                                   "--mark", self.args.mark, "--seed", number)
            return {"stage": "fit-value"}, recovered, f"data_rounds={len(dirs)} best_round={self.state['best_round']}"
        if stage == "fit-value":
            dirs = [self.round_path(i) / "data" for i in range(number + 1)]
            recovered = self.train(round_dir, stage, "value", "value.pt", "--data", *dirs)
            change = {"stage": "eval-best", "value_round": number}
            if number == 0:
                change.update(round=1, stage="collect")
            return change, recovered, f"data_rounds={len(dirs)}"
        if stage == "eval-base" and self.args.gauntlet_pairs:
            details, recovered = self.gauntlet(round_dir, stage, number, candidate)
            return {"round": number + 1, "stage": "collect"}, recovered, details
        if stage in ("eval-best", "eval-base"):
            baseline = best if stage == "eval-best" else self.round_path(0) / "policy.pt"
            result, recovered = self.evaluate(round_dir, stage, number, candidate, baseline)
            details = (f"pairs={result['games'] // 2} wins={result['wins']}/{result['valid_games']} "
                       f"win_rate={result['win_rate']:.1%}")
            if stage == "eval-best":
                change = {"stage": "eval-base"}
                if result["accepted"]:
                    change["best_round"] = number
                return change, recovered, details + f" accepted={int(result['accepted'])}"
            return {"round": number + 1, "stage": "collect"}, recovered, details
        raise ValueError(f"unknown saved stage: {stage}")

    def run(self):
        while self.remaining() > 0:
            number, stage = self.state["round"], self.state["stage"]
            # Stages are resumable, so the gap between two of them is the safe place to hand over the GPU.
            if (self.out / PAUSE_FILE).exists():
                say(self.out, f"round={number} stage={stage} paused remaining_s={self.remaining():.1f}: "
                              f"delete {PAUSE_FILE} and rerun the same command to continue")
                return 0
            label = f"round={number} stage={stage}"
            started = monotonic()
            try:
                change, recovered, details = self.step(number, stage)
            except Pause as exc:
                say(self.out, f"{label} paused remaining_s={max(0, self.remaining()):.1f}: {exc}")
                return 0
            except KeyboardInterrupt:
                say(self.out, f"{label} interrupted elapsed_s={monotonic() - started:.1f}")
                return 130
            except (StageError, OSError, SubprocessError, ValueError, KeyError, IndexError) as exc:
                if self.remaining() <= 0:
                    say(self.out, f"{label} time is up elapsed_s={monotonic() - started:.1f}: {exc}")
                    return 0
                self.state["failures"] += 1
                self.save()
                failures = self.state["failures"]
                say(self.out, f"{label} failure={failures}/{MAX_FAILURES} "
                              f"elapsed_s={monotonic() - started:.1f}: {exc}")
                if failures >= MAX_FAILURES:
                    return 1
                sleep(max(0, min(10, self.remaining())))
                continue

            elapsed = monotonic() - started
            if not recovered and elapsed > 0:
                self.state["timings"][stage] = elapsed
            self.state.update(change, failures=0)
            self.save()
            say(self.out, f"{label} completed elapsed_s={elapsed:.1f} recovered={int(recovered)} {details}")
            for kind in ("best", "value"):
                if f"{kind}_round" in change:
                    self.publish(kind)
        say(self.out, f"round={self.state['round']} stage={self.state['stage']} time is up remaining_s=0")
        return 0


def main(argv=None):
    # Direct script invocation puts scripts/ on sys.path rather than the checkout.
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from training.crforge_rl.live_conditions import Conditions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--value-minutes", type=float, default=10)
    parser.add_argument("--proposal-temperature", type=float, default=2.0,
                        help="proposal sampling temperature for collection (default: %(default)s)")
    for name, default in (("states-per-round", 4000), ("options", 8), ("repeats", 1),
                          ("horizon", 60), ("mark", 60), ("envs", 24), ("workers", 10),
                          ("branch-batch", 8), ("pairs", 200), ("eval-seed", 1)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--base-pairs", type=int, help="pairs for eval-base (default: as --pairs)")
    parser.add_argument("--match-pairs", type=int, default=0,
                        help="decide eval-best with a sequential match of at most this many pairs, which stops "
                             "as soon as the result is clear, e.g. 1200 (default: 0, always --pairs)")
    parser.add_argument("--gauntlet-pairs", type=int, default=0,
                        help="in place of eval-base, play this many pairs against each fixed opponent, e.g. 60")
    parser.add_argument("--match-minutes", type=float, default=60,
                        help="time limit of a sequential match or a gauntlet (default: 60)")
    parser.add_argument("--opponent-mix", nargs="*", default=[], metavar="STYLE=WEIGHT",
                        help="opponents in new collections, e.g. self=5 past=2 rush=1 turtle=1 saver=1 "
                             "(default: self-play only); past means earlier accepted rounds")
    Conditions.add_arguments(parser)
    args = parser.parse_args(argv)
    args.conditions = Conditions.from_args(parser, args)
    if not all(math.isfinite(v) and v > 0 for v in (args.hours, args.value_minutes)):
        parser.error("--hours and --value-minutes must be positive and finite")
    if not math.isfinite(args.proposal_temperature) or args.proposal_temperature <= 0:
        parser.error("--proposal-temperature must be positive and finite")
    if args.value_minutes * 60 + COLLECT_GRACE > STAGE_LIMITS["bootstrap"]:
        parser.error("--value-minutes exceeds the bootstrap watchdog limit")
    if min(args.states_per_round, args.repeats, args.envs, args.workers, args.branch_batch) < 1 or args.options < 2:
        parser.error("counts must be positive and --options at least 2")
    if not 1 <= args.mark <= args.horizon:
        parser.error("--mark must be in [1, horizon]")
    if args.pairs < EVAL_SHARDS or not 0 <= args.eval_seed <= 2**30 - 2 * EVAL_SHARDS:
        parser.error(f"require at least {EVAL_SHARDS} pairs and seed offsets within [0, 2**30)")
    if args.opponent_mix:
        from training.crforge_rl.styles import parse_mix  # Imports torch.

        try:
            parse_mix(args.opponent_mix)
        except ValueError as exc:
            parser.error(str(exc))
    if not all(0 <= v <= 10_000 for v in (args.match_pairs, args.gauntlet_pairs)):
        parser.error("--match-pairs and --gauntlet-pairs must be between 0 and 10000")
    if not (math.isfinite(args.match_minutes) and args.match_minutes > 0):
        parser.error("--match-minutes must be positive and finite")
    if args.base_pairs is not None and args.base_pairs < EVAL_SHARDS:
        parser.error(f"--base-pairs must be at least {EVAL_SHARDS}")
    out, base = args.out.resolve(), args.base.resolve()
    if not base.is_file() and not (out / "state.json").is_file():
        parser.error("--base must be a local file when starting a new run")
    if base.is_relative_to(out):
        parts = base.relative_to(out).parts
        if parts and (parts[0].startswith("round-") or parts[0] in {
            "best.pt", "best.pt.tmp", "value.pt", "value.pt.tmp", "state.json", "state.json.tmp",
            "supervisor.log",
        }):
            parser.error("--base cannot be a managed output of this run")
    if out.is_relative_to(ROOT / "models"):
        parser.error("--out must not be in the models directory")
    try:
        return Supervisor(args).run()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        print(f"train_lookahead: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
