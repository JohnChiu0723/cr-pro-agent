"""Run crforge PPO in resumable blocks, restart it if it crashes or hangs, and evaluate after each block.

Usage: py -3.12 scripts/train_overnight.py --out runs/crforge/overnight --hours 10
Running the same command again continues from the last checkpoint. Extra trainer options go after "--".
Official weights are never written; everything stays under --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
MAX_FAILURES = 5
EVAL_SHARDS = 4


def say(out: Path, text: str) -> None:
    line = f"{datetime.now():%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    with (out / "supervisor.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run_watched(command: list[str], log: Path, silence: float, limit: float,
                *, cancel: Event | None = None) -> int:
    """Run a command; end its process tree on cancellation, silence, or timeout."""
    if cancel is not None and cancel.is_set():
        return -1
    with log.open("ab") as handle:
        process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL)
        started = changed = time.monotonic()
        size = log.stat().st_size
        try:
            while process.poll() is None:
                if cancel is None:
                    time.sleep(5)
                elif cancel.wait(5):
                    return -1
                now, current = time.monotonic(), log.stat().st_size
                if current != size:
                    size, changed = current, now
                if now - changed > silence or now - started > limit:
                    return -1
            return process.returncode
        finally:
            if process.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
                process.wait(30)


def evaluate(out: Path, iteration: int, args) -> None:
    """Play the fixed evaluation games in parallel shards and merge them into one report."""
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from training.crforge_rl.evaluate import _summarize

    baseline = ["--baseline", str(args.baseline.resolve())] if args.baseline is not None else []
    shards = [out / f"eval-shard-{index}.json" for index in range(EVAL_SHARDS)]
    for path in shards:
        path.unlink(missing_ok=True)

    def play(index: int) -> int:
        return run_watched(
            [sys.executable, "-m", "training.crforge_rl.evaluate", "--weights", str(out / "policy.pt"),
             "--out", str(shards[index]), "--opponent", "random", "--pairs", str(args.pairs // EVAL_SHARDS),
             "--seed", str(args.eval_seed + index), "--temperature", "1", "--condition", "clean",
             "--workers", "1", "--envs", "50", *baseline],
            out / f"eval-shard-{index}.log", silence=900, limit=2400)

    with ThreadPoolExecutor(EVAL_SHARDS) as pool:
        codes = list(pool.map(play, range(EVAL_SHARDS)))
    rows, report = [], None
    for path in shards:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            report = report or data
            offset = len(rows)
            rows += [row | {"game": row["game"] + offset, "pair": row["pair"] + offset} for row in data["results"][0]["per_game"]]
    if report is None:
        say(out, f"evaluation of iteration {iteration} failed codes={codes}")
        return
    result = report["results"][0] | _summarize(rows, args.eval_seed)
    report["results"] = [result]
    target = out / f"eval-random-{iteration}.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    low, high = result["win_rate_paired_bootstrap_95"]
    say(out, f"evaluation of iteration {iteration} codes={codes}: {result['wins']}/{result['valid_games']} "
             f"= {result['win_rate']:.1%} (95% {low:.1%} to {high:.1%})")


def last_iteration(out: Path) -> int:
    path = out / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return json.loads(lines[-1])["iteration"] if lines else -1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "crforge" / "overnight")
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--block", type=int, default=20, help="training iterations between evaluations")
    parser.add_argument("--pairs", type=int, default=100, help="mirrored game pairs per evaluation; 0 for none")
    parser.add_argument("--eval-seed", type=int, default=1, help="fixed, so evaluations share the same games")
    parser.add_argument("--baseline", type=Path, help="B-side policy for evaluation (default: Everlight)")
    parser.add_argument("extra", nargs="*", help="options passed to train_ppo")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.hours * 3600
    failures = 0
    while time.monotonic() < deadline:
        before = last_iteration(out)
        code = run_watched(
            [sys.executable, "-m", "training.crforge_rl.train_ppo", "--resume", "--out", str(out),
             "--iterations", str(args.block), *args.extra],
            out / "train.log", silence=900, limit=max(60.0, deadline - time.monotonic()))
        after = last_iteration(out)
        say(out, f"training block ended code={code} iterations {before} -> {after}")
        if code == 3:
            say(out, "the trainer stopped on drift; not restarting")
            return 3
        if after > before:
            failures = 0
        if code != 0 and time.monotonic() < deadline:
            failures += after <= before
            if failures >= MAX_FAILURES:
                say(out, "stopping: no progress in repeated attempts")
                return 1
            time.sleep(30)
            continue
        if not args.pairs or not (out / "policy.pt").is_file():
            continue
        evaluate(out, after, args)
    say(out, "time is up")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
