#!/usr/bin/env python3
"""Summarize metrics.jsonl and decision.jsonl from live-match folders."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    """Yield valid JSON objects, silently skipping malformed/truncated lines."""
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(row, dict):
                yield row


def _count_bad_lines(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                count += 1
                continue
            if not isinstance(row, dict):
                count += 1
    return count


def analyze_match(folder: str | Path) -> dict[str, Any]:
    folder = Path(folder)
    metrics_path = folder / "metrics.jsonl"
    decision_path = folder / "decision.jsonl"
    missing = [path.name for path in (metrics_path, decision_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{folder}: missing {', '.join(missing)}")

    cards: Counter[str] = Counter()
    play_times: list[float] = []
    play_count = 0
    spells = 0
    outcome: Any = "unknown"
    for row in _rows(metrics_path):
        if row.get("kind") == "play":
            play_count += 1
            card = row.get("card")
            if isinstance(card, str):
                cards[card] += 1
            if row.get("card_kind") == "spell":
                spells += 1
            try:
                play_times.append(float(row["t"]))
            except (KeyError, TypeError, ValueError):
                pass
        elif row.get("kind") == "match" and row.get("outcome") is not None:
            outcome = row["outcome"]

    first_battle: float | None = None
    last_battle: float | None = None
    previous_time: float | None = None
    previous_full = False
    wait_full_s = 0.0
    enemy_total = 0
    battle_frames = 0
    play_times.sort()
    play_index = 0
    for row in _rows(decision_path):
        if row.get("screen") != "battle":
            continue
        try:
            elapsed = float(row["elapsed_s"])
        except (KeyError, TypeError, ValueError):
            continue
        elixir = row.get("own_elixir")
        try:
            full = float(elixir) >= 9.5
        except (TypeError, ValueError):
            full = False

        if first_battle is None:
            first_battle = elapsed
        last_battle = elapsed
        if previous_time is not None:
            gap = elapsed - previous_time
            if 0 <= gap <= 1.0 and full and previous_full:
                while play_index < len(play_times) and play_times[play_index] <= previous_time:
                    play_index += 1
                if play_index >= len(play_times) or play_times[play_index] > elapsed:
                    wait_full_s += gap
        previous_time, previous_full = elapsed, full

        units = row.get("units")
        if isinstance(units, list):
            enemy_total += sum(
                1 for unit in units
                if isinstance(unit, dict) and unit.get("side") == "enemy"
            )
        battle_frames += 1

    gaps = [b - a for a, b in zip(play_times, play_times[1:])]
    return {
        "match": str(folder),
        "outcome": outcome,
        "duration_s": None if first_battle is None else last_battle - first_battle,
        "plays": play_count,
        "cards": dict(sorted(cards.items())),
        "spells": spells,
        "max_gap_s": max(gaps) if gaps else None,
        "wait_full_s": wait_full_s,
        "enemy_per_frame": enemy_total / battle_frames if battle_frames else None,
        "battle_frames": battle_frames,
        "skipped_lines": {
            "metrics": _count_bad_lines(metrics_path),
            "decision": _count_bad_lines(decision_path),
        },
    }


def _total(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    cards: Counter[str] = Counter()
    for summary in summaries:
        cards.update(summary["cards"])
    durations = [s["duration_s"] for s in summaries if s["duration_s"] is not None]
    gaps = [s["max_gap_s"] for s in summaries if s["max_gap_s"] is not None]
    frames = sum(s["battle_frames"] for s in summaries)
    enemies = sum((s["enemy_per_frame"] or 0.0) * s["battle_frames"] for s in summaries)
    return {
        "matches": len(summaries),
        "plays": sum(s["plays"] for s in summaries),
        "cards": dict(sorted(cards.items())),
        "spells": sum(s["spells"] for s in summaries),
        "duration_s": sum(durations) if durations else None,
        "max_gap_s": max(gaps) if gaps else None,
        "wait_full_s": sum(s["wait_full_s"] for s in summaries),
        "battle_frames": frames,
        "enemy_per_frame": enemies / frames if frames else None,
        "skipped_lines": {
            "metrics": sum(s["skipped_lines"]["metrics"] for s in summaries),
            "decision": sum(s["skipped_lines"]["decision"] for s in summaries),
        },
    }


def _format(summary: dict[str, Any]) -> str:
    return (
        f"{summary['match']}: outcome={summary['outcome']} "
        f"duration_s={summary['duration_s']} plays={summary['plays']} "
        f"cards={summary['cards']} spells={summary['spells']} "
        f"max_gap_s={summary['max_gap_s']} wait_full_s={summary['wait_full_s']:.3f} "
        f"enemy_per_frame={summary['enemy_per_frame']} "
        f"skipped_lines={summary['skipped_lines']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--json", dest="json_path", type=Path)
    args = parser.parse_args(argv)

    summaries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for folder in args.folders:
        try:
            summary = analyze_match(folder)
        except (OSError, UnicodeError) as exc:
            errors.append({"match": str(folder), "error": str(exc)})
            print(f"{folder}: ERROR: {exc}", file=sys.stderr)
            continue
        summaries.append(summary)
        print(_format(summary))
    total = _total(summaries)
    total["errors"] = len(errors)
    print(f"TOTAL: {json.dumps(total, ensure_ascii=False, sort_keys=True)}")
    if args.json_path:
        args.json_path.write_text(
            json.dumps({"matches": summaries, "total": total, "errors": errors},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
