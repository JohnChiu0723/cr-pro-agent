import importlib.util
import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_live_match.py"
SPEC = importlib.util.spec_from_file_location("analyze_live_match", SCRIPT)
analyzer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyzer)


def write_match(folder, metrics, decisions):
    folder.mkdir()
    (folder / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in metrics), encoding="utf-8"
    )
    (folder / "decision.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in decisions), encoding="utf-8"
    )


def test_analyzes_metrics_and_battle_frames(tmp_path):
    folder = tmp_path / "match"
    metrics = [
        {"kind": "play", "t": 2, "card": "giant", "card_kind": "troop"},
        {"kind": "play", "t": 7, "card": "arrows", "card_kind": "spell"},
        {"kind": "play", "t": 10, "card": "giant", "card_kind": "troop"},
        {"kind": "match", "outcome": "victory"},
    ]
    decisions = [
        {"screen": "battle", "elapsed_s": 1, "own_elixir": 9.8, "units": [{"side": "enemy"}, {"side": "ally"}]},
        {"screen": "battle", "elapsed_s": 2, "own_elixir": 9.8, "units": [{"side": "enemy"}]},
        {"screen": "battle", "elapsed_s": 3.5, "own_elixir": 10, "units": [{"side": "ally"}]},
        {"screen": "battle", "elapsed_s": 4, "own_elixir": 10, "units": [{"side": "enemy"}, {"side": "enemy"}]},
        {"screen": "victory", "elapsed_s": 5, "own_elixir": 10, "units": []},
    ]
    write_match(folder, metrics, decisions)

    summary = analyzer.analyze_match(folder)
    assert summary == {
        "match": str(folder),
        "outcome": "victory",
        "duration_s": 3.0,
        "plays": 3,
        "cards": {"giant": 2, "arrows": 1},
        "spells": 1,
        "max_gap_s": 5.0,
        "wait_full_s": 0.5,
        "enemy_per_frame": 1.0,
        "battle_frames": 4,
        "skipped_lines": {"metrics": 0, "decision": 0},
    }


def test_skips_truncated_final_lines_and_counts_them(tmp_path):
    folder = tmp_path / "partial"
    folder.mkdir()
    (folder / "metrics.jsonl").write_text(
        '{"kind":"play","t":1,"card":"knight","card_kind":"troop"}\n{"kind":',
        encoding="utf-8",
    )
    (folder / "decision.jsonl").write_text(
        '{"screen":"battle","elapsed_s":2,"own_elixir":1,"units":[]}\n{"screen":',
        encoding="utf-8",
    )
    summary = analyzer.analyze_match(folder)
    assert summary["plays"] == 1
    assert summary["duration_s"] == 0.0
    assert summary["skipped_lines"] == {"metrics": 1, "decision": 1}


def test_missing_file_is_reported_and_cli_exits_nonzero(tmp_path):
    folder = tmp_path / "missing"
    folder.mkdir()
    (folder / "metrics.jsonl").write_text("", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(folder)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "decision.jsonl" in result.stderr


def test_single_play_has_no_max_gap_and_unknown_outcome(tmp_path):
    folder = tmp_path / "single"
    write_match(
        folder,
        [{"kind": "play", "t": 4, "card": "fireball", "card_kind": "spell"}],
        [{"screen": "battle", "elapsed_s": 3, "own_elixir": 5, "units": []}],
    )
    summary = analyzer.analyze_match(folder)
    assert summary["plays"] == 1
    assert summary["max_gap_s"] is None
    assert summary["outcome"] == "unknown"


def test_missing_outcome_is_unknown(tmp_path):
    folder = tmp_path / "no-outcome"
    write_match(
        folder,
        [{"kind": "match", "plays": 8}],
        [{"screen": "battle", "elapsed_s": 1, "own_elixir": 0, "units": []}],
    )
    assert analyzer.analyze_match(folder)["outcome"] == "unknown"


def test_total_weights_enemy_average_by_frames():
    base = {"cards": {}, "duration_s": 1.0, "max_gap_s": None, "plays": 0, "spells": 0, "wait_full_s": 0.0,
            "skipped_lines": {"metrics": 0, "decision": 0}}
    total = analyzer._total([{**base, "enemy_per_frame": 1.0, "battle_frames": 1}, {**base, "enemy_per_frame": 3.0, "battle_frames": 3}])
    assert total["enemy_per_frame"] == 2.5
