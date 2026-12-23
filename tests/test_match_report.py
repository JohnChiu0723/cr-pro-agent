import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import match_report  # noqa: E402


def _frame(t, *, ratio=1.0, units=(), elixir=5):
    return {"screen": "battle", "elapsed_s": t, "own_elixir": elixir, "own_deck": ["knight"],
            "units": [dict(zip(("name", "side", "x", "y"), u)) for u in units],
            "towers": {"ally_left": {"hp_ratio": ratio}, "ally_right": {"hp_ratio": None}}}


def _write(folder, frames, outcome="defeat", plays=(), finished=True):
    folder.mkdir(parents=True)
    rows = [{"kind": "play", "t": t} for t in plays]
    if finished:
        rows.append({"kind": "match", "outcome": outcome})
    (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    (folder / "decision.jsonl").write_text("\n".join(map(json.dumps, frames)), encoding="utf-8")
    return folder


def test_damage_names_nearby_enemies_even_if_they_just_died():
    goblin = ("goblins", "enemy", 4, 8)
    events = match_report.tower_damage([
        _frame(0, units=[goblin]), _frame(1, ratio=0.9), _frame(9, ratio=0.5), _frame(10, ratio=0),
    ])
    assert [e["near"] for e in events] == [["goblins"], [], []]
    assert events[-1]["left"] == 0


def test_small_flicker_is_not_damage_but_slow_drain_is():
    ratios = [1.0, 0.98, 1.0, 0.98, 0.96]
    events = match_report.tower_damage([_frame(t, ratio=r) for t, r in enumerate(ratios)])
    assert [e["drop"] for e in events] == [0.04]


def test_response_time_counts_each_crossing_once():
    enemy = ("knight", "enemy", 9, 12)
    frames = [_frame(t, units=[enemy] if 2 <= t <= 4 or t >= 10 else ()) for t in range(14)]
    assert match_report.response_times(frames, [5, 11]) == [3, 1]


def test_report_counts_and_clues(tmp_path):
    stranger = ("valkyrie", "ally", 5, 5)
    lost = _write(tmp_path / "a", [_frame(t, ratio=1 - t / 10, units=[stranger], elixir=10)
                                   for t in range(6)])
    won = _write(tmp_path / "b", [_frame(0), _frame(1)], "victory")
    unread = _write(tmp_path / "c", [_frame(0), _frame(1)], None)
    unfinished = _write(tmp_path / "d", [_frame(0), _frame(1)], finished=False)
    report = match_report.build_report([lost, won, unread, unfinished])
    assert (report["matches"], report["wins"], report["losses"], report["unknown"]) == (3, 1, 1, 1)
    assert report["win_rate"] == 0.5
    clues = "；".join(report["per_match"][0]["clues"])
    assert "看不到是誰打的" in clues and "不在牌組裡" in clues and "聖水是滿的" in clues
    assert report["per_match"][1]["clues"] == []
