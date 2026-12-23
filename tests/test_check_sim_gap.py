"""落差檢查的實戰量測：用已知答案的假紀錄核對。"""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_sim_gap as gap  # noqa: E402

FRAME = .05


def _row(t, *, hand="giant", play=False, units=()):
    return {
        "screen": "battle", "elapsed_s_exact": t, "own_elixir": .7 + .9 * min(9, int(t / 2.8 + 1e-9)), "phase": 1,
        "hand": [{"name": hand}], "own_deck": [], "driver_called": play, "units": list(units),
        "engine": {"action": "play" if play else "wait", "slot": 0 if play else None,
                   "target": [3.5, 8.] if play else None},
    }


def _unit(track, y):
    return {"side": "ally", "name": "giant", "track_id": track, "x": 3.5, "y": y}


def _write(folder, rows):
    folder.mkdir()
    (folder / "decision.jsonl").write_text("\n".join(map(json.dumps, rows)) + '\n{"screen": "bat', encoding="utf-8")


def test_known_match_is_recovered(tmp_path):
    rows = []
    for i in range(400):
        t = i * FRAME
        # 10 秒決定出牌，10.3 秒離手，11.4 秒看見，之後每秒走 1 格；第 300 格漏一次
        seen = t >= 11.4 - 1e-9 and i != 300
        rows.append(_row(t, play=i == 200, hand="giant" if t < 10.3 - 1e-9 else "knight",
                         units=[_unit(7, 8 + t - 11.4)] if seen else ()))
    _write(tmp_path / "a", rows)
    (tmp_path / "empty").mkdir()
    live = gap.measure_live([tmp_path / "a", tmp_path / "empty"])
    assert live["matches"] == ["a"]
    assert live["reaction_s"]["p50"] == pytest.approx(.3)
    assert live["deploy_s"]["p50"] == pytest.approx(1.4)
    assert live["elixir_per_s"]["1"]["p50"] == pytest.approx(1 / 2.8, abs=.01)
    assert live["elixir_reading_step"]["p50"] == pytest.approx(.9)
    assert live["position_jitter_tiles"]["p50"] == pytest.approx(0, abs=1e-6)
    assert live["unit_dropout"]["share"] == pytest.approx(1 / live["unit_dropout"]["n"])
    walks = live["walk_tiles_per_s"].get("giant")
    assert walks and walks["p75"] == pytest.approx(1., abs=1e-3)


def test_a_unit_already_at_the_target_is_not_a_new_one(tmp_path):
    rows = [_row(i * FRAME, play=i == 20, units=[_unit(1 if i < 25 else 2, 8.)]) for i in range(80)]
    _write(tmp_path / "a", rows)
    assert gap.measure_live([tmp_path / "a"])["deploy_s"] is None
