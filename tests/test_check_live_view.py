"""用假的一場對戰檢查：殘影、首次看到、閃掉的幀、延遲分布。"""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_live_view import measure  # noqa: E402


def write_match(folder, frames, plays):
    folder.mkdir()
    (folder / "decision.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames) + '{"screen": "bat',
                                           encoding="utf-8")
    (folder / "metrics.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plays), encoding="utf-8")


def frame(index, *units, deck=8):
    return {"screen": "battle", "elapsed_s_exact": 4 + index * .3, "driver_called": False, "own_deck": ["x"] * deck,
            "units": [{"name": name, "side": side, "category": "unit", "track_id": track, "bbox": [box, 0, 1, 1]}
                      for name, side, track, box in units]}


def test_measures_what_the_model_saw(tmp_path):
    # 敵方騎士第 0 到 4 幀真的在動，之後 5 幀只是沿用；巨人第 3 幀出現，第 5 幀閃掉。
    frames = []
    for i in range(20):
        units = []
        if i < 10:
            units.append(("knight", "enemy", 1, min(i, 4)))
        if i in (1, 2):
            units.append(("giant", "ally", None, 100))  # 剛放下，程式先補的，不算殘影
        if i >= 3 and i != 5:
            units.append(("giant", "ally", 2, 100 + i))
        frames.append(frame(i, *units, deck=0 if i < 2 else 8))
    play = {"kind": "play", "card": "giant", "card_kind": "troop", "t": 4.05, "react_ms": 280, "touch_ms": 180}
    write_match(tmp_path / "match001", frames, [play, play | {"card": "arrows", "card_kind": "spell"}])
    write_match(tmp_path / "match002", frames, [])  # 沒有真的開打

    report = measure([tmp_path / "match001", tmp_path / "match002", tmp_path / "missing"])
    assert report["matches"] == 1
    assert report["ghost_share"] == {"ally": 0, "enemy": .5}
    assert report["assumed_share"] == {"ally": pytest.approx(2 / 18), "enemy": 0}
    assert report["deck_known_at_s"] == [pytest.approx(4.6)]
    assert report["play_latency_s"]["mean"] == pytest.approx(.46) and report["delay_mix"] == [0, 1]
    assert report["decision_interval_s"]["mean"] == pytest.approx(.3)
    giant = report["own_cards"]["giant"]
    assert (giant["played"], giant["never_seen"]) == (1, 0) and "arrows" not in report["own_cards"]
    assert giant["first_seen_median_s"] == pytest.approx(.25)
    assert giant["missing_share"] == pytest.approx(1 / 19)


def test_refuses_folders_without_a_match(tmp_path):
    with pytest.raises(SystemExit):
        measure([tmp_path])
