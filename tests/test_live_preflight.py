"""實機設定和模型練的時候不同又沒寫理由，就不開打。"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_preflight  # noqa: E402

DECK = "hog_rider,skeletons,cannon,zap,fireball,electro_spirit,musketeer,valkyrie"


@pytest.fixture
def weights(tmp_path):
    folder = tmp_path / "ppo"
    folder.mkdir()
    (folder / "live-check.json").write_text(json.dumps({"deck": "hog", "items": [
        {"item": "spells and units in view", "this_run": True}, {"item": "tower levels in view", "this_run": False}]}), encoding="utf-8")
    return folder / "block-6.pt"


def test_same_settings_start_and_leave_their_table(weights, tmp_path):
    assert live_preflight.problem(weights, tmp_path / "out", full_view=True, deck=DECK) is None
    assert len(json.loads((tmp_path / "out" / "live-check.json").read_text(encoding="utf-8"))["items"]) == 3


@pytest.mark.parametrize("settings", [{"full_view": False}, {"deck": None}, {"deck": DECK.replace("zap", "arrows")}])
def test_a_difference_stops_the_run_until_a_reason_is_written(weights, tmp_path, settings):
    settings = {"full_view": True, "deck": DECK} | settings
    assert live_preflight.problem(weights, tmp_path / "out", **settings)
    assert not (tmp_path / "out").exists()
    item = "deck" if "zap" not in (settings["deck"] or "") else "spells and units in view"
    assert live_preflight.problem(weights, tmp_path / "out", **settings, reasons=[f"{item}=測試"]) is None


def test_a_stray_view_file_and_an_unknown_model_are_noticed(weights, tmp_path):
    weights.with_name("view.json").write_text("{}", encoding="utf-8")
    assert "塔的等級" in live_preflight.problem(weights, tmp_path / "out", full_view=True, deck=DECK)
    assert "live-check.json" in live_preflight.problem(tmp_path / "other.pt", tmp_path / "out", full_view=True, deck=DECK)
