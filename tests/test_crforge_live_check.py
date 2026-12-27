"""A run that differs from the live matches starts only with a written reason."""

import json

import pytest

from training.crforge_rl import live_check
from training.crforge_rl.live_conditions import Conditions

LIVE = {"noise": "measured", "conditions": Conditions(True, 1., (.22, .77, .01), .7), "full_view": True, "see_levels": False,
        "focus": "hog", "at_our_levels": .75}


def start(tmp_path, reasons=(), **changes):
    out = tmp_path / "run" / "live-check.json"
    live_check.require("training", "hog", live_check.settings_of(**LIVE | changes), reasons, out)
    return json.loads(out.read_text(encoding="utf-8"))["items"]


def test_the_retraining_setup_passes_and_leaves_its_table(tmp_path):
    rows = start(tmp_path)
    assert [row["item"] for row in rows if not row["same"]] == ["own cards unread", "battles at our levels"]  # standing reasons
    assert all(row["same"] or row["reason"] for row in rows)


@pytest.mark.parametrize("changes", [
    {"noise": False}, {"noise": True}, {"noise": "default"}, {"at_our_levels": .6}, {"full_view": False}, {"see_levels": True},
    {"conditions": Conditions()}, {"conditions": Conditions(True, 1., (.02, .67, .31), .7)}, {"conditions": Conditions(True, .5, (.22, .77, .01), .7)},
])
def test_a_difference_without_a_reason_stops_the_run(tmp_path, changes):
    with pytest.raises(SystemExit, match="not started"):
        start(tmp_path, **changes)
    assert not (tmp_path / "run").exists()


def test_reasons_are_kept_and_must_name_an_item(tmp_path):
    rows = start(tmp_path, ["spells and units in view=block-4 never learned with them"], full_view=False)
    assert {row["item"]: row["reason"] for row in rows}["spells and units in view"] == "block-4 never learned with them"
    for bad in ("anything=because", "spells and units in view=", "spells and units in view"):
        with pytest.raises(ValueError):
            start(tmp_path, [bad], full_view=False)


def test_new_card_levels_in_the_account_are_noticed(tmp_path, monkeypatch):
    measured = json.loads(live_check.MEASURED.read_text(encoding="utf-8"))
    measured["decks"]["hog"]["levels"][0] += 1
    changed = tmp_path / "measured.json"
    changed.write_text(json.dumps(measured), encoding="utf-8")
    monkeypatch.setattr(live_check, "MEASURED", changed)
    with pytest.raises(SystemExit):
        start(tmp_path)


def test_other_decks_have_no_measurements_yet(tmp_path, capsys):
    live_check.require("training", "account", {}, (), tmp_path / "x.json")
    assert "nothing compared" in capsys.readouterr().out and not (tmp_path / "x.json").exists()
