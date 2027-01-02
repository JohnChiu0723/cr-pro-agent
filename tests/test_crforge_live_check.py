"""A run that differs from the live matches starts only with a written reason."""

import json

import pytest

from training.crforge_rl import live_check
from training.crforge_rl.live_conditions import Conditions

LIVE = {"noise": "measured", "conditions": Conditions(True, 1., (.22, .77, .01), .7), "full_view": True, "see_levels": False,
        "focus": "hog", "at_our_levels": .75}


@pytest.fixture(autouse=True)
def account_as_trained(tmp_path_factory, monkeypatch):
    """The account's levels move on; these tests are about everything else."""
    measured = json.loads(live_check.MEASURED.read_text(encoding="utf-8"))
    deck = live_check.FOCUS_DECKS["hog"]
    measured["decks"]["hog"] |= {"levels": list(deck.levels), "tower": deck.tower, "king": deck.king}
    copy = tmp_path_factory.mktemp("live") / "measured.json"
    copy.write_text(json.dumps(measured), encoding="utf-8")
    monkeypatch.setattr(live_check, "MEASURED", copy)


def start(tmp_path, reasons=(), **changes):
    out = tmp_path / "run" / "live-check.json"
    live_check.require("training", "hog", live_check.settings_of(**LIVE | changes), reasons, out)
    return json.loads(out.read_text(encoding="utf-8"))["items"]


def test_the_retraining_setup_passes_and_leaves_its_table(tmp_path):
    rows = start(tmp_path)
    assert [row["item"] for row in rows if not row["same"]] == ["own cards unread", "battles at our levels"]  # standing reasons
    assert all(row["same"] or row["reason"] for row in rows)


def test_training_records_the_guest_in_settings_and_live_check(tmp_path, monkeypatch):
    from training.crforge_rl import train_ppo

    policy = tmp_path / "policy.pt"
    policy.touch()
    out = tmp_path / "run"
    monkeypatch.setattr(train_ppo, "engine_unavailable_reason", lambda: None)
    settings = {}

    def run(config):
        settings.update(config)
        return 0

    monkeypatch.setattr(train_ppo, "run", run)
    assert train_ppo.main([
        "--base", str(policy), "--out", str(out), "--account-deck", "--focus-deck", "hog",
        "--actor-device", "server", "--guest", str(policy), ".2", "--live-delay", "--delay-mix", ".22", ".77", ".01",
        "--live-levels", "1", "--live-decks", "0.7", "--vision-noise", "--live-noise", "measured", "--full-view",
    ]) == 0
    assert settings["guest"] == (str(policy.resolve()), .2)
    rows = json.loads((out / "live-check.json").read_text(encoding="utf-8"))["items"]
    assert next(row for row in rows if row["item"] == "guest opponent")["this_run"] == {
        "policy": str(policy.resolve()), "share": .2,
    }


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


def test_the_fixed_paper_needs_reasons_only_for_the_version(tmp_path, monkeypatch):
    from training.crforge_rl import duel, exam

    weights = tmp_path / "policy.pt"
    weights.write_bytes(b"x")
    monkeypatch.setattr(duel, "engine_unavailable_reason", lambda: None)
    monkeypatch.setattr(exam, "sit", lambda *_: (_ for _ in ()).throw(RuntimeError("started")))
    command = [str(weights), "--paper", "hog", "--out-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="1 item"):  # the version is not said to know the full view
        exam.main(command)
    with pytest.raises(RuntimeError, match="started"):
        exam.main([*command, "--full-view", str(weights)])
    assert list((tmp_path / "out").glob("*-measured-live-check.json"))
