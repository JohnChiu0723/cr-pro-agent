"""The fixed exam: nothing from training in it, and versions compared battle by battle."""

import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from training.crforge_rl import arena, decks, exam
from training.crforge_rl.live_conditions import LevelSampler
from training.crforge_rl.styles import ELIXIR, MATCH_SCALAR_NAMES, NAMES, REMAINING, parse_mix

from test_crforge_styles import _step

ME = Path("me.pt")


def _row(pair, result, group="general|clean view|lead 3"):
    side = {"plays": 10, "elixir_at_play": 60.}
    return {"opponent": "exam", "group": group, "pair": pair, "leg": 0, "result": result, "tick": 1200, "a": side, "b": side}


def test_training_uses_none_of_it():
    known = {frozenset(deck) for deck in (decks.USER_DECK, *(f.cards for f in decks.FOCUS_DECKS.values()),
                                          *decks.TRAIN_DECKS)}
    lists = {*exam.DECKS, *exam.HOG_DECKS}
    assert len({frozenset(deck) for deck in lists}) == len(lists) == 13
    assert not known & {frozenset(deck) for deck in lists}
    assert all(len(set(deck)) == 8 and set(deck) <= set(decks.DEFAULT_POOL.names) for deck in lists)
    for style in exam.STYLES:
        assert style not in NAMES
        with pytest.raises(ValueError):
            parse_mix([style])


def test_every_version_gets_the_same_balanced_battles():
    games = exam.battles(ME)
    assert exam.battles(ME, 100) == games[:100]
    assert len({game.seed for game in games}) == len(games) == exam.BATTLES
    full = Counter((game.pair % 6, game.other, game.seat, game.noise) for game in games[:288] if game.b.stem != "hog26")
    assert len(full) == 240 and set(full.values()) == {1}
    for game in games:
        own, other = game.levels
        assert game.a == ME and game.deck == exam.DECK and not game.noise[1]
        assert other.tower - own.tower in ((3, 4) if game.style == "self" else (2, 3, 4))
        assert (game.b.stem == "everlight") == (game.style in exam.STYLES)
        assert game.b.stem != "hog26" or "hog_rider" in game.other
    assert {name for game in games for name in game.group.split("|")} == {
        "general", "il", "hog26", "everlight punish", "everlight one_lane", "everlight late",
        "live view", "clean view", "lead 2", "lead 3", "lead 4"}


@pytest.mark.skipif(not arena.duel.TABLES.is_dir(), reason="crforge tables are not installed")
def test_no_card_is_below_its_lowest_level():
    lowest = LevelSampler(arena.duel.TABLES).lowest
    lowest = {name.lower().replace("_", "").replace(" ", ""): level for name, level in lowest.items()}
    known = 0
    for game in exam.battles(ME):
        for card, level in zip(game.other, game.levels[1].cards, strict=True):
            if (least := lowest.get(card.replace("_", ""))) is not None:
                known += 1
                assert level >= least, card
    assert known > 4000


def _at(name, *, seconds=0., own=9., enemy=9., rows=4000):
    scalars = torch.zeros(rows, len(MATCH_SCALAR_NAMES))
    scalars[:, ELIXIR], scalars[:, REMAINING] = own / 10, 1 - seconds / 300
    scalars[:, exam.ENEMY_UPPER], scalars[:, exam.ENEMY_UNSURE] = enemy / 10, 0.
    return exam.restyle(_step(rows, play=0.3), scalars, [name] * rows).action


def test_styles_attack_when_they_should():
    torch.manual_seed(0)
    plays = lambda action: action[:, 0].float().mean().item()
    depth = lambda action: (action[action[:, 0] == 1][:, 2] // 18).float().mean().item()

    assert plays(_at("punish", own=8, enemy=8)) == 0  # Waits for a full bar...
    assert plays(_at("punish", own=5, enemy=3)) > .6  # ...unless the enemy cannot answer.
    assert depth(_at("punish", enemy=3)) > depth(_at("punish")) + 2
    assert plays(_at("late", seconds=60, own=6)) == 0 and plays(_at("late", seconds=60)) < .25
    assert plays(_at("late", seconds=130, own=4)) > .6
    for name, left in (("one_lane_left", True), ("one_lane_right", False)):
        columns = _at(name)[:, 2] % 18
        assert ((columns < 9) == left).float().mean() > .98


def test_other_styles_are_left_alone():
    step = _step(50, play=0.3)
    assert exam.restyle(step, torch.zeros(50, len(MATCH_SCALAR_NAMES)), ["self", "rush"] * 25) is step


def test_versions_are_compared_on_the_battles_they_share():
    old = [_row(1, "loss"), _row(2, "win", "il|live view|lead 4"), _row(3, "loss"), _row(5, "win")]
    new = [_row(1, "win"), _row(2, "win", "il|live view|lead 4"), _row(3, "loss"), _row(4, "win")]
    found = exam.compare(new, old)
    assert (found["all"]["pairs"], found["all"]["mean"]) == (3, 1 / 3)
    assert (found["general"]["mean"], found["il"]["mean"], found["live view"]["pairs"]) == (.5, 0., 1)


@pytest.fixture
def sit(monkeypatch, tmp_path):
    played = []

    def run(schedules, args):
        games, = schedules.values()
        played.append([game.pair for game in games])
        better = games[0].a.stem == "new"
        kept = games if args.minutes is None else games[:2]
        return {"exam": [_row(g.pair, "win" if better or g.pair % 2 else "loss", g.group) for g in kept]}, None

    monkeypatch.setattr(exam, "run", run)
    monkeypatch.setattr(exam, "fingerprint", lambda: "this exam")
    monkeypatch.setattr(exam.duel, "engine_unavailable_reason", lambda: None)
    for name in ("old", "new"):
        (tmp_path / f"{name}.pt").write_bytes(name.encode())

    def start(*extra):
        return exam.main([str(tmp_path / "old.pt"), str(tmp_path / "new.pt"), "--battles", "6",
                          "--out-dir", str(tmp_path / "exam"), *extra])
    start.played, start.out = played, tmp_path / "exam"
    return start


def test_finished_battles_are_not_played_again(sit):
    assert sit("--minutes", "1") == 1  # Out of time after two battles each.
    assert sit() == 0
    assert sit() == 0
    assert sit.played == [[1, 2, 3, 4, 5, 6]] * 2 + [[3, 4, 5, 6]] * 2
    versions = json.loads((sit.out / "summary.json").read_text(encoding="utf-8"))["versions"]
    assert [v["score"]["all"] for v in versions] == [.5, 1.] and all(v["complete"] for v in versions)
    assert versions[0]["against_first"] is None and versions[1]["against_first"]["all"]["mean"] == .5


def test_reports_of_another_exam_are_refused(sit, monkeypatch):
    sit()
    monkeypatch.setattr(exam, "fingerprint", lambda: "a changed exam")
    with pytest.raises(ValueError, match="another exam"):
        sit()


def test_a_version_with_a_view_file_sees_tower_levels(tmp_path):
    for name in ("plain", "seeing"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "policy.pt").write_bytes(b"")
    (tmp_path / "seeing" / "view.json").write_text('{"card_levels": [5]}', encoding="utf-8")
    plain, seeing = (tmp_path / name / "policy.pt" for name in ("plain", "seeing"))
    assert arena.sees_levels((plain, seeing)) == {seeing}
    assert arena.sees_levels((plain, seeing), {plain}) == {plain, seeing}


@pytest.mark.parametrize("name", exam.PAPERS)
def test_second_paper_is_the_live_account_in_both_views(name):
    games, clean = exam.paper(name, ME), exam.paper(name, ME, "clean")
    assert exam.paper(name, ME, count=100) == games[:100]
    assert len({game.seed for game in games}) == len(games) == exam.BATTLES
    assert not {game.seed for game in games} & {game.seed for game in exam.battles(ME)}
    assert all(game.noise == (True, False) for game in games) and not any(any(game.noise) for game in clean)
    assert [(g.seed, g.seat, g.other, g.style, g.levels) for g in games] == [
        (g.seed, g.seat, g.other, g.style, g.levels) for g in clean]
    leads = Counter(game.levels[1].tower - game.levels[0].tower for game in games)
    assert set(leads) == {1, 2, 3} and 1.9 < sum(lead * n for lead, n in leads.items()) / len(games) < 2.6
    assert Counter(game.seat for game in games) == {0: exam.BATTLES // 2, 1: exam.BATTLES // 2}
