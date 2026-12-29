import copy
from dataclasses import replace
import json
from pathlib import Path
from queue import Queue
from random import Random
from threading import Event, Thread
from types import SimpleNamespace

import pytest
import torch

from training.crforge_rl import arena
from training.crforge_rl.live_conditions import Conditions


def _row(pair, leg, result, opponent="versus", group=""):
    side = {"plays": 2, "elixir_at_play": 10.}
    return {"opponent": opponent, "group": group, "pair": pair, "leg": leg, "result": result, "tick": 2400,
            "a": side, "b": side}


def test_verdict_needs_evidence_and_an_observed_52_percent():
    assert arena.verdict([]) is None and arena.verdict([], final=True) is False
    assert arena.verdict([1., .5] * 40) is True
    assert arena.verdict([0., .5] * 40) is False
    even = [0., .5, .5, 1.] * 30
    assert arena.verdict(even) is None
    assert arena.verdict(even, final=True) is False
    assert arena.verdict([1.] * 4 + [0.] * 2 + [.5] * 94, final=True) is False  # 51%
    # A dozen perfect pairs are clear; one or two are not.
    assert arena.verdict([1., 1.]) is None


def test_sequential_match_rarely_accepts_an_equal_and_usually_accepts_a_better_version():
    def accepted(rate, seed):
        rng, scores = Random(seed), []
        # 62% of real pairs split one to one; the rest go to one side.
        weights = (.38 - (rate - .5) * 2) / 2, .62, (.38 + (rate - .5) * 2) / 2
        for look in range(80, 1201, 40):
            scores += rng.choices((0., .5, 1.), weights, k=look - len(scores))
            if (result := arena.verdict(scores, final=look == 1200)) is not None:
                return result

    assert sum(accepted(.50, seed) for seed in range(200)) <= 12
    assert sum(accepted(.54, seed) for seed in range(200)) >= 188


@pytest.mark.parametrize("style", ["self", "rush"])
def test_schedule_mirrors_pairs_and_grows_without_changing(style):
    decks = arena.STYLE_DECKS.get(style, ())
    opponent, me = arena.Opponent("x", None, style, decks), Path("me.pt")
    games = arena.schedule(me, opponent, 12, 3)
    for first, second in zip(games[::2], games[1::2], strict=True):
        assert (first.pair, first.seed) == (second.pair, second.seed) and (first.leg, second.leg) == (0, 1)
        assert (first.seat, second.seat) == (0, 1) and first.a == second.a == me and first.style == style
        if decks:
            assert first.other in decks and (first.deck, first.other) == (second.deck, second.other)
        else:
            assert (first.deck, first.other) == (second.other, second.deck)
    assert arena.schedule(me, opponent, 5, 3) == games[:10]
    assert arena.schedule(me, opponent, 5, 4) != games[:10]


def test_account_battles_differ_only_in_who_plays():
    from training.crforge_rl.decks import ACCOUNT_DECK

    new, old, models = Path("new.pt"), Path("old.pt"), (Path("old.pt"), Path("base/sharp.pt"))
    games = arena.account_schedule(new, old, models, 16, 7)
    kinds = set()
    for mine, rival in zip(games[::2], games[1::2], strict=True):
        assert (mine.a, mine.leg, rival.a, rival.leg) == (new, 0, old, 1)
        assert replace(mine, a=old, leg=1) == rival
        assert mine.deck == ACCOUNT_DECK and mine.b in models
        assert bool(mine.other) == mine.group.endswith("wide")
        kinds.add((mine.b, mine.group, mine.seat))
    assert len(kinds) == 8  # Two models x two kinds of deck x two seats, all in every block of eight.
    assert arena.account_schedule(new, old, models, 5, 7) == games[:10]
    live = [game for game in arena.account_schedule(new, old, models, 200, 7, live_decks=1.) if game.live]
    assert len(live) == 200 and all(game.group.endswith("live") and not game.other for game in live)
    assert {game.style for game in live} == {"self", "push_left", "push_right"}
    third = arena.account_schedule(new, old, models, 16, 7, also=[Path("more.pt")])
    assert [game for game in third if game.leg < 2] == games
    assert [replace(game, a=old, leg=1) for game in third[2::3]] == games[1::2]


def test_gains_compare_the_two_versions_battle_by_battle():
    rows = [_row(1, 0, "win", group="x"), _row(1, 1, "loss", group="x"), _row(2, 0, "loss", group="y"),
            _row(2, 1, "loss", group="y"), _row(3, 0, "win", group="y"), _row(3, 1, "fault", group="y")]
    assert arena.pair_gains(rows) == [1., 0.]
    found = arena.gains(rows)
    assert (found["all"]["pairs"], found["all"]["mean"], found["x"]["mean"], found["y"]["mean"]) == (2, .5, 1., 0.)
    assert arena.gains([*rows, _row(1, 2, "loss", group="x"), _row(2, 2, "win", group="y")]) == found  # A third version changes nothing.
    better = [1., 0., 0., 0., 0., 0., 0., -1., 1., 0.] * 50  # Ten points more than the rival.
    assert arena.verdict(better, arena.SAME_BATTLES) is True
    assert arena.verdict([1., 0., -1., 0.] * 400, arena.SAME_BATTLES) is False


def test_every_gauntlet_deck_can_be_played():
    from training.crforge_rl.decks import DEFAULT_POOL

    decks = [deck for opponent in arena.gauntlet(arena.MODELS / "everlight.pt") for deck in opponent.decks]
    assert len(decks) == 12 and all(map(DEFAULT_POOL.validate, decks))


class _Child(Thread):
    """A thread with the few process methods the arena uses."""

    exitcode = None

    def __init__(self, target, args):
        super().__init__(target=target, args=args, daemon=True)

    def run(self):
        super().run()
        self.exitcode = 0

    def terminate(self):
        raise AssertionError("workers must be left to leave by themselves")


@pytest.fixture
def play(monkeypatch):
    """Run the arena's bookkeeping with scripted results instead of battles."""
    def start(result, *, pairs, workers=3, minutes=None, before=lambda game: None):
        def worker(args, name, games, seed, results, stop):
            for game in games:
                if stop.is_set():
                    break
                before(game)
                results.put(_row(game.pair, game.leg, result(game), name))
            results.put(None)

        monkeypatch.setattr(arena, "_worker", worker)
        monkeypatch.setattr(arena.mp, "get_context", lambda kind: SimpleNamespace(
            Queue=Queue, Event=Event, Process=_Child))
        args = SimpleNamespace(pairs=pairs, seed=0, workers=workers, minutes=minutes, first_look=20, look_every=10)
        games = arena.schedule(Path("me.pt"), arena.Opponent("versus", None), pairs, 0)
        rows, decision = arena.run({"versus": games}, args, decide=lambda rows, final=False: arena.verdict(
            arena.pair_scores(rows), final=final))
        return rows["versus"], decision
    return start


def test_clear_result_stops_early_on_complete_leading_pairs(play):
    rows, accepted = play(lambda game: "win", pairs=5000)
    assert accepted is True
    assert sorted((r["pair"], r["leg"]) for r in rows) == [(p, leg) for p in range(1, 21) for leg in range(2)]


def test_fast_games_cannot_tip_the_result(play):
    # Every win is quick and every loss is slow: a naive count would see only wins at first.
    slow = Event()
    rows, accepted = play(lambda game: "win" if game.leg else "loss", pairs=60, workers=60,
                          before=lambda game: None if game.leg else slow.wait(.05))
    assert accepted is False and len(rows) == 120


def test_running_out_of_time_with_few_pairs_does_not_accept(play):
    blocked = Event()
    try:
        # 53% so far, which is not clear; then the clock runs out.
        rows, accepted = play(lambda game: "draw" if game.pair % 16 else "win", pairs=1000, workers=1,
                              minutes=.02, before=lambda game: blocked.wait(.02))
    finally:
        blocked.set()
    scores = arena.pair_scores(rows)
    assert 0 < len(scores) < arena.ENOUGH_PAIRS and accepted is False


def test_a_failing_worker_ends_the_match(monkeypatch):
    monkeypatch.setattr(arena, "_worker", lambda *args: args[4].put("Traceback: boom"))
    monkeypatch.setattr(arena.mp, "get_context", lambda kind: SimpleNamespace(
        Queue=Queue, Event=Event, Process=_Child))
    args = SimpleNamespace(pairs=4, seed=0, workers=2, minutes=None, first_look=2, look_every=2)
    with pytest.raises(RuntimeError, match="boom"):
        arena.run({"versus": arena.schedule(Path("me.pt"), arena.Opponent("versus", None), 4, 0)}, args)


def _report(shift=0, fingerprint="same"):
    results = []
    for name in ("one", "two"):
        rows = [_row(p, leg, "win" if (p + leg) % 2 or p <= shift else "loss", name)
                for p in range(1, 21) for leg in range(2)]
        results.append({"opponent": name} | arena.summarize(rows, 0))
    return {"fingerprint": fingerprint, "results": results}


def test_summary_shows_how_active_each_side_was():
    report = arena.summarize([_row(1, 0, "win"), _row(1, 1, "draw")], 0)
    assert (report["games"], report["wins"], report["draws"], report["win_rate"]) == (2, 1, 1, .5)
    assert report["stats_by_side"]["b"] == {
        "plays_per_minute": 1., "elixir_at_play": 5., "fewest_plays": 2, "full_wait_share": 0.}


def test_gauntlet_reports_compare_game_by_game():
    same = arena.compare(_report(), _report())
    assert same["difference"] == 0 and same["margin_95"] == 0
    better = arena.compare(_report(4), _report())
    assert better["difference"] == pytest.approx(.1) and set(better["by_opponent"]) == {"one", "two"}
    assert 0 < better["margin_95"] < .1
    with pytest.raises(ValueError, match="different opponents"):
        arena.compare(_report(), _report(fingerprint="other"))


def test_a_gauntlet_cut_short_keeps_its_games_but_fails(monkeypatch, tmp_path):
    weights, out = tmp_path / "policy.pt", tmp_path / "report.json"
    weights.write_bytes(b"x")
    rows = {"one": [_row(1, 0, "win"), _row(1, 1, "loss")], "two": [_row(1, 0, "win")]}
    monkeypatch.setattr(arena, "gauntlet", lambda base: tuple(arena.Opponent(name, None) for name in rows))
    monkeypatch.setattr(arena, "run", lambda schedules, args, decide, legs: (rows, None))
    monkeypatch.setattr(arena, "_fingerprint", lambda opponents, args: "same")
    monkeypatch.setattr(arena.duel, "engine_unavailable_reason", lambda: None)
    command = ["--gauntlet", str(weights), "--weights", str(weights), "--out", str(out), "--pairs", "1"]
    assert arena.main(command) == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["complete"] is False and report["mean_score"] == .5
    rows["two"].append(_row(1, 1, "win"))
    assert arena.main(command) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["complete"] is True and report["mean_score"] == .75


def test_fingerprint_covers_the_conditions(tmp_path):
    if not (arena.duel.TABLES / "build.properties").is_file():
        pytest.skip("local crforge tables are missing")
    opponents = (arena.Opponent("bot", None, "scripted"),)
    marks = {arena._fingerprint(opponents, SimpleNamespace(pairs=2, seed=0, conditions=conditions, live_noise=False))
             for conditions in (Conditions(), Conditions(live_delay=True), Conditions(live_levels=1.))}
    assert len(marks) == 3


def test_router_gives_every_row_its_own_version():
    from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter
    from training.crforge_rl.versions import VersionRouter

    class Fake(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def card(self, dec, memory):
            return dec.new_full(memory.shape[:2], self.k) + dec[:, :1]

        def location(self, dec, candidate, spatial):
            return dec.new_full((len(dec), *spatial.shape[2:]), self.k) + candidate[:, :1, None]

    router = VersionRouter([Fake(1.), None, Fake(3.)])
    dec, memory, spatial = torch.arange(4.)[:, None], torch.zeros(4, 5, 2), torch.zeros(4, 7, 3, 2)
    assert router.card(dec, memory)[:, 0].tolist() == [1, 2, 3, 4]  # No route: the first version.
    router.route([2, 1, 0, 2])
    assert router.card(dec, memory)[:, 0].tolist() == [3, 0, 3, 6]
    assert router.location(dec, dec, spatial)[:, 0, 0].tolist() == [3, 0, 3, 6]
    with pytest.raises(ValueError, match="route"):
        router.card(dec[:2], memory[:2])

    a, b = PlayAdapter(2, support=.01), PlayAdapter(2, support=.3)
    b.support_power.fill_(.5)  # Each version keeps its own settings.
    router = VersionRouter([a, copy.deepcopy(b)])
    logp = torch.tensor([[.6, .3, .1]] * 3).log()
    delta = torch.tensor([[0., 1., 2.]] * 3)
    router.route([1, 0, 1])
    out = router.redistribute(logp, delta)
    torch.testing.assert_close(out[1:2], a.redistribute(logp[1:2], delta[1:2]))
    torch.testing.assert_close(out[::2], b.redistribute(logp[::2], delta[::2]))
    assert not torch.allclose(out[0], out[1])


def test_staged_verdict_passes_on_evidence_only():
    flat = [0.] * 260 + [1.] * 45 + [-1.] * 45
    assert arena.staged_verdict([], final=True) is False and arena.staged_verdict([]) is None
    assert arena.staged_verdict(flat) is None and arena.staged_verdict(flat, final=True) is False
    assert arena.staged_verdict([0.] * 250 + [1.] * 70 + [-1.] * 30) is True
    assert arena.staged_verdict([0.] * 250 + [1.] * 40 + [-1.] * 60) is False
    # 2.2 standard errors do not pass, on the last look either.
    close = [0.] * 260 + [1.] * 55 + [-1.] * 35
    assert arena.staged_verdict(close) is None and arena.staged_verdict(close, final=True) is False
    # Ruling out a loss of five points needs no gain.
    assert arena.staged_verdict(flat * 3, -.05) is True and arena.staged_verdict(flat * 3) is None


def test_staged_exam_rarely_passes_an_equal_version():
    rng, passed, looks = Random(3), 0, 0
    for _ in range(1500):
        wins = losses = 0
        for look in range(1, arena.STAGES + 1):
            for _ in range(arena.STAGE):
                draw = rng.random()
                wins, losses = wins + (draw < .13), losses + (.13 <= draw < .26)
            n = look * arena.STAGE
            mean = (wins - losses) / n
            error = (((wins + losses) / n - mean ** 2) / (n - 1)) ** .5
            done = mean > 2.5 * error, mean + 1.96 * error < .03  # the rule, from counts to be quick
            if any(done):
                break
        passed, looks = passed + done[0], looks + look
    assert .01 < passed / 1500 < .04 and looks / 1500 < 4


def test_staged_exam_through_the_command_line(monkeypatch, tmp_path):
    weights, rival, other, out = (tmp_path / name for name in ("new.pt", "old.pt", "other.pt", "report.json"))
    for path in (weights, rival, other):
        path.write_bytes(path.name.encode())

    def worker(args, name, games, seed, results, stop):
        for game in games:
            if stop.is_set():
                break
            results.put(_row(game.pair, game.leg, "win" if game.leg == 0 and game.pair % 5 else "loss", name))
        results.put(None)

    monkeypatch.setattr(arena, "_worker", worker)
    monkeypatch.setattr(arena.mp, "get_context", lambda kind: SimpleNamespace(Queue=Queue, Event=Event, Process=_Child))
    monkeypatch.setattr(arena.duel, "engine_unavailable_reason", lambda: None)
    command = ["--account", str(rival), "--opponents", str(other), "--weights", str(weights), "--out", str(out)]
    assert arena.main([*command, "--staged"]) == 0
    cell = json.loads(out.read_text(encoding="utf-8"))["results"][0]
    assert cell["accepted"] is True and cell["gain"]["all"]["pairs"] == arena.STAGE
    assert arena.main([*command, "--staged", "-0.05", "--pairs", "700"]) == 0
    test = json.loads(out.read_text(encoding="utf-8"))["results"][0]["test"]
    assert test["floor"] == -.05 and test["most_pairs"] == 700
    with pytest.raises(SystemExit):
        arena.main([*command, "--staged", "--sequential"])
    # Out of time without an answer is not the same as a fail.
    some = [_row(pair, leg, "win" if (pair + leg) % 2 else "loss") for pair in range(1, 101) for leg in range(2)]
    monkeypatch.setattr(arena, "run", lambda schedules, args, decide, legs: ({"account": some}, False))
    arena.main([*command, "--staged"])
    cell = json.loads(out.read_text(encoding="utf-8"))["results"][0]
    assert cell["accepted"] is False and cell["unfinished"] is True
