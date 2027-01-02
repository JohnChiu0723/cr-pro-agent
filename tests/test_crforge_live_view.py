"""The launcher's view of one training battle: what is sent, when, and from whose side."""

import json
import os
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from training.crforge_rl.live_view import FRESH, LiveView

SPELLS = ("arrows", "fireball", "zap", "the_log", "goblin_barrel", "miner", "poison", "rocket", "lightning")


@pytest.fixture
def listener():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setblocking(False)
        yield sock


def received(sock):
    rows = []
    while True:
        try:
            rows.append(json.loads(sock.recvfrom(65535)[0]))
        except BlockingIOError:
            return rows


@pytest.mark.parametrize("seat", [0, 1])
def test_whole_battles_are_shown_from_the_learners_side(tmp_path, listener, seat):
    from training.crforge_rl.duel import EXTERNAL, DeckRowCache, engine_unavailable_reason, _engine_module, open_engine
    from training.crforge_rl.decks import TRAIN_DECKS, USER_DECK

    if reason := engine_unavailable_reason():
        pytest.skip(reason)
    assert EXTERNAL.is_dir()
    request = tmp_path / "live-view.json"
    with open_engine(1) as vector:
        bot, rng = _engine_module().ScriptedBot().bind(vector), np.random.default_rng(1)
        cache, view, frames = DeckRowCache(vector), LiveView(vector, request), []
        for index in (1, 2):
            decks = [cache(USER_DECK), cache(TRAIN_DECKS[0])]
            vector.reset([index], *(decks if seat == 0 else decks[::-1]))
            match = SimpleNamespace(vector=vector, seat=seat, done=False, game_seed=index, game_index=index,
                                    kind="current", style="self")
            view.send(match, 7)
            if index == 1:
                assert not received(listener)  # nobody asked
                request.write_text(json.dumps(dict(port=listener.getsockname()[1], key="k")), encoding="utf-8")
                view.checked = -10
            while not match.done:
                for side in (0, 1):
                    vector.actions[0, side] = bot(vector.observations[0, side], vector.masks[0, side], rng)
                vector.step()
                match.done = bool(vector.dones[0])
                view.send(match, 7)
                frames += received(listener)
            crowns = [vector.info(0)[f"crowns_{side}"] for side in (seat, 1 - seat)]
            assert frames[-1]["crowns"] == crowns and frames[-1]["result"] in (0, 1, "draw")
            if frames[-1]["result"] != "draw" and crowns[0] != crowns[1]:
                assert frames[-1]["result"] == int(crowns[1] > crowns[0])
        os.utime(request, (1, 1))  # the launcher was closed
        view.checked = -10
        view.send(match, 7)
        assert FRESH < 60 and not received(listener) and not view.faults
    assert list(dict.fromkeys(f["game"] for f in frames)) == ["1-1", "2-2"]
    events = [e for f in frames for e in f["events"]]
    assert {e["side"] for e in events} == {0, 1}
    blue = {card for f in frames for card in f["sides"][0]["hand"] if card}
    assert blue <= set(USER_DECK) and {e["card"] for e in events if e["side"] == 0} <= set(USER_DECK)
    # Buildings and troops start on their own half: blue below the river, red above it.
    troops = [e for e in events if e["y"] is not None and e["card"] not in SPELLS]
    for side, own in ((0, lambda y: y < 21), (1, lambda y: y > 11)):
        rows = [own(e["y"]) for e in troops if e["side"] == side]
        assert rows and sum(rows) >= .9 * len(rows)


def test_a_fault_costs_one_picture_and_never_reaches_the_training(monkeypatch):
    monkeypatch.setattr("training.crforge_rl.live_view.FAULTS", 3)
    view, tried = LiveView.__new__(LiveView), []
    view.faults, view.wanted = 0, lambda: True
    view.frame = lambda *_: tried.append(1) or 1 / 0
    for _ in range(9):
        view.send(None, 1)
    assert len(tried) == 3
