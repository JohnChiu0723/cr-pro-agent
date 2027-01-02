"""新版模型的實機驗證：試打、交錯比較、變差留舊版。"""
import hashlib
import json

import pytest

from scripts import live_trial as lt

DECK = [f"card{i}" for i in range(8)]


def _model(main, name, content, deck=DECK, check=True):
    folder = main / "runs" / "crforge" / name
    (folder / "round-1").mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps({"best_round": 1, "deck": deck}), encoding="utf-8")
    (folder / "round-1" / "policy.pt").write_bytes(content)
    if check:
        (folder / "round-1" / "live-check.json").write_text("{}", encoding="utf-8")
    return {"folder": f"runs/crforge/{name}", "sha256": hashlib.sha256(content).hexdigest()[:16], "full_view": True}


@pytest.fixture
def main(tmp_path):
    old = _model(tmp_path, "old", b"old")
    lt.write_json(tmp_path / lt.LIVE_MODELS, {"models": [old]})
    return tmp_path


def _propose(main, name="new", passed=True, **kwargs):
    entry = _model(main, name, name.encode(), **kwargs)
    lt.write_json(main / "runs" / "live_loop" / "candidate.json", entry | {"passed": passed})
    return entry["sha256"]


def _used(main):
    return [e["sha256"] for e in json.loads((main / lt.LIVE_MODELS).read_text(encoding="utf-8"))["models"]]


def _play(main, wins, games, fail=lambda n, role: False):
    """wins(role, 這一版的第幾場) 決定輸贏；每場重開一次，和實際一樣。"""
    roles, seen = [], {"candidate": 0, "current": 0}
    for n in range(games):
        role, _ = lt.Trial(main).next()
        ok = not fail(n, role)
        lt.Trial(main).record(f"g{n}", role, ok, "victory" if wins(role, seen[role]) else "defeat")
        seen[role] += 1
        roles.append(role)
    return roles, lt.Trial(main).state


def test_without_a_candidate_the_current_model_plays(main):
    role, entry = lt.Trial(main).next()
    assert role == "current" and entry["sha256"] == _used(main)[0]
    lt.Trial(main).record("g1", "current", True, "victory")
    assert not (main / "runs" / "live_loop" / "trial.json").exists()


def test_an_equal_model_is_adopted_after_the_full_comparison(main):
    old, new = _used(main)[0], _propose(main)
    roles, state = _play(main, lambda role, n: n % 2 == 0, 203)
    assert roles[:3] == ["candidate"] * 3
    assert all(sorted(roles[i:i + 2]) == ["candidate", "current"] for i in range(3, 203, 2))
    assert len({tuple(roles[i:i + 2]) for i in range(3, 203, 2)}) == 2  # 不是每次都同一版先打
    assert state["state"] == "adopted" and _used(main) == [new]
    assert state["numbers"]["candidate"]["matches"] == state["numbers"]["current"]["matches"] == 100
    backups = [json.loads(p.read_text(encoding="utf-8")) for p in (main / "runs" / "live_loop" / "backup").iterdir()]
    assert any([e["sha256"] for e in b["models"]] == [old] for b in backups)
    assert lt.Trial(main).next()[1]["sha256"] == new


def test_a_clearly_worse_model_goes_back_to_the_old_one_early(main):
    old = _used(main)[0]
    _propose(main)
    roles, state = _play(main, lambda role, n: role == "current" and n % 2 == 0, 63)
    assert state["state"] == "rejected" and state["numbers"]["candidate"]["matches"] == 30
    assert _used(main) == [old] and lt.Trial(main).next()[0] == "current"  # 同一版不會再試


def test_a_slightly_worse_model_is_not_adopted_at_the_end():
    games = [{"role": role, "won": n < wins} for role, wins in (("candidate", 36), ("current", 42)) for n in range(100)]
    assert lt.verdict(games)[0] == "rejected"
    games = [{"role": role, "won": n < wins} for role, wins in (("candidate", 37), ("current", 42)) for n in range(100)]
    assert lt.verdict(games)[0] == "adopted"


def test_results_are_only_judged_at_the_agreed_counts():
    games = [{"role": role, "won": role == "current"} for role in ("candidate", "current") for _ in range(29)]
    assert lt.verdict(games)[0] == "compare"


def test_two_broken_matches_reject_the_candidate_but_old_ones_do_not(main):
    old = _used(main)[0]
    _propose(main)
    _, state = _play(main, lambda role, n: True, 30, fail=lambda n, role: role == "current")
    assert state["state"] == "compare" and state["faults"] == 0
    _, state = _play(main, lambda role, n: True, 0)
    for name in ("x1", "x2"):
        lt.Trial(main).record(name, "candidate", False, None)
    assert lt.Trial(main).state["state"] == "rejected" and _used(main) == [old]


def test_unreadable_results_are_played_again(main):
    _propose(main)
    _play(main, lambda role, n: True, 3)
    role, _ = lt.Trial(main).next()
    lt.Trial(main).record("lost", role, True, "unknown")
    assert lt.Trial(main).next()[0] == role


@pytest.mark.parametrize("change,word", [
    ({"passed": False}, "passed"), ({"deck": ["other"] * 8}, "牌組"), ({"check": False}, "live-check")])
def test_unfit_candidates_are_refused_without_touching_the_live_model(main, change, word):
    before = _used(main)
    _propose(main, **change)
    assert lt.Trial(main).next()[0] == "current"
    state = lt.Trial(main).state
    assert state["state"] == "refused" and word in state["reason"] and _used(main) == before


def test_a_refused_candidate_starts_once_its_files_are_complete(main):
    _propose(main, check=False)
    assert lt.Trial(main).next()[0] == "current"
    (main / "runs" / "crforge" / "new" / "round-1" / "live-check.json").write_text("{}", encoding="utf-8")
    assert lt.Trial(main).next()[0] == "candidate"


def test_a_changed_baseline_restarts_the_comparison(main):
    new = _propose(main)
    _play(main, lambda role, n: True, 9)
    other = _model(main, "other", b"other")
    lt.write_json(main / lt.LIVE_MODELS, {"models": [other, next(e for e in json.loads((main / lt.LIVE_MODELS).read_text(encoding="utf-8"))["models"] if e["sha256"] == new)]})
    assert lt.Trial(main).next()[0] == "candidate"
    state = lt.Trial(main).state
    assert state["games"] == [] and state["current"] == other["sha256"]


@pytest.mark.parametrize("better", [True, False])
def test_a_switch_cut_off_halfway_is_finished_next_time(main, monkeypatch, better):
    old, new = _used(main)[0], _propose(main)
    lt.Trial(main).next()

    def cut(self, entries):
        raise PermissionError("別的程式開著")

    with monkeypatch.context() as patch:
        patch.setattr(lt.Trial, "_write_models", cut)
        with pytest.raises(PermissionError):
            lt.Trial(main)._finish("adopted" if better else "rejected", "")
    assert lt.Trial(main).next()[1]["sha256"] == (new if better else old)
    assert _used(main) == [new if better else old]


def test_a_model_changed_during_the_trial_is_dropped(main):
    old = _used(main)[0]
    _propose(main)
    _play(main, lambda role, n: True, 4)
    (main / "runs" / "crforge" / "new" / "round-1" / "policy.pt").write_bytes(b"changed")
    assert lt.Trial(main).next()[0] == "current" and _used(main) == [old]


def test_a_new_recogniser_restarts_the_comparison(main):
    _propose(main)
    _play(main, lambda role, n: True, 8)
    lt.write_json(main / "runs" / "detector_real" / "current.json", {"weights": "other"})
    assert lt.Trial(main).next()[0] == "candidate"
    state = lt.Trial(main).state
    assert state["state"] == "smoke" and state["games"] == [] and state["discarded"] == 8


def test_while_trying_other_programs_still_pick_the_old_model(main):
    old, new = _used(main)[0], _propose(main)
    lt.Trial(main).next()
    assert _used(main) == [old, new]


@pytest.mark.parametrize("text", ["{", "[]", "[1]", '{"passed": true}', '{"sha256": "abc", "passed": true}', '{"sha256": "abc", "folder": 3, "passed": true}'])
def test_a_broken_candidate_file_does_not_stop_the_climb(main, text):
    before = _used(main)
    path = main / "runs" / "live_loop" / "candidate.json"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    assert lt.Trial(main).next()[0] == "current" and _used(main) == before
