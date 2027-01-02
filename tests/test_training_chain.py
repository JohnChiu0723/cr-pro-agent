import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("training_chain", Path(__file__).resolve().parents[1] / "scripts/training_chain.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)


def item(name, **more):
    return {"id": name, "title": name, "kind": "test", "pass_line": "x", "steps": [{"kind": "run", "name": "a"}], "decide": name, "adopt": {"extra": [f"--{name}"]}} | more


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """A chain whose programs are replaced: ``results`` holds what each exam or test will say."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"rounds": 280, "exam_pairs": 700, "trial_pairs": 1400, "fails_before_review": 3,
                                  "items": [item("one"), item("late", blocked_by="code"), item("two"), item("three"), item("four")]}))
    main = tmp_path / "main"
    main.mkdir()
    for name in ("policy.pt", "latest.pt"):
        (main / name).write_text(name)

    class Fake(tc.Chain):
        poll, rounds, results, log = .05, {str(main): 680}, {}, []

        def folder(self, name, source, latest, before):
            out = tmp_path / name
            out.mkdir(exist_ok=True)
            for one in ("policy.pt", "latest.pt"):
                (out / one).write_text(name)
            self.rounds.setdefault(str(out), before)
            return out

        def next_round(self, folder):
            return self.rounds[str(folder)]

        def learn(self, folder, target, mode="train", profile=None, extra=(), arguments=None):
            self.log.append(("learn", Path(folder).name, target, tuple(extra)))
            why = self.results.pop("learn", None)
            if not why:
                self.rounds[str(folder)] = target
            return why

        def exam(self, name, new, old, pairs, seed, staged=False):
            self.log.append(("exam", name, Path(new).name, pairs, seed))
            gain, margin, accepted = self.results.get(name.split("-")[0], (0, 3, False))
            return {"name": name, "gain": gain, "margin": margin, "profile": self.state["profile"]["exam"], "accepted": accepted, "pairs": 700, "file": str(self.home / f"{name}.json")}

        def step(self, item, step, out, names):
            self.log.append(("step", item["id"]))

        def decide(self, item, out, names):
            return self.results.get(item["id"], False), "said"

    Fake.rounds, Fake.results, Fake.log = {str(main): 680}, {}, []
    monkeypatch.setattr(tc, "BASE", tmp_path / "base.pt")
    monkeypatch.setattr(tc, "ROOT", tmp_path)
    monkeypatch.setattr(tc, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(tc, "LIVE", tmp_path / "live")

    def make():
        one = Fake(tmp_path / "chain", config)
        if one.state["phase"] == "handover":
            (main / "latest-680.pt").write_text("680")
            (main / "round-680.pt").write_text("680")
            one.state |= {"main": {"folder": str(main)}, "good": {"folder": str(main), "latest": str(main / "latest-400.pt"), "policy": str(main / "round-400.pt"), "round": 400}}
            one.save(phase=one.after_exam(main, 680, "stuck"))
        return one

    return make


def turns(chain, until, most=40):
    for _ in range(most):
        chain.turn()
        if chain.state["phase"] == until:
            return
    raise AssertionError(chain.state["phase"])


def test_the_lines_of_the_long_training():
    assert tc.judge(4, 3.2) == "formal" and tc.judge(1.4, 3.2) == "stuck" and tc.judge(-5, 6) == "back"
    assert tc.judge(-4, 3, [(-4, 3)]) == "back" and tc.judge(-4, 3, [(1, 3)]) == "stuck" == tc.judge(-4, 3)


def test_a_useful_change_is_kept_and_then_examined(chain):
    c = chain()
    c.results |= {"one": True, "trial": (4, 3, None)}
    turns(c, "trial_exam")
    c.turn()
    assert c.state["phase"] == "exam" and c.state["extra"] == ["--one"] and "trial-one" in c.state["main"]["folder"] and c.state["fails"] == 0
    c.turn()
    c.results["two"] = False
    turns(c, "train")
    assert ("learn", "trial-one-680", 960, ("--one",)) in c.log and c.state["good"]["round"] == 960


def test_a_change_that_did_not_help_leaves_the_main_line_alone(chain):
    c = chain()
    before = c.state["main"]["folder"]
    c.results |= {"one": True, "trial": (1, 3, None)}
    turns(c, "trial_exam")
    c.turn()
    assert c.state["main"]["folder"] == before and c.state["extra"] == [] and c.state["good"]["round"] == 680 and c.state["fails"] == 1


def test_three_useless_changes_stop_the_small_ones_and_practice_goes_on(chain):
    c = chain()
    turns(c, "train")
    assert c.state["review"] and set(c.state["done"]) == {"one", "two", "three"}
    c.turn()
    c.turn()
    assert c.state["phase"] == "pick"
    c.turn()
    assert c.state["phase"] == "train" and "four" not in c.state["done"]
    text = (c.home / "notices.md").read_text(encoding="utf-8")
    assert "重新檢查整個練法" in text and text.count("跳過「late」") == 1


def test_it_goes_on_after_being_closed_anywhere(chain):
    whole = chain()
    whole.results |= {"one": True, "trial": (4, 3, None)}
    for _ in range(14):
        whole = chain()  # Everything it knows comes from the file.
        whole.turn()
    assert whole.state["extra"] == ["--one"] and whole.state["review"]
    assert [x for x in whole.log if x[0] == "learn"][:2] == [("learn", "trial-one-680", 960, ("--one",)), ("learn", "trial-one-680", 1240, ("--one",))]


def test_a_clear_step_back_returns_to_the_last_good_save(chain):
    c = chain()
    turns(c, "train")
    c.results["main"] = (-6, 3, None)
    turns(c, "pick")
    assert Path(c.state["main"]["folder"]).name == "back-960-to-680" and c.state["good"]["round"] == 680


def test_a_formal_pass_becomes_the_version_to_beat(chain, tmp_path):
    c = chain()
    turns(c, "train")
    c.results |= {"main": (4, 3, None), "formal": (4, 2, True)}
    turns(c, "formal")
    c.turn()
    assert c.state["phase"] == "train" and Path(c.state["rival"]).parent.name == "passed" and Path(c.state["rival"]).is_file()
    offer = json.loads((tmp_path / "live/candidate.json").read_text(encoding="utf-8"))
    folder = tmp_path / offer["folder"]
    assert offer["passed"] and len(offer["sha256"]) == 16 and (folder / "round-1/policy.pt").is_file()
    assert len(json.loads((folder / "state.json").read_text())["deck"]) == 8


def test_an_offer_waits_for_the_live_trial_and_the_weakness_is_told_once(chain, tmp_path):
    c = chain()
    tc.write(tmp_path / "live/trial.json", {"state": "compare"})
    tc.write(tmp_path / "live/training.json", {"weaknesses": [{"id": "c", "name": "丙", "confidence": "確定有關"}, {"id": "d", "name": "丁", "loses": -.1, "confidence": "確定有關"}, {"id": "a", "name": "甲", "loses": .2, "confidence": "可能有關"}, {"id": "b", "name": "乙", "loses": .3, "confidence": "還不確定"}]})
    c.state["offer"] = {"sha256": "x"}
    c.turn()
    c.weakest()
    assert not (tmp_path / "live/candidate.json").exists() and c.state["offer"]
    assert (c.home / "notices.md").read_text(encoding="utf-8").count("實機最明顯的弱點：甲") == 1
    tc.write(tmp_path / "live/trial.json", {"state": "rejected"})
    c.turn()
    assert (tmp_path / "live/candidate.json").is_file() and "offer" not in c.state


def test_stopped_twice_asks_for_a_look_and_can_be_retried(chain):
    c = chain()
    turns(c, "train")
    for _ in range(2):
        c.results["learn"] = "lost"
        c.turn()
    assert c.state["phase"] == "blocked" and c.state["retry"] == "train"


def test_other_threads_can_add_to_the_list(chain):
    c = chain()
    (c.home / "queue").mkdir()
    (c.home / "queue/a.json").write_text(json.dumps(item("new")))
    (c.home / "queue/b.json").write_text("{")
    assert [i["id"] for i in c.items()][-1] == "new" and "b.json" in (c.home / "notices.md").read_text(encoding="utf-8")


def test_pause_and_a_reason_to_stop_end_the_program(chain, tmp_path):
    c, sleeper = chain(), [sys.executable, "-c", "import time; time.sleep(60)"]
    began = time.time()
    assert c.run(sleeper, tmp_path / "log", watch=lambda: "enough") == (None, "enough")
    threading.Timer(.5, (c.home / "PAUSE").touch).start()
    with pytest.raises(tc.Paused):
        c.run(sleeper, tmp_path / "log")
    with pytest.raises(tc.Paused):
        c.run(sleeper, tmp_path / "log")
    assert time.time() - began < 30
    (c.home / "PAUSE").unlink()
    assert c.run([sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "log") == (3, None)


def test_luck_and_a_real_fall_are_told_apart():
    def rows(rates):
        return [{"iteration": i, "opponent_results": {"rush": {"win": round(20 * p), "loss": 20 - round(20 * p)}}} for i, p in enumerate(rates)]

    found = ["wins 10.0% of 400 against rush, normal 21%"]
    assert tc.only_luck(rows([.15] * 100 + [.1] * 20), found)
    assert not tc.only_luck(rows([.3] * 100 + [.1] * 20), found)
    assert not tc.only_luck(rows([.15] * 100 + [.1] * 20), found + ["entropy_mean 0.5 outside 0.04 to 0.15"])
    assert not tc.only_luck(rows([.15] * 10), found)


def test_the_seeker_is_compared_with_every_present_opponent():
    game = lambda results: {"per_game": [{"pair": i, "result": r} for i, r in enumerate(results)]}
    report = {"results": [game(["loss"] * 60 + ["win"] * 40), game(["loss"] * 50 + ["win"] * 50), game(["win"] * 100), game(["loss"] * 60 + ["win"] * 40)]}
    found = tc.harder(report)
    assert found["itself"]["mean"] == 10 and found["past"]["mean"] == 60 and found["block-5"]["mean"] == 0


def test_the_list_in_the_repository_can_be_read():
    config = json.loads(tc.CONFIG.read_text(encoding="utf-8"))
    for one in config["items"]:
        assert one["pass_line"] and one["why"] and (one.get("blocked_by") or one["kind"] in ("levels", "report") or one["decide"] and one["adopt"])


@pytest.mark.parametrize("second,phase", [((1, 3), "pick"), ((4, 3), "formal"), ((-6, 3), "pick")])
def test_it_takes_over_after_the_second_exam(chain, tmp_path, monkeypatch, second, phase):
    c, long = chain(), tmp_path / "long"
    long.mkdir()
    monkeypatch.setattr(tc, "LONG", long)
    monkeypatch.setattr(tc, "VERIFY", tmp_path / "verify")
    (tmp_path / "verify/deck_compare").mkdir(parents=True)
    (tmp_path / "verify/deck_compare/main.json").write_text("{}")
    (long / "verdict.json").write_text(json.dumps({"gains": [[1.4, 3.2]]}))
    alive = [True]
    monkeypatch.setattr(tc, "running", lambda script: alive[0])
    c.save(phase="handover")
    c.turn()
    assert c.state["phase"] == "handover"
    (long / "verdict.json").write_text(json.dumps({"gains": [[1.4, 3.2], second]}))
    (long / "latest-680.pt").write_text("680")
    c.turn()
    assert c.state["phase"] == "handover"  # long.sh is still writing.
    alive[0] = False
    c.turn()
    assert c.state["phase"] == phase
    assert c.state["good"]["round"] == (400 if second[0] < 0 else 680) and ("back-680-to-400" in c.state["main"]["folder"]) == (second[0] < 0)


def test_long_training_is_started_again_after_a_restart_and_after_a_stop_by_luck(chain, tmp_path, monkeypatch):
    c, long = chain(), tmp_path / "long"
    long.mkdir()
    monkeypatch.setattr(tc, "LONG", long)
    monkeypatch.setattr(tc, "running", lambda script: False)
    monkeypatch.setattr(tc, "only_luck", lambda rows, problems: problems == ["luck"])
    started = []

    def run(command, log, watch=None, profile="old"):
        started.append(command)
        (long / "verdict.json").write_text(json.dumps({"gains": [[1, 3], [1, 3]]}))
        return 10, None

    c.run = run
    (long / "guard.json").write_text(json.dumps({"iteration": 650, "problems": ["luck"]}))
    c.save(phase="handover")
    c.turn()
    assert len(started) == 1 and (long / "guard-650.json").is_file() and c.state["phase"] == "handover"
    (long / "verdict.json").unlink()
    (long / "guard.json").write_text(json.dumps({"iteration": 660, "problems": ["broken"]}))
    c.turn()
    assert len(started) == 1 and c.state["phase"] == "blocked"


def test_every_step_back_gets_a_folder_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RUNS", tmp_path)
    for name in ("latest-400.pt", "snapshot-399.pt", "snapshot-419.pt"):
        (tmp_path / name).write_text(name)
    c = tc.Chain(tmp_path / "chain")
    first, second = (c.folder("back", tmp_path, tmp_path / "latest-400.pt", 400) for _ in range(2))
    assert first != second and (second / "latest.pt").read_text() == "latest-400.pt"
    assert [p.name for p in second.glob("snapshot-*")] == ["snapshot-399.pt"]


def test_a_full_disk_waits_without_giving_the_item_up(chain):
    c = chain()

    def full(*_):
        raise tc.Halt("disk")

    c.step = full
    turns(c, "blocked")
    assert c.state["item"] == {"id": "one", "step": 0} and c.state["done"] == {} and c.state["retry"] == "item"


def test_an_unfinished_queue_file_is_refused_and_a_removed_one_is_dropped(chain):
    c = chain()
    (c.home / "queue").mkdir()
    (c.home / "queue/a.json").write_text(json.dumps({"id": "new", "title": "new", "kind": "test", "pass_line": "x", "steps": []}))
    assert "new" not in [i["id"] for i in c.items()]
    c.save(phase="item", item={"id": "gone", "step": 0})
    c.turn()
    assert c.state["phase"] == "pick" and c.state["item"] is None


def test_pause_starts_nothing(chain):
    c = chain()
    (c.home / "PAUSE").touch()
    c.turn()
    assert c.state["phase"] == "pick" and not c.log


def test_normal_win_rates_start_again_when_the_levels_change(tmp_path):
    guard = tc.VERIFY / "hog_cycle/guard.py"
    if not guard.is_file():
        pytest.skip("local training tools are missing")
    kinds = ("current", "everlight", "push_left", "push_right", "rush", "saver", "snapshot", "turtle")
    steady = {"plays_per_game": 38, "elixir_at_play_mean": 7.4, "gate_prob_mean": .066, "entropy_mean": .074, "reference_kl": .07,
              "explained_variance": .82, "opponent_plays_per_game": 27, "games": 80, "faults": 0}
    rows = [steady | {"iteration": i, "wins": 8 * w, "opponent_results": {k: {"win": w, "loss": 10 - w} for k in kinds}}
            for i, w in ((i, 4 if i < 200 else 1) for i in range(330))]
    c = tc.Chain(tmp_path / "chain")
    (tmp_path / "starts.txt").write_text("0\n200\n")
    (tmp_path / "profiles.txt").write_text("0 old\n200 old\n")
    assert len(c.problems(tmp_path, rows, "old")) == 9
    (tmp_path / "profiles.txt").write_text("0 old\n200 live\n")
    assert c.problems(tmp_path, rows, "live") == [] == c.problems(tmp_path, rows[:250], "live")


def test_autostart_is_one_file_that_can_be_taken_away(tmp_path):
    assert tc.autostart(True, tmp_path).startswith("on")
    file, = tmp_path.iterdir()
    assert "training_chain.py" in file.read_text(encoding="mbcs")
    assert tc.autostart(False, tmp_path).startswith("off") and not list(tmp_path.iterdir())
