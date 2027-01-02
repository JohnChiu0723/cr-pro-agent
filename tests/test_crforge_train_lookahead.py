import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import TimeoutExpired
from threading import Barrier

import pytest

from scripts import train_lookahead as train


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FakeChildren:
    def __init__(self, root):
        self.out = root / "out"
        self.base = root / "base.pt"
        self.base.write_bytes(b"base")
        self.now = 0
        self.calls = []
        self.stop_at = None
        self.interrupt_round = None
        self.fail = None
        self.raise_timeout = None
        self.fail_eval_shard = False
        self.unfinished = False
        self.interrupt_eval = None
        self.cancelled_shards = []
        self.expire_after_round = None
        self.expiry_left = 1

    def main(self, *extra):
        return train.main([
            "--out", str(self.out), "--base", str(self.base), "--hours", "1",
            "--value-minutes", "1", "--states-per-round", "20", "--pairs", "5", *extra,
        ])

    def __call__(self, command, log, silence, limit, *, cancel=None):
        kind = command[command.index("-m") + 1].split(".")[-1]
        start = command.index("-m") + 2
        flags = {}
        for item in command[start:]:
            if item.startswith("--"):
                name = item
                flags[name] = []
            else:
                flags[name].append(item)
        path = Path(flags["--out"][0])
        round_number = next((int(part[6:]) for part in path.parts if part.startswith("round-")), 0)
        self.calls.append((kind, round_number, flags))
        assert limit > 0 and silence > 0

        if self.raise_timeout == kind:
            self.raise_timeout = None
            raise TimeoutExpired(command, limit)
        if kind == "lookahead":
            assert path.is_dir()
            assert not list(path.glob("worker-*.pt"))
            states = int(flags["--states"][0]) if "--states" in flags else 0
            log.write_text(f"{states}/{states} states | progress\n", encoding="utf-8")
            (path / "worker-0-00000.pt").write_bytes(b"shard")
            self.now += 60
            if self.interrupt_round == round_number:
                self.interrupt_round = None
                raise KeyboardInterrupt
            if self.stop_at == round_number:
                self.now += 3600
                return -1
        elif self.fail == kind:
            return 17
        elif kind == "arena":
            self.now += 600
            cell = dict(games=4, valid_games=4, wins=3, losses=1, draws=0, win_rate=.75, per_game=[
                dict(pair=i // 2 + 1, leg=i % 2, result="loss" if i == 3 else "win") for i in range(4)])
            if "--sequential" in flags:
                cell |= dict(opponent="versus", accepted=round_number == 1, unfinished=self.unfinished)
                report = {"results": [cell]}
            else:
                report = {"results": [cell | {"opponent": "one"}], "mean_score": .75, "fingerprint": "same"}
            path.write_text(json.dumps(report), encoding="utf-8")
        elif kind == "evaluate":
            if self.interrupt_eval is not None:
                self.interrupt_eval.wait(timeout=5)
                if cancel is not None and cancel.wait(timeout=5):
                    self.cancelled_shards.append(path.stem)
                    return -1
            if self.fail_eval_shard and path.stem == "shard-1":
                return 17
            assert flags["--opponent"] == ["random"]
            assert flags["--temperature"] == ["1"]
            assert flags["--condition"] == ["clean"]
            assert flags["--workers"] == ["1"]
            assert Path(flags["--weights"][0]).read_bytes() == f"policy-{round_number}".encode()
            baseline = Path(flags["--baseline"][0])
            assert baseline.name == "policy.pt"
            assert baseline.read_bytes() in (b"base", b"policy-1")
            stats = dict(plays=1, waits_at_full_elixir=0, full_elixir_decisions=0,
                         full_elixir_waits=0, full_elixir_decisions_with_legal_play=0)
            pairs = int(flags["--pairs"][0])
            rows = [
                dict(game=i + 1, pair=i // 2 + 1,
                     result="win" if round_number == 1 and i % 5 < 3 else "loss",
                     a=stats, b=stats) for i in range(2 * pairs)
            ]
            path.write_text(json.dumps({"pairs_per_cell": pairs, "results": [{"per_game": rows}]}),
                            encoding="utf-8")
        elif kind == "adapter":
            path.write_bytes(f"policy-{round_number}".encode())
            path.with_suffix(".metrics.json").write_text(json.dumps({"round": round_number}), encoding="utf-8")
        elif kind == "value":
            path.write_bytes(b"value")
        else:
            pytest.fail(f"unexpected module {kind}")
        return 0


@pytest.fixture
def fake(monkeypatch, tmp_path):
    children = FakeChildren(tmp_path)
    monkeypatch.setattr(train, "run_watched", children)
    monkeypatch.setattr(train, "monotonic", lambda: children.now)
    monkeypatch.setattr(train, "sleep", lambda _: None)
    say = train.say

    def log(out, message):
        say(out, message)
        if message.startswith(f"round={children.expire_after_round} stage=eval-base completed"):
            children.now = 3600 - children.expiry_left

    monkeypatch.setattr(train, "say", log)
    return children


def test_accept_reject_and_resume_with_immutable_checkpoints(fake):
    fake.stop_at = 3
    assert fake.main() == 0
    state = read_json(fake.out / "state.json")
    assert state["round"] == 3
    assert state["best_round"] == 1
    assert (fake.out / "best.pt").read_bytes() == b"policy-1"
    assert (fake.out / "value.pt").read_bytes() == b"value"
    for k in (1, 2):
        assert read_json(fake.out / f"round-{k}" / "policy.metrics.json")["round"] == k
    assert read_json(fake.out / "eval-best-1.json")["results"][0]["win_rate"] == 0.9
    assert read_json(fake.out / "eval-best-2.json")["results"][0]["win_rate"] == 0
    for k in (1, 2):
        data = read_json(fake.out / f"eval-base-{k}.json")
        assert data["pairs_per_cell"] == 5
        assert [row["pair"] for row in data["results"][0]["per_game"]] == [
            i // 2 + 1 for i in range(10)
        ]
    eval_calls = [flags for kind, _, flags in fake.calls if kind == "evaluate"]
    assert len({flags["--seed"][0] for flags in eval_calls}) == 16
    for (_, k, flags) in (call for call in fake.calls if call[0] == "evaluate"):
        baseline = Path(flags["--baseline"][0]).parent.name
        compare_to_best = "/.eval-best-" in Path(flags["--out"][0]).as_posix()
        assert baseline == ("round-1" if k == 2 and compare_to_best else "round-0")
    base_only = fake.calls[0][2]
    assert base_only["--branch-prob"] == ["0"]
    assert "--states" not in base_only
    assert float(base_only["--minutes"][0]) == 1

    # Simulate best.pt missing after state was committed but before publishing.
    (fake.out / "best.pt").unlink()
    fake.base.unlink()  # Comparisons/resume use the immutable round-0 copy.
    fake.stop_at = 5
    fake.calls.clear()
    assert fake.main() == 0
    assert (fake.out / "best.pt").read_bytes() == b"policy-1"
    assert all(k >= 3 for _, k, _ in fake.calls)
    adapter = next(flags for kind, k, flags in fake.calls if (kind, k) == ("adapter", 4))
    assert [Path(p).parent.name for p in adapter["--data"]] == [f"round-{i}" for i in range(1, 5)]
    assert Path(adapter["--weights"][0]).parent.name == "round-0"
    assert Path(adapter["--value"][0]).parent.name == "round-3"
    refit = next(flags for kind, k, flags in fake.calls if (kind, k) == ("value", 4))
    assert [Path(p).parent.name for p in refit["--data"]] == [f"round-{i}" for i in range(5)]


def test_interrupted_collection_restarts_in_fresh_source_directory(fake):
    fake.interrupt_round = 1
    assert fake.main() == 130
    state = read_json(fake.out / "state.json")
    assert state["stage"] == "collect"
    assert state["round"] == 1
    first = fake.calls[-1][2]["--out"][0]
    assert not (fake.out / "round-1" / "data").exists()

    fake.stop_at = 2
    fake.calls.clear()
    assert fake.main() == 0
    kind, k, flags = fake.calls[0]
    assert (kind, k) == ("lookahead", 1)
    assert flags["--out"][0] != first
    assert (fake.out / "round-1" / "data" / "worker-0-00000.pt").is_file()


def test_collection_uses_proposal_temperature_without_binding_resume_config(fake):
    fake.interrupt_round = 1
    assert fake.main() == 130
    kind, round_number, flags = fake.calls[-1]
    assert (kind, round_number) == ("lookahead", 1)
    assert float(flags["--proposal-temperature"][0]) == 2.0
    assert "--proposal-temperature" not in fake.calls[0][2]  # Bootstrap has no branches.
    config = read_json(fake.out / "state.json")["config"]
    assert set(config) == {"base", "mark", "pairs", "eval_seed"}

    fake.stop_at = 2
    fake.calls.clear()
    assert fake.main("--proposal-temperature", "1.5") == 0
    kind, round_number, flags = fake.calls[0]
    assert (kind, round_number) == ("lookahead", 1)
    assert float(flags["--proposal-temperature"][0]) == 1.5
    assert read_json(fake.out / "state.json")["config"] == config


@pytest.mark.parametrize("temperature", ["0", "-1", "nan", "inf"])
def test_rejects_invalid_proposal_temperature(fake, capsys, temperature):
    with pytest.raises(SystemExit) as exc:
        fake.main("--proposal-temperature", temperature)
    assert exc.value.code == 2
    assert "--proposal-temperature must be positive and finite" in capsys.readouterr().err
    assert not fake.calls
    assert not fake.out.exists()


def test_saved_distill_stage_recovers_existing_legacy_policy(fake):
    fake.stop_at = 2
    assert fake.main() == 0
    policy = fake.out / "round-1" / "policy.pt"
    policy.write_bytes(b"legacy checkpoint")
    state_path = fake.out / "state.json"
    state = read_json(state_path)
    state.update(round=1, stage="distill", best_round=0, value_round=0)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    fake.calls.clear()
    assert fake.main() == 0
    assert policy.read_bytes() == b"legacy checkpoint"
    assert not any(k == 1 and kind == "adapter" for kind, k, _ in fake.calls)


def test_five_failures_then_resume_without_recollecting(fake):
    fake.fail = "adapter"
    assert fake.main() == 1
    state = read_json(fake.out / "state.json")
    assert (state["stage"], state["failures"]) == ("distill", 5)
    assert [kind for kind, _, _ in fake.calls].count("adapter") == 5
    assert not (fake.out / "round-1" / "policy.pt").exists()
    assert "code=17" in (fake.out / "supervisor.log").read_text(encoding="utf-8")

    fake.stop_at = 2
    fake.fail = None
    fake.calls.clear()
    assert fake.main() == 0
    assert fake.calls[0][:2] == ("adapter", 1)


def test_does_not_start_collection_when_time_is_exhausted(fake):
    fake.expire_after_round = 1
    assert fake.main() == 0
    assert [k for kind, k, _ in fake.calls if kind == "lookahead"] == [0, 1]
    assert read_json(fake.out / "state.json")["stage"] == "collect"


def test_shortens_collection_when_measured_full_quota_would_not_fit(fake):
    fake.expire_after_round = 1
    fake.expiry_left = 445
    fake.stop_at = 2
    assert fake.main() == 0
    flags = next(flags for kind, k, flags in fake.calls if (kind, k) == ("lookahead", 2))
    assert 0 < int(flags["--states"][0]) < 20
    assert float(flags["--minutes"][0]) == pytest.approx(65 / 60)


def test_incomplete_evaluation_cannot_promote(fake):
    fake.fail_eval_shard = True
    assert fake.main() == 1
    state = read_json(fake.out / "state.json")
    assert (state["stage"], state["failures"], state["best_round"]) == ("eval-best", 5, 0)
    assert (fake.out / "best.pt").read_bytes() == b"base"
    assert not (fake.out / "eval-best-1.json").exists()
    fake.fail_eval_shard = False
    fake.stop_at = 2
    fake.calls.clear()
    assert fake.main() == 0
    assert fake.calls[0][:2] == ("evaluate", 1)
    assert (fake.out / "best.pt").read_bytes() == b"policy-1"


def test_resume_interrupted_best_publication(fake, monkeypatch):
    copy = train.atomic_copy

    def interrupt(source, target):
        if target.name == "best.pt" and source.parent.name == "round-1":
            raise KeyboardInterrupt
        copy(source, target)

    monkeypatch.setattr(train, "atomic_copy", interrupt)
    assert fake.main() == 130
    state = read_json(fake.out / "state.json")
    assert (state["stage"], state["best_round"]) == ("eval-base", 1)
    assert (fake.out / "best.pt").read_bytes() == b"base"

    monkeypatch.setattr(train, "atomic_copy", copy)
    fake.stop_at = 2
    fake.calls.clear()
    assert fake.main() == 0
    assert (fake.out / "best.pt").read_bytes() == b"policy-1"
    assert fake.calls[0][:2] == ("evaluate", 1)
    assert "eval-base" in fake.calls[0][2]["--out"][0]


def test_timeout_retries_and_resume_rejects_changed_mark(fake, capsys):
    fake.raise_timeout = "adapter"
    fake.stop_at = 2
    assert fake.main() == 0
    assert [kind for kind, _, _ in fake.calls].count("adapter") == 2
    log = (fake.out / "supervisor.log").read_text(encoding="utf-8")
    assert "stage=distill failure=1/5" in log and "timed out" in log
    fake.calls.clear()
    assert fake.main("--mark", "40") == 1
    assert "same --base, --mark" in capsys.readouterr().err
    assert not fake.calls


def test_interrupt_cancels_eval_children_and_resumes_same_stage(fake, monkeypatch):
    fake.interrupt_eval = Barrier(train.EVAL_SHARDS + 1)

    class InterruptingPool(ThreadPoolExecutor):
        def map(self, play, shards):
            for shard in shards:
                self.submit(play, shard)
            fake.interrupt_eval.wait(timeout=5)
            raise KeyboardInterrupt

        def __exit__(self, *exc):
            # Shutdown must wait for workers only after their cancellation is requested.
            super().__exit__(*exc)
            assert sorted(fake.cancelled_shards) == [f"shard-{i}" for i in range(train.EVAL_SHARDS)]

    monkeypatch.setattr(train, "ThreadPoolExecutor", InterruptingPool)
    assert fake.main() == 130
    state = read_json(fake.out / "state.json")
    assert (state["round"], state["stage"], state["failures"]) == (1, "eval-best", 0)
    assert not (fake.out / "eval-best-1.json").exists()

    monkeypatch.setattr(train, "ThreadPoolExecutor", ThreadPoolExecutor)
    fake.interrupt_eval = None
    fake.stop_at = 2
    fake.calls.clear()
    assert fake.main() == 0
    assert fake.calls[0][:2] == ("evaluate", 1)
    assert "eval-best" in fake.calls[0][2]["--out"][0]


def test_pause_file_stops_between_stages_and_resumes(fake, monkeypatch):
    original = train.Supervisor.step

    def pause_after_distill(self, number, stage):
        result = original(self, number, stage)
        if number == 1 and stage == "distill":
            (self.out / train.PAUSE_FILE).touch()
        return result

    monkeypatch.setattr(train.Supervisor, "step", pause_after_distill)
    assert fake.main() == 0
    state = read_json(fake.out / "state.json")
    assert state["round"] == 1 and state["stage"] not in {"collect", "distill"}
    calls = len(fake.calls)
    assert fake.main() == 0
    assert len(fake.calls) == calls  # Still paused.
    monkeypatch.setattr(train.Supervisor, "step", original)
    (fake.out / train.PAUSE_FILE).unlink()
    assert fake.main() == 0
    assert read_json(fake.out / "state.json")["round"] > 1


def test_live_conditions_reach_collection_and_the_deciding_match_only(fake):
    fake.stop_at = 2
    assert fake.main("--live-delay", "--live-levels", "1", "--base-pairs", "4") == 0
    assert read_json(fake.out / "eval-best-1.json")["pairs_per_cell"] == 5
    assert read_json(fake.out / "eval-base-1.json")["pairs_per_cell"] == 4
    for kind, _, flags in fake.calls:
        live = {name: value for name, value in flags.items() if name.startswith("--live")}
        if kind == "lookahead" or (kind == "evaluate" and "eval-best" in str(flags["--out"][0])):
            assert live == {"--live-delay": [], "--live-levels": ["1.0"]}
        else:
            assert not live


NEW_CHECKS = ("--match-pairs", "1200", "--gauntlet-pairs", "60")


def test_sequential_match_decides_and_the_gauntlet_replaces_eval_base(fake):
    fake.stop_at = 3
    assert fake.main("--live-delay", *NEW_CHECKS) == 0
    assert not [k for kind, k, _ in fake.calls if kind == "evaluate"]
    match, gauntlet = [flags for kind, k, flags in fake.calls if (kind, k) == ("arena", 2)]
    assert Path(match["--versus"][0]).parent.name == "round-1"
    assert match["--pairs"] == ["1200"] and "--live-delay" in match and "--sequential" in match
    assert Path(gauntlet["--gauntlet"][0]).parent.name == "round-0"
    assert gauntlet["--pairs"] == ["60"] and "--live-delay" in gauntlet
    first = next(flags for kind, k, flags in fake.calls if (kind, k) == ("arena", 1))
    assert first["--seed"] != match["--seed"]  # New games for every round.
    state = read_json(fake.out / "state.json")
    assert (state["round"], state["best_round"]) == (3, 1)
    assert set(state["config"]) == {"base", "mark", "pairs", "eval_seed"}
    log = (fake.out / "supervisor.log").read_text(encoding="utf-8")
    assert "round=2 stage=eval-base completed" in log and "versus_round_1=+0.0%" in log


def test_new_checks_can_be_switched_on_and_off_between_rounds(fake):
    fake.stop_at = 2
    assert fake.main() == 0
    fake.stop_at = 3
    assert fake.main(*NEW_CHECKS) == 0
    fake.stop_at = 4
    assert fake.main() == 0
    assert {(kind, k) for kind, k, _ in fake.calls if kind in ("arena", "evaluate")} == {
        ("evaluate", 1), ("arena", 2), ("evaluate", 3)}


def test_failed_gauntlet_does_not_stop_training(fake, monkeypatch):
    run = train.Supervisor.arena

    def fail_gauntlet(self, round_dir, stage, *args):
        if stage == "eval-base":
            raise train.StageError("no report")
        return run(self, round_dir, stage, *args)

    monkeypatch.setattr(train.Supervisor, "arena", fail_gauntlet)
    fake.stop_at = 3
    assert fake.main(*NEW_CHECKS) == 0
    state = read_json(fake.out / "state.json")
    assert (state["round"], state["failures"]) == (3, 0)
    assert "gauntlet skipped: no report" in (fake.out / "supervisor.log").read_text(encoding="utf-8")


def test_match_cut_short_by_the_end_of_the_run_is_replayed(fake):
    fake.unfinished = True
    assert fake.main("--match-minutes", "600", *NEW_CHECKS) == 0
    state = read_json(fake.out / "state.json")
    assert (state["round"], state["stage"], state["best_round"], state["failures"]) == (1, "eval-best", 0, 0)
    assert not (fake.out / "eval-best-1.json").exists()
    fake.unfinished, fake.stop_at = False, 2
    assert fake.main(*NEW_CHECKS) == 0
    assert read_json(fake.out / "state.json")["best_round"] == 1


def test_opponent_mix_uses_earlier_accepted_versions(fake, capsys):
    fake.stop_at = 3
    assert fake.main() == 0  # Round 1 is accepted, round 2 is not.
    assert not any("--opponent-mix" in flags for _, _, flags in fake.calls)
    state_path = fake.out / "state.json"
    state = read_json(state_path)
    state_path.write_text(json.dumps(state | {"best_round": 2}), encoding="utf-8")
    fake.calls.clear()
    assert fake.main("--opponent-mix", "self=5", "past=2") == 0
    flags = fake.calls[0][2]
    assert flags["--opponent-mix"] == ["self=5", "past=2"]
    assert [Path(p).parent.name for p in flags["--past-weights"]] == ["round-0", "round-1"]
    with pytest.raises(SystemExit):
        fake.main("--opponent-mix", "nobody=1")
    assert "unknown or repeated opponent style" in capsys.readouterr().err
