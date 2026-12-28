"""啟動選單：命令組合、play.json 預設與驗證、重複訓練拒絕、訓練狀態讀取。"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


start = _load_script("start.py")
run_live = _load_script("run_live.py")

CARDS = ROOT / "configs" / "cards.yaml"
DECK = ["hog_rider", "musketeer", "cannon", "ice_golem", "ice_spirit", "skeletons", "knight", "bats"]


def _repo_layout(tmp_path: Path, *, detector: bool = False) -> Path:
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "cards.yaml").write_text(CARDS.read_text(encoding="utf-8"), encoding="utf-8")
    if detector:
        target = tmp_path / "runs" / "detector_real" / "detector_v8.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"dummy")
        target.with_name("detector_v3_new_units.pt").write_bytes(b"dummy")
    return tmp_path


def test_play_config_default_is_created_and_has_expected_fields(tmp_path):
    config_path = tmp_path / "configs" / "play.json"
    config = start.load_play_config(root=tmp_path)
    assert config == {"policy_weights": None, "temperature": 0.0, "deck": None}
    assert config_path.is_file()
    stored = json.loads(config_path.read_text(encoding="utf-8"))
    assert stored["policy_weights"] is None
    assert stored["temperature"] == 0
    assert stored["deck"] is None


def test_play_config_validation_rejects_bad_values(tmp_path):
    _repo_layout(tmp_path)
    path = tmp_path / "configs" / "play.json"
    bad_values = [
        {"policy_weights": "", "temperature": 0, "deck": None},
        {"policy_weights": None, "temperature": -1, "deck": None},
        {"policy_weights": None, "temperature": "hot", "deck": None},
        {"policy_weights": None, "temperature": 0, "deck": DECK[:7]},
        {"policy_weights": None, "temperature": 0, "deck": DECK[:7] + ["not_a_card"]},
        {"policy_weights": None, "temperature": 0, "deck": DECK[:7] + [DECK[0]]},
        {"policy_weights": None, "temperature": 0, "deck": "hog_rider"},
    ]
    for raw in bad_values:
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValueError):
            start.load_play_config(root=tmp_path)
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        start.load_play_config(root=tmp_path)


def test_update_deck_accepts_aliases_and_blank_resets(tmp_path):
    _repo_layout(tmp_path)
    start.load_play_config(root=tmp_path)
    path = tmp_path / "configs" / "play.json"
    path.write_text(
        json.dumps({"policy_weights": "runs/custom.pt", "temperature": 0.4, "deck": None}),
        encoding="utf-8",
    )
    updated = start.update_deck("hog, musketeer, cannon, ice_golem, ice_spirit, skeletons, knight, bats", root=tmp_path)
    assert updated["deck"][0] == "hog_rider"
    assert updated["policy_weights"] == "runs/custom.pt"
    assert updated["temperature"] == 0.4
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["deck"] == DECK
    reset = start.update_deck("   ", root=tmp_path)
    assert reset["deck"] is None
    assert json.loads(path.read_text(encoding="utf-8"))["deck"] is None


def test_run_live_command_composition_with_detector_deck_and_metrics(tmp_path):
    _repo_layout(tmp_path, detector=True)
    config = {"policy_weights": "runs/custom/policy.pt", "temperature": 0.5, "deck": DECK}
    command = start.build_run_live_command(
        config, "live", root=tmp_path, timestamp="20261222_120000"
    )
    assert command[:2] == start.python_command()
    assert command[2:4] == ["scripts/run_live.py", "--mode"]
    assert command[command.index("--mode") + 1] == "live"
    assert command[command.index("--policy") + 1] == "firstlight"
    assert command[command.index("--window-title") + 1] == "Android Device"
    assert command[command.index("--capture") + 1] == "mumu"
    assert command[command.index("--driver") + 1] == "mumu"
    assert command[command.index("--detector") + 1] == "runs/detector_real/detector_v8.pt"
    assert "--extra-detector" not in command
    assert command[command.index("--firstlight-weights") + 1] == "runs/custom/policy.pt"
    assert command[command.index("--temperature") + 1] == "0.5"
    assert command[command.index("--deck") + 1] == ",".join(DECK)
    assert command[command.index("--metrics-log") + 1] == "runs/live/20261222_120000/metrics.jsonl"

    dry = start.build_run_live_command(config, "dry-run", root=tmp_path, timestamp="20261222_120001")
    assert dry[dry.index("--mode") + 1] == "dry-run"
    assert dry[dry.index("--capture") + 1] == "mumu"
    assert dry[dry.index("--window-title") + 1] == "Android Device"
    assert "--driver" not in dry


def test_run_live_command_omits_detector_when_missing_and_uses_default_weights(tmp_path):
    _repo_layout(tmp_path, detector=False)
    config = {"policy_weights": None, "temperature": 0.0, "deck": None}
    command = start.build_run_live_command(config, "live", root=tmp_path, timestamp="20261222_120002")
    assert "--detector" not in command
    assert "--extra-detector" not in command
    assert command[command.index("--firstlight-weights") + 1] == "models/firstlight/everlight.pt"
    assert command[command.index("--temperature") + 1] == "0"
    assert "--deck" not in command


def test_best_weights_prefer_trained_then_base_then_official(tmp_path, capsys):
    config = {"policy_weights": "best", "temperature": 0.7, "deck": None}
    command = start.build_run_live_command(config, "live", root=tmp_path)
    assert command[command.index("--firstlight-weights") + 1] == "models/firstlight/everlight.pt"
    assert command[command.index("--temperature") + 1] == "0"
    assert "溫度設為 0" in capsys.readouterr().out

    base = tmp_path / start.TRAIN_BASE
    base.parent.mkdir(parents=True)
    base.write_bytes(b"base")
    command = start.build_run_live_command(config, "live", root=tmp_path)
    assert command[command.index("--firstlight-weights") + 1] == start.TRAIN_BASE
    trained = tmp_path / start.TRAIN_OUT / "round-2" / "policy.pt"
    trained.parent.mkdir(parents=True)
    trained.write_bytes(b"best")
    (tmp_path / start.TRAIN_OUT / "state.json").write_text('{"best_round": 2}', encoding="utf-8")
    command = start.build_run_live_command(config, "live", root=tmp_path)
    assert command[command.index("--firstlight-weights") + 1] == (start.TRAIN_OUT / "round-2/policy.pt").as_posix()


def test_train_command_matches_lookahead_parser(tmp_path):
    command = start.build_train_command(8)
    assert command[:3] == start.python_command() + ["scripts/train_lookahead.py"]
    assert command[command.index("--out") + 1] == "runs/crforge/lookahead_v1"
    assert command[command.index("--hours") + 1] == "8"
    expected = {
        "--base": "runs/crforge/base/everlight_sharp.pt",
        "--states-per-round": "10000", "--options": "8", "--repeats": "1",
        "--horizon": "60", "--mark": "60", "--value-minutes": "8", "--pairs": "200",
    }
    for option, value in expected.items():
        assert command[command.index(option) + 1] == value
    scripts_path = str(ROOT / "scripts")
    sys.path.insert(0, scripts_path)
    lookahead = _load_script("train_lookahead.py")
    original = lookahead.Supervisor.run
    lookahead.Supervisor.run = lambda self: 0
    try:
        args = command[command.index("scripts/train_lookahead.py") + 1 :]
        args[args.index("--out") + 1] = str(tmp_path / "lookahead")
        base = tmp_path / "base.pt"
        base.write_bytes(b"test")
        args[args.index("--base") + 1] = str(base)
        assert lookahead.main(args) == 0
    finally:
        lookahead.Supervisor.run = original
        sys.path.remove(scripts_path)
    half = start.build_train_command(0.5)
    assert half[half.index("--hours") + 1] == "0.5"


def test_print_command_prints_but_does_not_execute(monkeypatch, capsys, tmp_path):
    _repo_layout(tmp_path)
    monkeypatch.setattr(start, "ROOT", tmp_path)
    monkeypatch.setattr(start, "run_command", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不該執行")))
    assert start.main(["play", "--print-command"]) == 0
    output = capsys.readouterr().out.strip()
    assert "scripts/run_live.py" in output
    assert "--mode live" in output
    assert "--policy firstlight" in output
    assert '"Android Device"' in output
    assert "--capture mumu" in output
    assert "--driver mumu" in output
    assert "--firstlight-weights models/firstlight/everlight.pt" in output
    assert "--metrics-log runs/live/" in output
    assert (tmp_path / "configs" / "play.json").is_file()

    assert start.main(["watch", "--print-command"]) == 0
    watch_output = capsys.readouterr().out.strip()
    assert "--mode dry-run" in watch_output
    assert "--capture mumu" in watch_output
    assert '"Android Device"' in watch_output
    assert "--driver" not in watch_output

    assert start.main(["train", "--print-command"]) == 0
    train_output = capsys.readouterr().out.strip()
    assert "scripts/train_lookahead.py" in train_output
    assert "--out runs/crforge/lookahead_v1" in train_output
    assert "--hours 8" in train_output
    assert "--states-per-round 10000" in train_output
    assert "--pairs 200" in train_output


def test_duplicate_training_is_detected_for_same_out_only(tmp_path):
    same = "py -3.12 scripts/train_lookahead.py --out runs/crforge/lookahead_v1 --hours 8"
    quoted = 'py -3.12 scripts/train_lookahead.py --out "runs/crforge/lookahead_v1" --hours 4'
    other = "py -3.12 scripts/train_lookahead.py --out runs/other --hours 8"
    processes = [(101, same), (102, other)]
    assert start.find_running_trainer(start.TRAIN_OUT, processes=processes, root=ROOT) == 101
    assert start.find_running_trainer("runs/other", processes=processes, root=ROOT) == 102
    assert start.find_running_trainer(
        "runs/crforge/lookahead_v1", processes=[(103, quoted)], root=ROOT
    ) == 103
    assert start.find_running_trainer(
        "runs/crforge/overnight", processes=[(104, "python other.py")], root=ROOT
    ) is None
    assert start.command_targets_train_out(same, start.TRAIN_OUT, root=ROOT)
    assert not start.command_targets_train_out(other, start.TRAIN_OUT, root=ROOT)


def test_train_refuses_duplicate_without_running(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(start, "find_running_trainer", lambda *a, **k: 4321)
    monkeypatch.setattr(
        start, "run_command", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不該啟動"))
    )
    assert start._run_or_refuse_training(8, root=tmp_path) == 1
    output = capsys.readouterr().out
    assert "拒絕重複啟動" in output
    assert "4321" in output


def test_play_training_warning_does_not_prompt_when_noninteractive(monkeypatch, capsys):
    monkeypatch.setattr(start, "find_running_trainer", lambda *a, **k: 99)
    assert start._warn_training_for_play(allow_prompt=False)
    assert "訓練正在使用顯示卡" in capsys.readouterr().out


def test_training_status_reads_lookahead_state_evals_and_policy_metrics(tmp_path):
    out = tmp_path / "lookahead"
    out.mkdir()
    (out / "state.json").write_text(json.dumps(
        {"round": 7, "stage": "eval-best", "best_round": 5}
    ),
        encoding="utf-8",
    )
    (out / "supervisor.log").write_text("round=7 stage=eval-best\n", encoding="utf-8")
    report_7 = {
        "results": [
            {
                "opponent": "random",
                "games": 200,
                "valid_games": 198,
                "wins": 100,
                "losses": 90,
                "draws": 8,
                "win_rate": 100 / 198,
                "win_rate_paired_bootstrap_95": [0.415, 0.585],
                "accepted": True,
            }
        ]
    }
    report_12 = {
        "results": [
            {
                "opponent": "random",
                "games": 100,
                "valid_games": 100,
                "wins": 60,
                "losses": 40,
                "draws": 0,
                "win_rate": 0.6,
                "win_rate_paired_bootstrap_95": [0.5, 0.7],
            }
        ]
    }
    (out / "eval-best-7.json").write_text(json.dumps(report_7), encoding="utf-8")
    (out / "eval-base-7.json").write_text(json.dumps(report_12), encoding="utf-8")
    rd = out / "round-7"
    rd.mkdir()
    (rd / "policy.metrics.json").write_text(json.dumps({"epochs": [{"epoch": 1}]}), encoding="utf-8")

    status = start.training_status(out)
    assert status["out"] == str(out)
    assert status["iteration"] == 7
    assert status["updated"] is not None
    assert [item["file"] for item in status["evals"]] == ["eval-base-7.json", "eval-best-7.json"]
    assert status["stage"] == "eval-best"
    assert status["best_round"] == 5
    assert status["rounds"][0]["round"] == 7
    assert all(item["accepted"] is True for item in status["evals"])
    first = status["evals"][1]
    assert first["games"] == 200
    assert first["wins"] == 100 and first["losses"] == 90 and first["draws"] == 8
    assert first["win_rate"] == pytest.approx(100 / 198)
    assert first["ci95"] == [0.415, 0.585]
    lines = "\n".join(start.format_training_status(status))
    assert "目前輪數：7" in lines
    assert "第 7 輪對目前最佳" in lines
    assert "第 7 輪對起始模型" in lines
    assert "本輪結果已採用" in lines
    assert "局數 200" in lines
    assert "41.5%" in lines and "58.5%" in lines


def test_training_status_missing_directory_is_safe(tmp_path):
    status = start.training_status(tmp_path / "missing")
    assert status["iteration"] is None
    assert status["updated"] is None
    assert status["evals"] == []
    lines = start.format_training_status(status)
    assert any("目前輪數：無" in line for line in lines)
    assert any("尚無 eval-best-*.json" in line for line in lines)


def test_menu_play_prompts_then_runs_selected_command(monkeypatch, tmp_path):
    _repo_layout(tmp_path)
    calls = []
    monkeypatch.setattr(start, "run_command", lambda command, **kwargs: calls.append((command, kwargs)) or 0)

    monkeypatch.setattr(start, "find_running_trainer", lambda *a, **k: 123)
    answers = iter(["1", "y", "", "0"])
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return next(answers)

    assert start.interactive_menu(root=tmp_path, input_fn=fake_input) == 0
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[command.index("--mode") + 1] == "live"
    assert kwargs["root"] == tmp_path
    assert any("準備好後按 Enter 開始" in prompt for prompt in prompts)


def test_run_live_explicit_firstlight_weights_overrides_parser_and_reports_path(tmp_path):
    args = run_live.build_parser().parse_args(
        ["--window-title", "Android Device", "--firstlight-model", "hog26"]
    )
    assert args.firstlight_weights is None
    assert run_live.resolve_firstlight_path(tmp_path, args) == tmp_path / "models" / "firstlight" / "hog26.pt"

    explicit = tmp_path / "weights" / "mine.pt"
    args = run_live.build_parser().parse_args(
        [
            "--window-title",
            "Android Device",
            "--policy",
            "firstlight",
            "--firstlight-weights",
            str(explicit),
        ]
    )
    assert run_live.resolve_firstlight_path(tmp_path, args) == explicit
    assert args.firstlight_weights == str(explicit)

    missing = SimpleNamespace(
        policy="firstlight",
        firstlight_model="everlight",
        firstlight_weights=str(tmp_path / "missing.pt"),
        pure_model=True,
        use_tactical_guard=False,
        temperature=0.0,
    )
    with pytest.raises(SystemExit) as excinfo:
        run_live.build_policy(missing, None, None, tmp_path)
    assert "找不到 FirstLight 權重" in str(excinfo.value)
    assert "missing.pt" in str(excinfo.value)


def test_run_live_prints_actual_firstlight_weights_path(monkeypatch, capsys, tmp_path):
    explicit = tmp_path / "custom.pt"
    explicit.write_bytes(b"dummy")
    fake_policy = SimpleNamespace()
    monkeypatch.setattr(run_live.FirstLightPolicy, "load", lambda *a, **k: fake_policy)
    args = SimpleNamespace(
        policy="firstlight",
        firstlight_model="everlight",
        firstlight_weights=str(explicit),
        pure_model=True,
        use_tactical_guard=False,
        temperature=0.0,
    )
    policy = run_live.build_policy(args, None, None, tmp_path)
    assert policy is fake_policy
    output = capsys.readouterr().out
    assert f"決策 FirstLightPolicy {explicit} 純模型" in output


def test_launcher_and_worktrees_read_the_same_chosen_detector(tmp_path):
    folder = tmp_path / "runs" / "detector_real"
    folder.mkdir(parents=True)
    tree = tmp_path / ".claude" / "worktrees" / "some-tree"
    tree.mkdir(parents=True)
    (folder / "current.json").write_text('{"detector": "detector_v9.pt"}', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        start.detector_in_use(tmp_path)
    (folder / "detector_v9.pt").write_bytes(b"x")
    assert start.detector_in_use(tmp_path).as_posix() == "runs/detector_real/detector_v9.pt"
    assert start.detector_in_use(tree) == folder.resolve() / "detector_v9.pt"
