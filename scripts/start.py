"""雙擊即可用的啟動選單：實戰、只看不點、繼續訓練、看訓練成績、設定牌組。"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

WINDOW_TITLE = "Android Device"
# 第 8 版起 270 類全在同一份，不再另外配補充權重。
# 現用的辨識版本寫在主資料夾的這個檔，自動對戰（工作樹）和「啟動」都讀它；換版只改這裡。
DETECTOR_IN_USE = Path("runs") / "detector_real" / "current.json"
DETECTOR_REL = Path("runs") / "detector_real" / "detector_v8.pt"
DEFAULT_POLICY_WEIGHTS = "models/firstlight/everlight.pt"
TRAIN_OUT = Path("runs") / "crforge" / "lookahead_v1"
# 專練一副牌的成果；實戰認出是那副牌時改用這裡的版本。
DECK_TRAIN_OUT = Path("runs") / "crforge" / "account"
TRAIN_BASE = "runs/crforge/base/everlight_sharp.pt"
STAGE_NAMES = {
    "bootstrap": "建立起始資料", "collect": "收集局面", "distill": "蒐集後比較並學習出法",
    "fit-value": "更新局面評分", "eval-best": "和目前最佳模型驗收",
    "eval-base": "和起始模型驗收",
}


def detector_in_use(root: Path = ROOT) -> Path | None:
    """現用的辨識權重。指定的檔案不見就直接報錯，不默默換成別的版本。"""
    root = Path(root).resolve()
    main = root.parents[2] if root.parent.name == "worktrees" and root.parents[1].name == ".claude" else root
    chosen = main / DETECTOR_IN_USE
    if chosen.is_file():
        path = chosen.parent / json.loads(chosen.read_text(encoding="utf-8"))["detector"]
        if not path.is_file():
            raise FileNotFoundError(f"{chosen} 指定的辨識權重不存在：{path}")
        return path.relative_to(root) if main == root else path
    return DETECTOR_REL if (root / DETECTOR_REL).is_file() else None


DEFAULT_PLAY_CONFIG = {"policy_weights": None, "temperature": 0.0, "deck": None}
PLAY_TIP = "請先在遊戲內自行進入訓練營或好友對戰（程式不會自己按大廳按鈕）。按 Ctrl+C 可停止。"
EVAL_FILE_RE = re.compile(r"^eval-(best|base)-(\d+)\.json$")
TRAIN_OUT_ARG_RE = re.compile(r"--out(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|([^\s]+))")


def _root(root: Path | str | None = None) -> Path:
    return ROOT if root is None else Path(root)


def _cards_path(root: Path | str | None = None, cards_path: Path | str | None = None) -> Path:
    return Path(cards_path) if cards_path is not None else _root(root) / "configs" / "cards.yaml"


def python_command() -> list[str]:
    """在 Windows 優先用 py -3.12，和啟動.bat 一致。"""
    if shutil.which("py"):
        return ["py", "-3.12"]
    return [sys.executable]


def format_command(command: list[str]) -> str:
    return subprocess.list2cmdline([str(part) for part in command])


def default_play_config() -> dict:
    return dict(DEFAULT_PLAY_CONFIG)


def play_config_path(path: Path | str | None = None, *, root: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path)
    return _root(root) / "configs" / "play.json"


def validate_deck(names, *, root: Path | str | None = None, cards_path: Path | str | None = None) -> list[str]:
    """8 張不重複且存在於 cards.yaml 的牌，回傳正式卡名。"""
    from cr_agent.state.tables import load_catalog

    if isinstance(names, str):
        tokens = [part for part in re.split(r"[,\s，、]+", names.strip()) if part]
    else:
        tokens = [str(part).strip() for part in names if str(part).strip()]
    catalog = load_catalog(str(_cards_path(root, cards_path)))
    canonical: list[str] = []
    unknown: list[str] = []
    for token in tokens:
        stats = catalog.get(token)
        if stats is None:
            unknown.append(token)
        else:
            canonical.append(stats.name)
    if unknown:
        raise ValueError(f"未知卡名：{', '.join(unknown)}")
    if len(canonical) != 8:
        raise ValueError(f"牌組要剛好 8 張，讀到 {len(canonical)} 張")
    if len(set(canonical)) != 8:
        repeated = sorted({name for name in canonical if canonical.count(name) > 1})
        raise ValueError(f"牌組不能重複：{', '.join(repeated)}")
    return canonical


def normalize_play_config(raw, *, root: Path | str | None = None, cards_path: Path | str | None = None) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("play.json 必須是 JSON 物件")
    policy_weights = raw.get("policy_weights", None)
    if policy_weights is not None:
        if not isinstance(policy_weights, str) or not policy_weights.strip():
            raise ValueError("policy_weights 必須是非空字串或 null")
        policy_weights = policy_weights.strip()
    temperature = raw.get("temperature", 0.0)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature 必須是數字")
    if float(temperature) < 0:
        raise ValueError("temperature 不能小於 0")
    deck = raw.get("deck", None)
    if deck is not None:
        if not isinstance(deck, (list, tuple)):
            raise ValueError("deck 必須是 8 張卡名的陣列或 null")
        deck = validate_deck(deck, root=root, cards_path=cards_path)
    return {
        "policy_weights": policy_weights,
        "temperature": float(temperature),
        "deck": deck,
    }


def write_play_config(
    config: dict,
    path: Path | str | None = None,
    *,
    root: Path | str | None = None,
) -> dict:
    data = {
        "policy_weights": config.get("policy_weights"),
        "temperature": float(config.get("temperature", 0.0)),
        "deck": None if config.get("deck") is None else [str(name) for name in config["deck"]],
    }
    target = play_config_path(path, root=root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def load_play_config(
    path: Path | str | None = None,
    *,
    root: Path | str | None = None,
    cards_path: Path | str | None = None,
    create: bool = True,
) -> dict:
    """不存在就用預設值並建立；存在就驗證欄位與牌組。"""
    target = play_config_path(path, root=root)
    if not target.is_file():
        config = default_play_config()
        if create:
            write_play_config(config, target, root=root)
        return config
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{target} 無法解析：{exc}") from exc
    return normalize_play_config(raw, root=root, cards_path=cards_path)


def update_deck(
    deck_input,
    path: Path | str | None = None,
    *,
    root: Path | str | None = None,
    cards_path: Path | str | None = None,
) -> dict:
    config = load_play_config(path, root=root, cards_path=cards_path)
    if deck_input is None or (isinstance(deck_input, str) and not deck_input.strip()):
        config["deck"] = None
    else:
        config["deck"] = validate_deck(deck_input, root=root, cards_path=cards_path)
    return write_play_config(config, path, root=root)


def policy_weights_arg(config: dict) -> str:
    value = config.get("policy_weights")
    return DEFAULT_POLICY_WEIGHTS if value is None or value == "best" else str(value)


def build_run_live_command(
    config: dict,
    mode: str,
    *,
    root: Path | str | None = None,
    timestamp: str | None = None,
) -> list[str]:
    root_path = _root(root)
    config = dict(config)
    follow = False
    if config.get("policy_weights") == "best":
        from cr_agent.policy.trained_model import read_adopted

        # 不用 best.pt：對戰程式開著它時，訓練程式換檔會失敗而中止。
        adopted = read_adopted(root_path / TRAIN_OUT)
        if adopted is not None:
            selected = adopted.path.relative_to(root_path)
        else:
            selected = Path(TRAIN_BASE) if (root_path / TRAIN_BASE).is_file() else None
        if selected:
            follow = True
            config["policy_weights"] = selected.as_posix()
        else:
            config["policy_weights"] = DEFAULT_POLICY_WEIGHTS
            config["temperature"] = 0.0
            print("找不到訓練模型或起始模型，改用官方 everlight；已將溫度設為 0。", flush=True)
    command = python_command() + [
        "scripts/run_live.py",
        "--mode",
        mode,
        "--policy",
        "firstlight",
        "--window-title",
        WINDOW_TITLE,
        "--capture",
        "mumu",
    ]
    if mode == "live":
        command += ["--driver", "mumu"]
    detector = detector_in_use(root_path)
    if detector is not None:
        command += ["--detector", detector.as_posix()]
    command += [
        "--firstlight-weights",
        policy_weights_arg(config),
        "--temperature",
        f"{float(config.get('temperature', 0.0)):g}",
    ]
    if follow:
        command += ["--follow-training", TRAIN_OUT.as_posix(), "--deck-training", DECK_TRAIN_OUT.as_posix()]
    deck = config.get("deck")
    if deck:
        command += ["--deck", ",".join(str(name) for name in deck)]
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_log = (Path("runs") / "live" / stamp / "metrics.jsonl").as_posix()
    command += ["--metrics-log", metrics_log]
    return command


def build_train_command(
    hours: float = 8.0,
    *,
    out: Path | str | None = None,
) -> list[str]:
    out_value = TRAIN_OUT.as_posix() if out is None else str(out)
    return python_command() + [
        "scripts/train_lookahead.py",
        "--out",
        out_value,
        "--base",
        TRAIN_BASE,
        "--hours",
        f"{float(hours):g}",
        "--states-per-round", "10000",
        "--options", "8",
        "--repeats", "1",
        "--horizon", "60",
        "--mark", "60",
        "--value-minutes", "8",
        "--pairs", "200",
    ]


def _normalize_path(value: str | Path, root: Path) -> str:
    path = Path(str(value).strip().strip('"').strip("'"))
    if not path.is_absolute():
        path = root / path
    return os.path.normcase(str(path.resolve()))


def command_targets_train_out(cmdline: str | None, out: Path | str, *, root: Path | str | None = None) -> bool:
    if not cmdline or "train_lookahead.py" not in str(cmdline).lower():
        return False
    root_path = _root(root)
    match = TRAIN_OUT_ARG_RE.search(str(cmdline))
    if match:
        value = next(group for group in match.groups() if group is not None)
    else:
        value = TRAIN_OUT.as_posix()
    return _normalize_path(value, root_path) == _normalize_path(out, root_path)


def list_process_commands() -> list[tuple[int, str]]:
    """列出目前程序的 (pid, 命令列)。讀不到就回空清單，不影響啟動。"""
    if os.name != "nt":
        try:
            result = subprocess.run(
                ["ps", "-eo", "pid=,args="],
                capture_output=True,
                text=True,
                timeout=20,
            )
        except Exception:
            return []
        found: list[tuple[int, str]] = []
        for line in result.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            try:
                found.append((int(parts[0]), parts[1]))
            except ValueError:
                continue
        return found
    script = (
        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
        "Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return []
    if result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        data = json.loads(result.stdout)
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    found = []
    for row in data:
        if not isinstance(row, dict):
            continue
        pid = row.get("ProcessId")
        cmdline = row.get("CommandLine")
        if pid is None or not cmdline:
            continue
        try:
            found.append((int(pid), str(cmdline)))
        except (TypeError, ValueError):
            continue
    return found


def find_running_trainer(
    out: Path | str | None = None,
    *,
    processes: list[tuple[int, str]] | None = None,
    root: Path | str | None = None,
) -> int | None:
    """同一個 --out 的 train_lookahead.py 已在跑就回傳 PID。"""
    target = TRAIN_OUT if out is None else out
    entries = list_process_commands() if processes is None else processes
    current = os.getpid()
    for pid, cmdline in entries:
        if pid == current:
            continue
        if command_targets_train_out(cmdline, target, root=root):
            return pid
    return None


SHELL_RE = re.compile(r'^"?[^"]*?\b(?:bash|sh|powershell|pwsh|cmd|rg|grep|findstr)(?:\.exe)?"?(?:\s|$)', re.IGNORECASE)
TRAINING_RE = re.compile(
    r'(?:^|[\s/\\"])(?:train_lookahead|train_overnight|train_ppo)\.py(?=\s|"|$)'
    r"|(?:^|\s)training\.crforge_rl\.(?:train_ppo|arena)(?=\s|$)", re.IGNORECASE)


def find_any_training(processes: list[tuple[int, str]] | None = None) -> int | None:
    """任何模擬訓練或正式比較正在跑就回傳 PID。兩個訓練同時跑會用光記憶體。"""
    entries = list_process_commands() if processes is None else processes
    for pid, line in entries:
        if pid != os.getpid() and not SHELL_RE.match(line) and TRAINING_RE.search(line):
            return pid
    return None


def read_eval_summary(path: Path | str, *, read_text=None) -> dict:
    """讀 evaluation JSON；不載入任何模型。"""
    data = json.loads(read_text(Path(path)) if read_text else Path(path).read_text(encoding="utf-8"))
    cells = data.get("results") if isinstance(data, dict) else None
    if not isinstance(cells, list) or not cells:
        cells = [data] if isinstance(data, dict) else []
    games = wins = losses = draws = 0
    intervals: list[list[float]] = []
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        if cell.get("games") is not None:
            games += int(cell.get("games") or 0)
        else:
            games += int(cell.get("valid_games") or 0)
        wins += int(cell.get("wins") or 0)
        losses += int(cell.get("losses") or 0)
        draws += int(cell.get("draws") or 0)
        interval = cell.get("win_rate_paired_bootstrap_95")
        if (
            isinstance(interval, (list, tuple))
            and len(interval) == 2
            and all(isinstance(value, (int, float)) for value in interval)
        ):
            intervals.append([float(interval[0]), float(interval[1])])
    valid = wins + losses + draws
    win_rate = wins / valid if valid else None
    ci95 = None
    if len(intervals) == 1:
        ci95 = intervals[0]
    elif len(intervals) > 1:
        ci95 = [min(item[0] for item in intervals), max(item[1] for item in intervals)]
    return {
        "file": Path(path).name,
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": win_rate,
        "ci95": ci95,
    }


def _eval_sort_key(path: Path):
    match = EVAL_FILE_RE.match(path.name)
    if match:
        return (0, int(match.group(2)), path.name)
    return (1, 0, path.name)


def training_status(out: Path | str | None = None, *, root: Path | str | None = None, read_text=None) -> dict:
    read = read_text or (lambda path: path.read_text(encoding="utf-8"))
    root_path = _root(root)
    base = Path(out) if out is not None else root_path / TRAIN_OUT
    resolved_base = base.resolve()
    try:
        display = str(base) if out is not None and root is None else resolved_base.relative_to(root_path.resolve()).as_posix()
    except ValueError:
        display = str(base)
    state = {}
    try:
        state = json.loads(read(base / "state.json"))
        if not isinstance(state, dict):
            state = {}
    except (OSError, ValueError):
        pass
    iteration, updated = state.get("round"), None
    log = base / "supervisor.log"
    log_last = None
    if log.is_file():
        try:
            updated = datetime.fromtimestamp(log.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            log_last = next((line.strip() for line in reversed(read(log).splitlines())
                             if line.strip()), None)
        except OSError:
            pass
    evals: list[dict] = []
    if base.is_dir():
        paths = [path for path in base.glob("eval-*.json") if EVAL_FILE_RE.fullmatch(path.name)]
        for path in sorted(paths, key=_eval_sort_key):
            try:
                item = read_eval_summary(path, read_text=read_text)
                item["kind"] = "目前最佳" if path.name.startswith("eval-best-") else "起始模型"
                item["accepted"] = None
                if item["kind"] == "目前最佳":
                    data = json.loads(read(path))
                    cells = data.get("results", [])
                    item["accepted"] = next((cell.get("accepted") for cell in cells if isinstance(cell, dict)), None)
                evals.append(item)
            except Exception as exc:
                evals.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
    decisions = {EVAL_FILE_RE.match(item["file"]).group(2): item["accepted"]
                 for item in evals if "error" not in item and item["kind"] == "目前最佳"}
    for item in evals:
        if "error" not in item and item["kind"] == "起始模型":
            match = EVAL_FILE_RE.match(item["file"])
            item["accepted"] = decisions.get(match.group(2))
    rounds = []
    if base.is_dir():
        for path in sorted(base.glob("round-*/policy.metrics.json")):
            try:
                rounds.append({"round": int(path.parent.name.removeprefix("round-")),
                               "metrics": json.loads(read(path))})
            except (OSError, ValueError):
                continue
    return {"out": display, "iteration": iteration, "updated": updated, "evals": evals,
             "stage": state.get("stage"), "best_round": state.get("best_round"), "rounds": rounds,
             "log_last": log_last, "seconds_per_state": state.get("seconds_per_state")}


def _format_percent(value: float | None) -> str:
    return "無" if value is None else f"{value * 100:.1f}%"


def format_training_status(status: dict) -> list[str]:
    lines = [
        f"訓練目錄：{status['out']}",
        f"目前輪數：{'無' if status['iteration'] is None else status['iteration']}",
        f"最近一輪時間：{status['updated'] or '無'}",
        f"目前階段：{STAGE_NAMES.get(status.get('stage'), '尚無狀態資料')}",
        f"目前採用：第 {status.get('best_round', '無')} 輪",
    ]
    if status.get("log_last"):
        lines.append(f"最新紀錄：{status['log_last']}")
    if not status["evals"]:
        lines.append("評估檔：尚無 eval-best-*.json 或 eval-base-*.json")
    for item in status["evals"]:
        if "error" in item:
            lines.append(f"{item['file']}：讀取失敗（{item['error']}）")
            continue
        interval = item.get("ci95")
        if isinstance(interval, (list, tuple)) and len(interval) == 2:
            ci_text = f"[{_format_percent(interval[0])}, {_format_percent(interval[1])}]"
        else:
            ci_text = "無"
        match = EVAL_FILE_RE.match(item["file"])
        adoption = ("；本輪結果" + ("已採用" if item["accepted"] else "未採用")) if item.get("accepted") is not None else ""
        lines.append(f"第 {match.group(2)} 輪對{item['kind']}：局數 {item['games']} "
                     f"（勝 {item['wins']} 敗 {item['losses']} 和 {item['draws']}）"
                     f"勝率 {_format_percent(item['win_rate'])}，95% 區間 {ci_text}{adoption}")
    for item in status.get("rounds", []):
        epochs = item["metrics"].get("epochs", [])
        latest = epochs[-1] if epochs else {}
        holdout = latest.get("holdout", {})
        improvement = holdout.get("improvement_mean")
        lines.append(f"第 {item['round']} 輪學習：{holdout.get('states', 0)} 個留出局面，"
                     f"平均改善 {improvement:.3f}" if isinstance(improvement, (int, float))
                     else f"第 {item['round']} 輪學習：紀錄已建立，尚無完整留出結果")
    return lines


def run_command(command: list[str], *, root: Path | str | None = None) -> int:
    root_path = _root(root)
    print("執行：" + format_command(command), flush=True)
    try:
        process = subprocess.Popen(command, cwd=str(root_path))
    except OSError as exc:
        print(f"無法啟動：{exc}", flush=True)
        return 1
    try:
        return int(process.wait())
    except KeyboardInterrupt:
        print("\n中斷，等待子程序結束...", flush=True)
        try:
            return int(process.wait(timeout=10))
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return 0


def play_command(mode: str, *, root: Path | str | None = None, timestamp: str | None = None) -> list[str]:
    config = load_play_config(root=root)
    return build_run_live_command(config, mode, root=root, timestamp=timestamp)


def print_training_status(out: Path | str | None = None, *, root: Path | str | None = None) -> None:
    for line in format_training_status(training_status(out, root=root)):
        print(line, flush=True)


def _ask_hours(input_fn=input) -> float:
    text = input_fn("訓練時數（預設 8）：").strip()
    if not text:
        return 8.0
    try:
        hours = float(text)
    except ValueError as exc:
        raise ValueError("時數必須是數字") from exc
    if hours <= 0:
        raise ValueError("時數必須大於 0")
    return hours


def _run_or_refuse_training(hours: float, *, root: Path | str | None = None) -> int:
    pid = find_running_trainer(TRAIN_OUT, root=root)
    if pid is not None:
        print(f"已有 train_lookahead.py 正在對同一個 --out 執行（PID {pid}），拒絕重複啟動。", flush=True)
        return 1
    if pid := find_any_training():
        print(f"已有其他模擬訓練或正式比較在執行（PID {pid}），兩個同時跑會用光記憶體，拒絕啟動。", flush=True)
        return 1
    return run_command(build_train_command(hours), root=root)


def _set_deck_interactive(input_fn=input, *, root: Path | str | None = None) -> None:
    try:
        config = load_play_config(root=root)
    except ValueError as exc:
        print(f"設定錯誤：{exc}", flush=True)
        return
    current = "自動辨識" if not config.get("deck") else ", ".join(config["deck"])
    print(f"目前牌組：{current}", flush=True)
    try:
        text = input_fn("請輸入 8 張卡名（逗號或空白分隔；直接 Enter 改回自動辨識）：")
    except (EOFError, KeyboardInterrupt):
        print()
        return
    try:
        updated = update_deck(text, root=root)
    except ValueError as exc:
        print(f"牌組錯誤：{exc}", flush=True)
        return
    if updated["deck"] is None:
        print("已改回自動辨識。", flush=True)
    else:
        print("已儲存牌組：" + ", ".join(updated["deck"]), flush=True)


def _warn_training_for_play(*, root=None, input_fn=input, allow_prompt=True) -> bool:
    pid = find_running_trainer(TRAIN_OUT, root=root)
    if pid is None:
        return True
    message = "訓練正在使用顯示卡，兩個同時跑會變慢，建議先停訓練。"
    print(message, flush=True)
    if not allow_prompt:
        return True
    try:
        return input_fn("仍要繼續實戰嗎？[y/N] ").strip().lower() in ("y", "yes", "是")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def interactive_menu(*, root: Path | str | None = None, input_fn=input) -> int:
    while True:
        print()
        print("皇室戰爭 AI 啟動選單")
        print("  1 實戰")
        print("  2 只看不點")
        print("  3 繼續訓練")
        print("  4 看訓練成績")
        print("  5 設定牌組")
        print("  0 離開")
        try:
            choice = input_fn("請選擇 [0-5]：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice in ("", "0"):
            return 0
        if choice in ("1", "2"):
            mode = "live" if choice == "1" else "dry-run"
            if mode == "live" and not _warn_training_for_play(root=root, input_fn=input_fn):
                continue
            try:
                command = play_command(mode, root=root)
            except ValueError as exc:
                print(f"設定錯誤：{exc}", flush=True)
                continue
            print(PLAY_TIP, flush=True)
            try:
                input_fn("準備好後按 Enter 開始（Ctrl+C 取消）...")
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            run_command(command, root=root)
            continue
        if choice == "3":
            try:
                hours = _ask_hours(input_fn)
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            except ValueError as exc:
                print(f"時數錯誤：{exc}", flush=True)
                continue
            _run_or_refuse_training(hours, root=root)
            continue
        if choice == "4":
            print_training_status(root=root)
            continue
        if choice == "5":
            _set_deck_interactive(input_fn, root=root)
            continue
        print("無效選項，請輸入 0 到 5。", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="皇室戰爭 AI 啟動選單（不帶子命令時進入互動選單）。")
    subparsers = parser.add_subparsers(dest="command")
    for name in ("play", "watch", "status", "deck"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--print-command", action="store_true", help="只印出將執行的命令。")
        if name == "play":
            sub.add_argument("--yes", action="store_true", help="略過訓練期間的實戰提醒。")
    train = subparsers.add_parser("train")
    train.add_argument("--hours", type=float, default=None, help="訓練時數，預設 8。")
    train.add_argument("--print-command", action="store_true", help="只印出將執行的命令。")
    subparsers.add_parser("ui", help="開啟桌面啟動器。")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["ui"]:
        if "--read-only" in arguments:
            sys.dont_write_bytecode = True
        if __package__:
            from . import launcher_ui
        else:
            import launcher_ui
        return launcher_ui.main(arguments[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        return interactive_menu()
    if args.command in ("play", "watch"):
        mode = "live" if args.command == "play" else "dry-run"
        if mode == "live" and not _warn_training_for_play(
            allow_prompt=not getattr(args, "yes", False) and sys.stdin.isatty()):
            return 1
        try:
            command = play_command(mode)
        except ValueError as exc:
            raise SystemExit(f"設定錯誤：{exc}") from exc
        if args.print_command:
            print(format_command(command))
            return 0
        print(PLAY_TIP, flush=True)
        return run_command(command)
    if args.command == "train":
        if args.hours is not None and args.hours <= 0:
            parser.error("--hours 必須大於 0")
        if args.print_command:
            hours = 8.0 if args.hours is None else args.hours
            print(format_command(build_train_command(hours)))
            return 0
        hours = args.hours
        if hours is None:
            try:
                hours = _ask_hours()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            except ValueError as exc:
                print(f"時數錯誤：{exc}", flush=True)
                return 1
        return _run_or_refuse_training(hours)
    if args.command == "status":
        if args.print_command:
            print("狀態查詢直接讀取 runs/crforge/lookahead_v1，不執行外部命令。")
            return 0
        print_training_status()
        return 0
    if args.command == "deck":
        if args.print_command:
            print("牌組設定直接讀寫 configs/play.json，不執行外部命令。")
            return 0
        _set_deck_interactive()
        return 0
    parser.error(f"未知子命令：{args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
