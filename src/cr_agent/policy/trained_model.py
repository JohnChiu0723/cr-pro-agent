"""找出訓練迴圈目前採用的模型，並在兩局之間換成更新的版本。

只讀 state.json 與 round-N/policy.pt。best.pt 會被訓練程式原地換檔，Windows 上只要有人
開著它，換檔就會失敗而中止訓練；round-N/policy.pt 產生後不再變動。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

POLL_S = 5.0
LIVE_MODELS = Path("runs") / "crforge" / "live_models.json"


@dataclass(frozen=True)
class TrainedModel:
    round: int
    path: Path
    win_rate: float | None = None  # 驗收時對前一個採用版本的勝率
    card_level: float | None = None  # 訓練時看得到塔等級的版本才有：自己 8 張牌的平均等級


def read_adopted(out: str | Path) -> TrainedModel | None:
    """訓練迴圈驗收後採用的那一輪。還沒有可用版本時回 None。"""
    out = Path(out)
    try:
        number = json.loads((out / "state.json").read_text(encoding="utf-8"))["best_round"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if type(number) is not int or number < 0:
        return None
    path = out / f"round-{number}" / "policy.pt"
    if not path.is_file():
        return None
    try:
        report = json.loads((out / f"eval-best-{number}.json").read_text(encoding="utf-8"))
        win_rate = float(report["results"][0]["win_rate"])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        win_rate = None
    # view.json 的 card_levels：沒有這個檔，代表這一版訓練時塔一律是 11 級。壞掉就不用這一版，免得餵錯。
    view, card_level = path.with_name("view.json"), None
    if view.is_file():
        try:
            levels = json.loads(view.read_text(encoding="utf-8"))["card_levels"]
            card_level = sum(levels) / len(levels)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            return None
    return TrainedModel(number, path, win_rate, card_level)


def _deck_of(folder: str | Path) -> set[str]:
    return set(json.loads((Path(folder) / "state.json").read_text(encoding="utf-8")).get("deck") or ())


def training_for(deck, general: str | Path, special: str | Path | None, models: list[dict] = ()) -> Path:
    """這副牌有現用版本（live_models）就用它，再來是專練的目錄，否則用通用的。目錄的 state.json 用 deck 寫明是哪 8 張。"""
    for folder in (*(entry["folder"] for entry in models), special):
        if folder is not None and deck and read_adopted(folder) is not None and _deck_of(folder) == set(deck):
            return Path(folder)
    return Path(general)


def read_last_deck(path: str | Path) -> tuple[str, ...]:
    """上次認出的 8 張牌；沒有紀錄或讀不懂就回空的。"""
    try:
        deck = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    return tuple(deck) if isinstance(deck, list) and len(deck) == 8 else ()


def live_models(root: str | Path) -> list[dict]:
    """各牌組現用的出牌版本，寫在主資料夾的 LIVE_MODELS；自動對戰（工作樹）和「啟動」都讀它，換版只改這裡。

    每一項：folder（訓練目錄，相對於主資料夾，state.json 寫明是哪 8 張）、sha256（前 16 碼）、
    full_view、lead_tower_up。指定的版本不見或內容不符就報錯，不默默換成別的版本。
    """
    root = Path(root).resolve()
    main = root.parents[2] if root.parent.name == "worktrees" and root.parents[1].name == ".claude" else root
    chosen = main / LIVE_MODELS
    if not chosen.is_file():
        return []
    entries = json.loads(chosen.read_text(encoding="utf-8"))["models"]
    for entry in entries:
        folder = entry["folder"] = main / entry["folder"]
        adopted = read_adopted(folder)
        if adopted is None or len(_deck_of(folder)) != 8:
            raise FileNotFoundError(f"{chosen} 指定的出牌版本不存在或不完整：{folder}")
        if (found := file_id(adopted.path)) != entry["sha256"]:
            raise ValueError(f"{adopted.path} 的內容是 {found}，{chosen} 寫的是 {entry['sha256']}")
    return entries


def live_options(path: str | Path, models: list[dict]) -> dict:
    """這一個模型實戰時要開的選項。用檔案內容認，換了模型就自動不套用。"""
    if not models or not Path(path).is_file():
        return {}
    found = file_id(path)
    return next((entry for entry in models if entry["sha256"] == found), {})


def file_id(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def describe_model(policy, path: str | Path, trained: TrainedModel | None = None) -> dict:
    """實際載入的模型：讀的是記憶體裡的網路，不是設定檔寫的值。"""
    adapter = getattr(getattr(policy, "net", None), "play_adapter", None)
    row = {
        "kind": "model",
        "path": str(path),
        "sha256": file_id(path),
        "round": None if trained is None else trained.round,
        "win_rate": None if trained is None else trained.win_rate,
        "adapter": adapter is not None,
        "temperature": getattr(policy, "temperature", None),
    }
    if adapter is not None:
        row["adapter_scale"] = round(float(adapter.scale), 4)
        row["adapter_support"] = round(float(adapter.support), 4)
    return row


def format_model(row: dict) -> str:
    source = "指定權重" if row["round"] is None else f"第 {row['round']} 輪訓練版"
    rate = "" if row["win_rate"] is None else f"，驗收勝率 {row['win_rate']:.1%}"
    adapter = "有" if row["adapter"] else "無"
    return f"已載入模型：{source}{rate}，修正模組：{adapter}，溫度 {row['temperature']:g}，{row['path']}（{row['sha256']}）"


class ModelFollower:
    """不在對戰時才檢查；新版在背景載入，載好後由主迴圈換上。"""

    def __init__(self, out: str | Path, load: Callable[[Path], object], current: TrainedModel | None = None) -> None:
        self.out = Path(out)
        self.current = current
        self._load = load
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="model-load")
        self._job: tuple[TrainedModel, Future] | None = None
        self._next_poll = 0.0
        self._stamp: int | None = None

    def follow(self, out: str | Path) -> None:
        """改跟另一個訓練目錄，下次檢查時載入它採用的版本。"""
        if Path(out) != self.out:
            self.out, self._job, self._stamp, self._next_poll = Path(out), None, None, 0.0

    def poll(self, now: float) -> tuple[TrainedModel, object] | None:
        """有新模型可換時回傳 (版本, policy)。載入失敗就留在原版，等下次 state.json 變動再試。"""
        if self._job is not None:
            trained, job = self._job
            if not job.done():
                return None
            self._job = None
            error = job.exception()
            if error is not None:
                print(f"第 {trained.round} 輪模型載入失敗，繼續用原本的模型：{error}", flush=True)
                return None
            self.current = trained
            return trained, job.result()
        if now < self._next_poll:
            return None
        self._next_poll = now + POLL_S
        try:
            stamp = (self.out / "state.json").stat().st_mtime_ns
        except OSError:
            return None
        if stamp == self._stamp:
            return None
        trained = read_adopted(self.out)
        if trained is None:
            return None
        self._stamp = stamp
        if self.current is None or trained.path != self.current.path:
            print(f"改用 {self.out.name} 第 {trained.round} 輪模型，背景載入中。", flush=True)
            self._job = (trained, self._pool.submit(self._load, trained.path))
        return None

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
