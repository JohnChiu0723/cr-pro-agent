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


@dataclass(frozen=True)
class TrainedModel:
    round: int
    path: Path
    win_rate: float | None = None  # 驗收時對前一個採用版本的勝率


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
    return TrainedModel(number, path, win_rate)


def describe_model(policy, path: str | Path, trained: TrainedModel | None = None) -> dict:
    """實際載入的模型：讀的是記憶體裡的網路，不是設定檔寫的值。"""
    adapter = getattr(getattr(policy, "net", None), "play_adapter", None)
    row = {
        "kind": "model",
        "path": str(path),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16],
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
        if self.current is None or trained.round != self.current.round:
            print(f"發現新採用的第 {trained.round} 輪模型，背景載入中。", flush=True)
            self._job = (trained, self._pool.submit(self._load, trained.path))
        return None

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
