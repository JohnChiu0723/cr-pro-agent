"""新版出牌模型的實機驗證：先試打，再和現用版隨機交錯比較，明顯變差就留在舊版。不碰遊戲，只決定下一場用哪一版。

    py -3.12 scripts/live_trial.py next                          # 印出下一場用哪一版（給連打的腳本讀）
    py -3.12 scripts/live_trial.py record <對局資料夾> <角色> <檢查有沒有過 0/1>

過關線（2027-01-02 在任何新版試打之前寫定，看到成績後不改）：
1. 試打 3 場，只看有沒有故障，不看輸贏，也不算進比較。整個過程累計 2 場檢查沒過就不用。
2. 新舊版隨機交錯，各最多 100 場。各滿 30、50、75、100 場時看一次，新版輸到 z < -1.8 就不用。
3. 各 100 場打完，新版勝率最多比舊版低 5 個百分點就換上，不然留舊版。
模擬過這套規則（舊版勝率 42%、每種 4 萬次）：新版其實差 20、10、5 個百分點時，被換上的機率是 1%、23%、50%；
一樣強 76%，強 5 和 10 個百分點 91% 和 98%。所以它擋得住明顯變差，看不出 5 個百分點以內的差別。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cr_agent.policy.trained_model import LIVE_MODELS, file_id, read_adopted  # noqa: E402

SMOKE, MAX_FAULTS = 3, 2
LOOKS, WORSE_Z, MAX_DROP = (30, 50, 75, 100), 1.8, .05
OPTIONS = ("full_view", "lead_tower_up", "plain_own_hand")


def main_folder(root: Path = ROOT) -> Path:
    return root.parents[2] if root.parent.name == "worktrees" and root.parents[1].name == ".claude" else root


def write_json(path: Path, data) -> None:
    """先寫好再換名，別人不會讀到一半。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def deck_of(folder: Path) -> list[str]:
    return sorted(read_json(folder / "state.json", {}).get("deck") or ())


def verdict(games: list[dict]) -> tuple[str, dict]:
    """只看比較階段的場次：(繼續 compare／換上 adopted／不用 rejected, 數字)。"""
    sides = {role: [g["won"] for g in games if g["role"] == role and g["won"] is not None] for role in ("candidate", "current")}
    new, old = sides["candidate"], sides["current"]
    each = min(len(new), len(old))
    numbers = {"candidate": {"matches": len(new), "wins": sum(new)}, "current": {"matches": len(old), "wins": sum(old)}}
    if not each:
        return "compare", numbers
    a, b = sum(new) / len(new), sum(old) / len(old)
    spread = math.sqrt(a * (1 - a) / len(new) + b * (1 - b) / len(old))
    numbers |= {"difference": round(a - b, 4), "difference_95": [round(a - b - 1.96 * spread, 4), round(a - b + 1.96 * spread, 4)]}
    # 只在事先說好的場數看，而且只拿兩邊各自前 each 場，才符合模擬過的誤判率。
    if each in LOOKS and len(new) == len(old):
        middle = (a + b) / 2
        noise = math.sqrt(2 * middle * (1 - middle) / each)
        if noise and (a - b) / noise < -WORSE_Z:
            return "rejected", numbers
        if each == LOOKS[-1]:
            return ("adopted" if a - b >= -MAX_DROP - 1e-9 else "rejected"), numbers
    return "compare", numbers


class Trial:
    def __init__(self, main: Path) -> None:
        self.main, self.folder = main, main / "runs" / "live_loop"
        self.models_path, self.state_path = main / LIVE_MODELS, self.folder / "trial.json"
        self.state = read_json(self.state_path, {"state": "idle"})

    # ---- 檔案 ----

    def models(self) -> list[dict]:
        return read_json(self.models_path)["models"]

    def save(self, **changes) -> None:
        self.state |= changes | {"updated_at": datetime.now().isoformat(timespec="seconds")}
        write_json(self.state_path, self.state)

    def _write_models(self, entries: list[dict]) -> None:
        backup = self.folder / "backup" / f"live_models-{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.models_path, backup)
        write_json(self.models_path, {**read_json(self.models_path), "models": entries})

    def detector(self) -> str:
        path = self.main / "runs" / "detector_real" / "current.json"
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else ""

    # ---- 規則 ----

    def current(self) -> dict:
        """正在用的版本：live_models.json 裡第一個，不含試打中的。"""
        trying = self.state.get("entry", {}).get("sha256") if self.running() else None
        return next(e for e in self.models() if e["sha256"] != trying)

    def running(self) -> bool:
        return self.state["state"] in ("smoke", "compare")

    def problem(self, candidate: dict, current: dict) -> str | None:
        """不能試打的原因。"""
        if candidate.get("passed") is not True:
            return "沒有寫 passed: true（通過模擬考試）"
        folder = self.main / candidate["folder"]
        adopted = read_adopted(folder)
        if adopted is None:
            return f"{candidate['folder']} 裡沒有採用中的模型"
        if (found := file_id(adopted.path)) != candidate["sha256"]:
            return f"檔案內容是 {found}，和寫的 {candidate['sha256']} 不一樣"
        if not adopted.path.with_name("live-check.json").is_file():
            return "沒有 live-check.json，不知道是怎麼練的"
        if deck_of(folder) != deck_of(self.main / current["folder"]):
            return "牌組和現用版不同，要先測每張牌讀不讀得到"
        return None

    def _start_if_new(self) -> None:
        candidate = read_json(self.folder / "candidate.json")
        if not candidate or self.running():
            return
        # 打過的版本不重打；還沒開打就被擋下的（refused）每次都再看一次，補好檔案就會開始。
        if self.state["state"] in ("adopted", "rejected") and candidate["sha256"] == self.state["entry"]["sha256"]:
            return
        current = self.current()
        if candidate["sha256"] in {e["sha256"] for e in self.models()}:
            return
        entry = {"folder": Path(candidate["folder"]).as_posix(), "sha256": candidate["sha256"], **{k: candidate.get(k) is True for k in OPTIONS}}
        why = self.problem(candidate, current)
        if why and self.state["state"] == "refused" and (self.state["entry"], self.state["reason"]) == (entry, why):
            return
        self.state = {"state": "refused" if why else "smoke", "reason": why, "entry": entry, "current": current["sha256"],
                      "exam": candidate.get("exam"), "detector": self.detector(), "faults": 0, "games": [],
                      "started_at": datetime.now().isoformat(timespec="seconds")}
        self._save_and_sync() if not why else self.save()

    def _save_and_sync(self, **changes) -> None:
        """先記下要做什麼，再改 live_models.json；中間斷掉，下次 next 會補做完。"""
        self.save(**changes, synced=False)
        self._sync()

    def _sync(self) -> None:
        entry, others = self.state["entry"], [e for e in self.models() if e["sha256"] != self.state["entry"]["sha256"]]
        if self.running():
            wanted = [*others, entry]  # 放最後面：別的程式照樣先選到現用版
        elif self.state["state"] == "adopted":
            kept = [e for e in others if e["sha256"] != self.state["current"]]
            wanted = [entry, *kept]
        else:
            wanted = others
        if wanted != self.models():
            self._write_models(wanted)
        self.save(synced=True)

    def _finish(self, state: str, reason: str) -> None:
        self._save_and_sync(state=state, reason=reason, finished_at=datetime.now().isoformat(timespec="seconds"))

    def _restart(self, reason: str, **changes) -> None:
        self.save(state="smoke", games=[], faults=0, numbers=None, reason=reason,
                  discarded=self.state.get("discarded", 0) + len(self.state["games"]), **changes)

    def next(self) -> tuple[str, dict]:
        """下一場的 (角色, 版本)。"""
        if self.state.get("synced") is False:
            self._sync()
        try:
            self._start_if_new()
        except (KeyError, TypeError, AttributeError, ValueError, OSError) as error:
            # 候選檔寫壞不能害爬盃停下來，照樣用現用版。
            print(f"candidate.json 讀不懂，先不試：{error!r}", file=sys.stderr, flush=True)
        if self.running():
            folder = self.main / self.state["entry"]["folder"]
            adopted = read_adopted(folder)
            if adopted is None or file_id(adopted.path) != self.state["entry"]["sha256"]:
                self._finish("rejected", "試打到一半，模型檔案不見或被改過")
            elif self.detector() != self.state["detector"]:
                # 新辨識和新模型不能同時換，前面的場次不能混著比。
                self._restart("辨識換過，重新開始比", detector=self.detector())
            elif self.current()["sha256"] != self.state["current"]:
                self._restart("現用版被換過，重新開始比", current=self.current()["sha256"])
        current = self.current()
        if not self.running():
            return "current", current
        if self.state["state"] == "smoke":
            return "candidate", self.state["entry"]
        done = [g for g in self.state["games"] if g["stage"] == "compare" and g["won"] is not None]
        sides = [g["role"] for g in done]
        behind = sides.count("candidate") - sides.count("current")
        if behind:
            role = "current" if behind > 0 else "candidate"
        else:  # 每兩場一組，誰先打由模型編號和組數決定，事先就固定
            role = ("candidate", "current")[hashlib.sha256(f"{self.state['entry']['sha256']}:{len(done) // 2}".encode()).digest()[0] % 2]
        return role, self.state["entry"] if role == "candidate" else current

    def record(self, name: str, role: str, ok: bool, outcome: str | None) -> None:
        if not self.running() or any(g["name"] == name for g in self.state["games"]):
            return
        stage = self.state["state"]
        won = {"victory": True, "defeat": False, "draw": False}.get(outcome) if ok else None
        self.state["games"].append({"name": name, "role": role, "stage": stage, "ok": ok, "won": won})
        if role == "candidate" and not ok:
            self.state["faults"] += 1
            if self.state["faults"] >= MAX_FAULTS:
                return self._finish("rejected", f"{MAX_FAULTS} 場檢查沒過")
        if stage == "smoke":
            good = sum(g["ok"] for g in self.state["games"] if g["stage"] == "smoke")
            return self.save(state="compare" if good >= SMOKE else "smoke")
        result, numbers = verdict([g for g in self.state["games"] if g["stage"] == "compare"])
        self.state["numbers"] = numbers
        if result == "compare":
            return self.save()
        self._finish(result, "比完，沒有明顯變差" if result == "adopted" else "實機明顯比舊版差，留在舊版")


def outcome_of(folder: Path) -> str | None:
    path = folder / "matches.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return json.loads(lines[-1]).get("outcome") if lines else None


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    trial = Trial(main_folder())
    if argv[:1] == ["next"]:
        role, entry = trial.next()
        flags = " ".join(flag for key, flag in (("full_view", "--full-view"), ("lead_tower_up", "--lead-tower-up")) if entry.get(key))
        print(role, entry["sha256"], (trial.main / entry["folder"]).as_posix(), flags, sep="\t")
        return 0
    if argv[:1] == ["record"] and len(argv) == 4:
        folder = Path(argv[1])
        before = trial.state["state"]
        trial.record(folder.name, argv[2], argv[3] == "1", outcome_of(folder))
        if trial.state["state"] != before:
            print(f"新版驗證：{before} → {trial.state['state']} {trial.state.get('reason') or ''}", flush=True)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
