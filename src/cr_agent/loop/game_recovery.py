"""把遊戲帶回大廳：重開遊戲，必要時連模擬器一起開。

不去猜陌生彈窗上的按鈕，因為可能點到購買。重開遊戲對各種卡住都一樣有效。
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

PACKAGE = "com.supercell.clashroyale"


class RecoveryError(RuntimeError):
    pass


class GameControl:
    def __init__(self, manager: Path, index: int, *, run=subprocess.run,
                 clock=time.monotonic, sleep=time.sleep) -> None:
        self.manager, self.index = str(manager), int(index)
        self._run, self._clock, self._sleep = run, clock, sleep

    def _call(self, *args: str) -> str:
        try:
            result = self._run([self.manager, *args], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RecoveryError(f"MuMuManager {' '.join(args)} 失敗：{exc}") from exc
        return (result.stdout or b"").decode("utf-8", errors="replace")

    def _json(self, *args: str) -> dict:
        try:
            data = json.loads(self._call(*args))
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def android_running(self) -> bool:
        return self._json("info", "-v", str(self.index)).get("is_android_started") is True

    def game_in_front(self) -> bool:
        info = self._json("control", "-v", str(self.index), "app", "info", "-i")
        return info.get("active") == PACKAGE

    def _wait(self, condition, timeout_s: float, what: str) -> None:
        end = self._clock() + timeout_s
        while not condition():
            if self._clock() >= end:
                raise RecoveryError(f"等不到{what}（{timeout_s:.0f} 秒）")
            self._sleep(3)

    def restart_game(self) -> None:
        """只動指定的那一台模擬器，不碰其他台。"""
        if not self.android_running():
            self._call("control", "-v", str(self.index), "launch")
            self._wait(self.android_running, 180, "模擬器啟動")
        app = ("control", "-v", str(self.index), "app")
        self._call(*app, "close", "-pkg", PACKAGE)
        self._sleep(3)
        self._call(*app, "launch", "-pkg", PACKAGE)
        self._wait(self.game_in_front, 60, "遊戲開啟")
