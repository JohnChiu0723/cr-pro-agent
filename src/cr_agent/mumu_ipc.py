"""MuMu SDK 探測及擷取／觸控共用的同步 IPC 連線。"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path

from cr_agent.perception.capture import BASE_HEIGHT, BASE_WIDTH

DISPLAY = 0
DLL_NAME = "external_renderer_ipc.dll"
MANAGER = Path("nx_main/MuMuManager.exe")


class MumuError(RuntimeError):
    pass


class _CallError(MumuError):
    pass


def _find_root(override: str | Path | None) -> Path:
    if override is not None:
        root = Path(override).expanduser().resolve()
        if not (root / MANAGER).is_file():
            raise MumuError(f"--mumu-root 指定的目錄找不到 MuMuManager.exe：{root}")
        return root

    from cr_agent.exec.input_driver import running_mumu_executables

    for executable in running_mumu_executables():
        for parent in Path(executable).parents:
            if (parent / MANAGER).is_file():
                return parent
    for env, default in (("ProgramFiles", r"C:\Program Files"), ("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        base = Path(os.environ.get(env, default)) / "Netease"
        for root in sorted(base.glob("MuMu*")):
            if (root / MANAGER).is_file():
                return root
    raise MumuError("找不到 MuMu 模擬器。請先開啟 MuMu，或用 --mumu-root 指定安裝目錄。")


def select_instance(data, window_title: str = "", index: int | None = None) -> tuple[int, str]:
    """挑選已啟動 Android 的實例，不碰 Windows 視窗。"""
    if not isinstance(data, dict) or any(not isinstance(row, dict) for row in data.values()):
        raise MumuError("MuMuManager 回傳的實例清單格式不符。")
    try:
        running = {
            int(row.get("index", key)): row
            for key, row in data.items()
            if row.get("is_android_started") is True
        }
    except (TypeError, ValueError) as exc:
        raise MumuError("MuMuManager 回傳的實例編號無效。") from exc
    if index is not None and index not in running:
        raise MumuError(f"MuMu 實例 {index} 未啟動或不存在，請確認 --mumu-index。")
    if not running:
        raise MumuError("目前沒有已啟動的 MuMu 實例。請先開啟 MuMu 並等 Android 啟動。")
    if index is None:
        if len(running) == 1:
            index = next(iter(running))
        else:
            title = (window_title or "").casefold()
            matches = [i for i, row in running.items() if title and title in str(row.get("name", "")).casefold()]
            if len(matches) != 1:
                names = "、".join(f"{i}: {row.get('name') or '未命名'}" for i, row in sorted(running.items()))
                raise MumuError(f"有多個已啟動的 MuMu 實例：{names}。請用 --mumu-index 指定。")
            index = matches[0]
    return index, str(running[index].get("android_version") or "")


def discover_mumu(root=None, window_title: str = "", index: int | None = None) -> tuple[Path, int, Path]:
    root = _find_root(root)
    try:
        result = subprocess.run(
            [str(root / MANAGER), "info", "-v", "all"],
            capture_output=True, check=True, timeout=10,
        )
        data = json.loads(result.stdout.decode("utf-8-sig"))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise MumuError(f"無法取得 MuMu 實例清單，請確認 MuMu 已正常啟動：{exc}") from exc
    index, version = select_instance(data, window_title, index)
    if version and all(c in "0123456789." for c in version) and version.strip("."):
        versioned = root / "nx_device" / version / "shell" / "sdk" / DLL_NAME
        if versioned.is_file():
            return root, index, versioned
    fallback = root / "nx_main" / "sdk" / DLL_NAME
    if fallback.is_file():
        return root, index, fallback
    raise MumuError(f"找不到 MuMu 擷取／觸控 DLL（{DLL_NAME}）：{root}")


def load_mumu(root=None, window_title: str = "", index: int | None = None) -> MumuConnection:
    root, index, path = discover_mumu(root, window_title, index)
    integer = ctypes.c_int
    ptr = ctypes.POINTER(integer)
    signatures = {
        "nemu_connect": ([ctypes.c_wchar_p, integer], integer),
        "nemu_disconnect": ([integer], None),
        "nemu_capture_display": ([integer, integer, integer, ptr, ptr, ctypes.c_void_p], integer),
        "nemu_input_event_touch_down": ([integer, integer, integer, integer], integer),
        "nemu_input_event_touch_up": ([integer, integer], integer),
    }
    fallback = root / "nx_main" / "sdk" / DLL_NAME
    candidates = [path]
    if fallback != path and fallback.is_file():
        candidates.append(fallback)
    errors = []
    for candidate in candidates:
        try:
            dll = ctypes.CDLL(str(candidate))
            for name, (argtypes, restype) in signatures.items():
                fn = getattr(dll, name)
                fn.argtypes, fn.restype = argtypes, restype
        except (OSError, AttributeError) as exc:
            errors.append(f"{candidate}（{exc}）")
        else:
            return MumuConnection(root, index, dll)
    raise MumuError("MuMu SDK 無法載入或不支援擷取／觸控：" + "；".join(errors))


class MumuConnection:
    def __init__(self, root: str | Path, index: int, dll) -> None:
        self.root = str(root)
        self.index = index
        self.dll = dll
        self._handle = None
        self._width, self._height = ctypes.c_int(), ctypes.c_int()

    def _connect(self) -> None:
        if self._handle is not None:
            return
        handle = self.dll.nemu_connect(self.root, self.index)
        if handle <= 0:
            raise _CallError(f"nemu_connect 回傳 {handle}，請確認實例已啟動")
        self._handle = handle
        self._capture(0, None)

    def _capture(self, size: int, buffer: int | None) -> None:
        code = self.dll.nemu_capture_display(
            self._handle, DISPLAY, size, ctypes.byref(self._width), ctypes.byref(self._height), buffer,
        )
        width, height = self._width.value, self._height.value
        if (code == 0 or width > 0 and height > 0) and (width, height) != (BASE_WIDTH, BASE_HEIGHT):
            raise MumuError(f"MuMu 遊戲解析度是 {width}×{height}，請設成 {BASE_WIDTH}×{BASE_HEIGHT}。")
        if code != 0:
            raise _CallError(f"nemu_capture_display 回傳 {code}")

    def _with_reconnect(self, operation) -> None:
        try:
            for attempt in range(2):
                try:
                    self._connect()
                    if operation is not None:
                        operation()
                    return
                except (OSError, _CallError) as exc:
                    self.close()
                    if attempt:
                        raise MumuError(f"MuMu 實例 {self.index} 重連後仍失敗：{exc}") from exc
        except MumuError:
            self.close()
            raise

    def open(self) -> None:
        self._with_reconnect(None)

    def capture_rgba(self, buffer) -> None:
        self._with_reconnect(lambda: self._capture(buffer.nbytes, buffer.ctypes.data))

    def touch_down(self, x: int, y: int) -> None:
        if self._handle is None:
            raise MumuError("MuMu 尚未連線，無法送出觸控。")
        code = self.dll.nemu_input_event_touch_down(self._handle, DISPLAY, x, y)
        if code != 0:
            raise MumuError(f"MuMu 觸控按下／移動失敗（nemu_input_event_touch_down 回傳 {code}）。")

    def touch_up(self) -> None:
        if self._handle is None:
            return
        code = self.dll.nemu_input_event_touch_up(self._handle, DISPLAY)
        if code != 0:
            raise MumuError(f"MuMu 觸控放開失敗（nemu_input_event_touch_up 回傳 {code}）。")

    def close(self) -> None:
        if self._handle is not None:
            handle, self._handle = self._handle, None
            self.dll.nemu_disconnect(handle)
