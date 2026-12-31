"""常駐觸控。maatouch 走本機轉發的 socket；沒有二進位檔時改 adb shell input。SendInput 走本機滑鼠。"""

from __future__ import annotations

import ctypes
import os
import glob
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import suppress
from ctypes import wintypes
from pathlib import Path

from cr_agent.exec.humanizer import Gesture, TouchSample


# 沒有指定 --adb-serial 時，依序嘗試這些 MuMu 埠。
MUMU_ADB_PORTS = (16384, 7555, 16416, 16448)
MUMU12_ADB = "127.0.0.1:16384"
ADB_SERIAL_HINT = "請確認 MuMu 設置中心已開啟 ADB 調試，並從問題診斷查看 ADB 端口傳入 --adb-serial"
MAATOUCH_REMOTE = "/data/local/tmp/maatouch"
# 按下後先停住，模擬器才把下一動認成拖牌，而不是點一下。
DRAG_PRESS_HOLD_S = 0.040
DRAG_RELEASE_HOLD_S = 0.050
ADB_RELEASE_HOLD_S = 0.060
# adb shell input swipe 太短時，遊戲只會選中卡片、不會把牌放下去。
ADB_SWIPE_MS = 360
LOGICAL_TOUCH_SIZE = (720, 1280)
_WM_SIZE_RE = re.compile(
    r"(override|physical)\s+size:\s*(\d+)\s*x\s*(\d+)",
    re.IGNORECASE,
)
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
# 客戶區頂端是 MuMu 分頁列，內縮後才碰不到縮小／關閉鈕與視窗外。
GAME_TOOLBAR_PX = 40
GAME_INSET_PX = 8
MUMU_PROCESS_NAMES = ("mumunxmain.exe", "mumunxdevice.exe")
DEFAULT_MUMU_ADB_GLOBS = (r"C:\Program Files\Netease\MuMu*\shell\adb.exe",)
# DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
_DPI_CONTEXT_PER_MONITOR_V2 = -4


def enable_dpi_awareness(user32=None) -> None:
    """125%/150% 縮放下，先宣告 per-monitor DPI，GetClientRect / ClientToScreen 才是實體像素。"""
    if user32 is None:
        if sys.platform != "win32":
            return
        user32 = ctypes.windll.user32
        native = True
    else:
        native = False
    context = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if context is not None:
        try:
            if native:
                context.restype = wintypes.BOOL
                context.argtypes = [ctypes.c_void_p]
            if context(ctypes.c_void_p(_DPI_CONTEXT_PER_MONITOR_V2)):
                return
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    aware = getattr(user32, "SetProcessDPIAware", None)
    if aware is not None:
        aware()


def baseline_to_screen(
    px: float,
    py: float,
    client: tuple[float, float, float, float],
    viewport: tuple[float, float, float, float] | None = None,
    base: tuple[float, float] = (720.0, 1280.0),
) -> tuple[float, float]:
    """720×1280 的校正像素，換到客戶區裡的螢幕座標。viewport 是客戶區內先裁掉的工具列。"""
    left, top, right, bottom = client
    if viewport is None:
        crop_left, crop_top, crop_right, crop_bottom = 0.0, 0.0, right - left, bottom - top
    else:
        crop_left, crop_top, crop_right, crop_bottom = viewport
    width = max(float(crop_right) - float(crop_left), 1.0)
    height = max(float(crop_bottom) - float(crop_top), 1.0)
    return (
        float(left) + float(crop_left) + float(px) / float(base[0]) * width,
        float(top) + float(crop_top) + float(py) / float(base[1]) * height,
    )


def virtual_desktop_move_flags() -> int:
    """絕對座標對整個虛擬桌面，不只有主螢幕。雙螢幕才不會被折回主螢幕。"""
    return MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK


def clamp_to_game_client(
    x: float,
    y: float,
    client: tuple[float, float, float, float],
    *,
    toolbar: float = GAME_TOOLBAR_PX,
    inset: float = GAME_INSET_PX,
) -> tuple[float, float]:
    """扣掉頂部工具列後，再內縮一圈。點擊與拖曳都停在這個矩形裡。"""
    left, top, right, bottom = client
    safe_left = float(left) + inset
    safe_top = float(top) + toolbar + inset
    safe_right = float(right) - inset
    safe_bottom = float(bottom) - inset
    if safe_right < safe_left:
        safe_left, safe_right = safe_right, safe_left
    if safe_bottom < safe_top:
        safe_top, safe_bottom = safe_bottom, safe_top
    return (
        min(max(float(x), safe_left), safe_right),
        min(max(float(y), safe_top), safe_bottom),
    )


def screen_point_for_click(
    px: float,
    py: float,
    client: tuple[float, float, float, float],
    viewport: tuple[float, float, float, float] | None = None,
) -> tuple[float, float]:
    x, y = baseline_to_screen(px, py, client, viewport)
    return clamp_to_game_client(x, y, client)


def adb_above_process(exe_path: str) -> str | None:
    """執行檔往上兩層，在該安裝目錄裡找 shell\\adb.exe。

    MuMuNxDevice 常跟 adb 同在 nx_device\\<版本>\\shell；
    MuMuNxMain 則在再上一層，adb 會落在 nx_device\\<版本>\\shell。
    """
    root = Path(exe_path).resolve().parent.parent
    candidates = [
        root / "shell" / "adb.exe",
        root / "adb.exe",
        *sorted(root.glob("*/shell/adb.exe")),
        *sorted(root.glob("*/*/shell/adb.exe")),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def running_mumu_executables() -> list[str]:
    """正在跑的 MuMuNxMain.exe / MuMuNxDevice.exe 完整路徑。先試 psutil，再試 Toolhelp。"""
    found = _mumu_exes_psutil()
    if found:
        return found
    return _mumu_exes_toolhelp()


def _mumu_exes_psutil() -> list[str]:
    try:
        import psutil
    except ImportError:
        return []
    paths: list[str] = []
    try:
        processes = psutil.process_iter(["name", "exe"])
    except (OSError, AttributeError):
        return []
    for proc in processes:
        try:
            info = proc.info
            name = str(info.get("name") or "").lower()
            exe = info.get("exe")
        except (psutil.Error, OSError, AttributeError):
            continue
        if name in MUMU_PROCESS_NAMES and exe:
            paths.append(str(exe))
    return paths


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def _kernel32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _mumu_exes_toolhelp() -> list[str]:
    if sys.platform != "win32":
        return []
    try:
        kernel32 = _kernel32()
        snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    except (AttributeError, OSError):
        return []
    invalid = ctypes.c_void_p(-1).value
    if not snapshot or snapshot == invalid:
        return []

    entry = _PROCESSENTRY32W()
    entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
    paths: list[str] = []
    try:
        walked = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while walked:
            name = entry.szExeFile.lower()
            if name in MUMU_PROCESS_NAMES:
                image = _process_image_path(kernel32, int(entry.th32ProcessID))
                if image:
                    paths.append(image)
            walked = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    except OSError:
        return paths
    finally:
        kernel32.CloseHandle(snapshot)
    return paths


def _process_image_path(kernel32, pid: int) -> str | None:
    process = kernel32.OpenProcess(0x1000, False, pid)
    if not process:
        return None
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buffer))
        ok = kernel32.QueryFullProcessImageNameW(process, 0, buffer, ctypes.byref(size))
        if not ok:
            return None
        return buffer.value or None
    finally:
        kernel32.CloseHandle(process)


def find_mumu_adb(which=None, process_paths=None, install_globs=None) -> str | None:
    """PATH 沒有 adb 時，從正在跑的 MuMu 或預設安裝目錄找出內建 adb.exe。"""
    lookup = shutil.which if which is None else which
    on_path = lookup("adb")
    if on_path:
        return on_path
    if process_paths is None:
        process_paths = running_mumu_executables()
    for exe in process_paths:
        found = adb_above_process(exe)
        if found:
            return found
    patterns = DEFAULT_MUMU_ADB_GLOBS if install_globs is None else install_globs
    for pattern in patterns:
        for match in sorted(glob.glob(pattern)):
            if Path(match).is_file():
                return match
    return None


def resolve_adb(which=None, process_paths=None, install_globs=None) -> str:
    return find_mumu_adb(which, process_paths, install_globs) or "adb"


def focus_window(user32, hwnd) -> None:
    """拖曳前把模擬器拉到前景。已經在前景時 SetForegroundWindow 也不影響後續滑鼠。"""
    if not hwnd:
        return
    show = getattr(user32, "ShowWindow", None)
    if show is not None:
        show(hwnd, 9)
    user32.SetForegroundWindow(hwnd)


def maatouch_binary_present(returncode: int, output: str) -> bool:
    if returncode != 0:
        return False
    text = output.lower()
    if "no such file" in text or "not found" in text:
        return False
    return "maatouch" in text


def adb_swipe_args(
    serial: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    duration_ms: int,
    adb: str = "adb",
) -> list[str]:
    return [
        adb,
        "-s",
        serial,
        "shell",
        "input",
        "swipe",
        str(int(x1)),
        str(int(y1)),
        str(int(x2)),
        str(int(y2)),
        str(max(1, int(duration_ms))),
    ]


def adb_tap_args(serial: str, x: int, y: int, adb: str = "adb") -> list[str]:
    return [adb, "-s", serial, "shell", "input", "tap", str(int(x)), str(int(y))]


def adb_shell_script_args(serial: str, script: str, adb: str = "adb") -> list[str]:
    return [adb, "-s", serial, "shell", script]


def adb_motionevent_script(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    press_hold_s: float = DRAG_PRESS_HOLD_S,
    release_hold_s: float = ADB_RELEASE_HOLD_S,
    steps: int = 4,
) -> str:
    start_x, start_y = int(round(x1)), int(round(y1))
    end_x, end_y = int(round(x2)), int(round(y2))
    count = max(2, int(steps))
    commands = [f"input motionevent DOWN {start_x} {start_y}", f"sleep {press_hold_s:.2f}"]
    for index in range(1, count + 1):
        u = index / float(count)
        px = int(round(start_x + (end_x - start_x) * u))
        py = int(round(start_y + (end_y - start_y) * u))
        commands.append(f"input motionevent MOVE {px} {py}")
    commands.append(f"sleep {release_hold_s:.2f}")
    commands.append(f"input motionevent UP {end_x} {end_y}")
    return "; ".join(commands)


def run_adb(args: list[str], timeout: float = 8.0) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return completed.returncode, f"{completed.stdout or ''}{completed.stderr or ''}"


def online_adb_serials(output: str) -> list[str]:
    """adb devices 裡狀態剛好是 device 的序號。offline、unauthorized 不算。"""
    serials: list[str] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("list of devices"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def is_emulator_serial(serial: str) -> bool:
    """模擬器序號。實體或非 Android 的 adb 裝置（例如 49947c42b49eddb2）不是。"""
    text = serial.strip()
    return text.startswith("emulator-") or text.startswith("127.0.0.1:")


def parse_wm_size(output: str, default: tuple[int, int] = LOGICAL_TOUCH_SIZE) -> tuple[int, int]:
    """讀 wm size。有 Override size 就用它，否則用 Physical size。"""
    override = None
    physical = None
    for match in _WM_SIZE_RE.finditer(output or ""):
        size = (int(match.group(2)), int(match.group(3)))
        if match.group(1).lower() == "override":
            override = size
        else:
            physical = size
    if override is not None:
        return override
    if physical is not None:
        return physical
    return default


def scale_baseline_point(
    x: float,
    y: float,
    device_size: tuple[int, int],
    base: tuple[float, float] = LOGICAL_TOUCH_SIZE,
) -> tuple[int, int]:
    """720×1280 邏輯座標等比例換成裝置實際像素。"""
    width = max(int(device_size[0]), 1)
    height = max(int(device_size[1]), 1)
    return (
        int(round(float(x) * width / float(base[0]))),
        int(round(float(y) * height / float(base[1]))),
    )


def adb_connect_ok(returncode: int, output: str) -> bool:
    del returncode
    text = output.lower()
    return "connected to" in text or "already connected" in text


PREFERRED_EMULATOR = "emulator-5556"


def preferred_emulator_serial(invoke, adb: str = "adb", ports: tuple[int, ...] = MUMU_ADB_PORTS) -> str:
    """線上有 emulator-5556 就用它，否則沿用模擬器優先的挑選。"""
    _code, output = invoke([adb, "devices"])
    if PREFERRED_EMULATOR in online_adb_serials(output):
        return PREFERRED_EMULATOR
    return select_adb_serial(invoke, adb, ports)


def select_adb_serial(invoke, adb: str = "adb", ports: tuple[int, ...] = MUMU_ADB_PORTS) -> str:
    """先挑 emulator-* 或 127.0.0.1:*，跳過排在前面的非 Android 裝置。

    沒有模擬器序號時，才退回清單裡的其他 device；清單是空的就依序 adb connect 常見 MuMu 埠。
    """
    _code, output = invoke([adb, "devices"])
    online = online_adb_serials(output)
    for serial in online:
        if is_emulator_serial(serial):
            return serial
    if online:
        return online[0]
    for port in ports:
        serial = f"127.0.0.1:{port}"
        code, connected = invoke([adb, "connect", serial])
        if adb_connect_ok(code, connected):
            return serial
    raise OSError(f"找不到可用的 MuMu ADB 裝置。{ADB_SERIAL_HINT}")


def encode_maatouch(samples: tuple[TouchSample, ...] | list[TouchSample], to_xy) -> str:
    """minitouch / maatouch：d 按下、m 移動、u 抬起，每個動作後面都要 c 才會送出。"""
    chunks: list[str] = []
    down = False
    for sample in samples:
        x, y = to_xy(sample.x, sample.y)
        if sample.pressed and not down:
            chunks.append(f"d 0 {x} {y} 50\nc\n")
            down = True
        elif sample.pressed and down:
            chunks.append(f"m 0 {x} {y} 50\nc\n")
        elif down and not sample.pressed:
            chunks.append("u 0\nc\n")
            down = False
    if down:
        chunks.append("u 0\nc\n")
    return "".join(chunks)


def to_absolute(
    x: float,
    y: float,
    virtual_origin: tuple[float, float],
    virtual_size: tuple[float, float],
) -> tuple[int, int]:
    origin_x, origin_y = virtual_origin
    width, height = virtual_size
    absolute_x = int(round((x - origin_x) * 65535 / max(width - 1.0, 1.0)))
    absolute_y = int(round((y - origin_y) * 65535 / max(height - 1.0, 1.0)))
    return absolute_x, absolute_y


def _pace(gesture: Gesture, pace: bool, emit, after_down=None, sleep=time.sleep) -> None:
    started = time.perf_counter()
    down = False
    for sample in gesture.samples:
        if pace:
            delay = sample.t_s - (time.perf_counter() - started)
            if delay > 0:
                sleep(delay)
        was_down = down
        emit(sample, was_down)
        if sample.pressed and not was_down and after_down is not None:
            after_down()
        if sample.pressed:
            down = True
        elif was_down and not sample.pressed:
            down = False


class RecordingDriver:
    def __init__(self) -> None:
        self.sent: list[Gesture] = []

    def send(self, gesture: Gesture, pace: bool = False) -> None:
        del pace
        self.sent.append(gesture)

    def close(self) -> None:
        return None


class MaatouchDriver:
    """先連 MuMu 的 ADB。裝置上有 maatouch 就送 minitouch 序列，否則退回 adb shell input。"""

    def __init__(
        self,
        host: str,
        port: int,
        to_device,
        *,
        adb_serial: str | None = None,
        adb_executable: str | None = None,
        runner=None,
        opener=None,
        spawn=None,
    ) -> None:
        self.host = host
        self.port = port
        self.to_device = to_device
        self.adb_serial = adb_serial
        self.adb_executable = adb_executable or resolve_adb()
        self._runner = runner or run_adb
        self._opener = opener or socket.create_connection
        self._spawn = spawn or self._spawn_adb
        self._socket: socket.socket | None = None
        self._proc = None
        self._mode: str | None = None
        self._forwarded = False
        self._sleep = time.sleep
        self.device_size: tuple[int, int] = LOGICAL_TOUCH_SIZE
        self._motionevent_supported: bool | None = None
        self.last_backend = "unknown"

    def _adb(self, *args: str) -> tuple[int, str]:
        exe = self.adb_executable
        if args and args[0] == "connect":
            command = [exe, "connect", *args[1:]]
        else:
            command = [exe, "-s", self.adb_serial, *args]
        return self._runner(command)

    def _spawn_adb(self, args: list[str]):
        return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def connect(self) -> str:
        if self._mode is not None:
            return self._mode
        if self.adb_serial is None:
            self.adb_serial = select_adb_serial(self._runner, self.adb_executable)
        else:
            self._adb("connect", self.adb_serial)
        self.device_size = self._query_device_size()
        code, output = self._adb("shell", "ls", MAATOUCH_REMOTE)
        if maatouch_binary_present(code, output) and self._open_maatouch():
            self._mode = "maatouch"
            return self._mode
        self._mode = "swipe"
        print("maatouch 不在裝置上或無法連線，改用 adb shell input")
        return self._mode

    def _query_device_size(self) -> tuple[int, int]:
        code, output = self._adb("shell", "wm", "size")
        if code != 0:
            return LOGICAL_TOUCH_SIZE
        return parse_wm_size(output)

    def _device_point(self, x: float, y: float) -> tuple[int, int]:
        # 校正座標已是 720×1280 遊戲畫面。ADB 不再加 Windows viewport_crop 的工具列偏移。
        logical_x, logical_y = self.to_device(x, y)
        return scale_baseline_point(logical_x, logical_y, self.device_size)

    def _open_maatouch(self) -> bool:
        code, _output = self._adb("forward", f"tcp:{self.port}", "localabstract:maatouch")
        if code != 0:
            return False
        self._forwarded = True
        self._proc = self._spawn([self.adb_executable, "-s", self.adb_serial, "shell", MAATOUCH_REMOTE])
        try:
            self._connect_socket()
        except OSError:
            self._stop_proc()
            return False
        if self._socket is None:
            self._stop_proc()
            return False
        return True

    def _stop_proc(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
        except (OSError, AttributeError):
            pass
        self._proc = None

    def _connect_socket(self) -> None:
        last: Exception | None = None
        for _ in range(10):
            try:
                self._socket = self._opener((self.host, self.port), 2.0)
                break
            except OSError as exc:
                last = exc
                self._sleep(0.05)
        else:
            raise last or OSError("maatouch 連不上")
        self._socket.settimeout(0.2)
        try:
            self._socket.recv(4096)
        except (socket.timeout, OSError):
            pass
        self._socket.settimeout(2.0)

    def close(self) -> None:
        self.release()
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
            self._socket = None
        self._stop_proc()
        if self._forwarded:
            self._adb("forward", "--remove", f"tcp:{self.port}")
            self._forwarded = False

    def release(self) -> None:
        if self._socket is None:
            return
        try:
            self._socket.sendall(b"u 0\nc\n")
        except OSError:
            return

    def send(self, gesture: Gesture, pace: bool = True) -> None:
        if self._mode is None:
            self.connect()
        if self._mode == "maatouch":
            self._send_socket(gesture, pace)
            return
        self._send_swipe(gesture)

    def backend_name(self) -> str:
        return self.last_backend

    def _send_socket(self, gesture: Gesture, pace: bool) -> None:
        if self._socket is None:
            self._connect_socket()
        assert self._socket is not None
        sock = self._socket

        def emit(sample: TouchSample, down: bool) -> None:
            x, y = self._device_point(sample.x, sample.y)
            if sample.pressed and not down:
                payload = f"d 0 {x} {y} 50\nc\n"
            elif sample.pressed and down:
                payload = f"m 0 {x} {y} 50\nc\n"
            elif down and not sample.pressed:
                if gesture.mode == "drag":
                    self._sleep(DRAG_RELEASE_HOLD_S)
                payload = "u 0\nc\n"
            else:
                return
            sock.sendall(payload.encode("ascii"))

        def after_down() -> None:
            if gesture.mode == "drag":
                self._sleep(DRAG_PRESS_HOLD_S)

        _pace(gesture, pace, emit, after_down=after_down, sleep=self._sleep)
        self.last_backend = "maatouch"

    def _send_swipe(self, gesture: Gesture) -> None:
        pressed = [sample for sample in gesture.samples if sample.pressed]
        if not pressed:
            return
        # 出牌不論原本是拖曳或兩段點擊，ADB 都收成一次 motionevent。單獨點擊仍走 tap。
        if gesture.mode == "drag" or len(pressed) >= 2:
            start = pressed[0]
            end = gesture.samples[-1] if gesture.mode == "drag" else pressed[-1]
            x1, y1 = self._device_point(start.x, start.y)
            x2, y2 = self._device_point(end.x, end.y)
            if self._motionevent_supported is not False:
                script = adb_motionevent_script(x1, y1, x2, y2)
                code, output = self._runner(adb_shell_script_args(self.adb_serial, script, adb=self.adb_executable))
                if code == 0:
                    self._motionevent_supported = True
                    self.last_backend = "adb_motionevent"
                    return
                self._motionevent_supported = False
            command = adb_swipe_args(self.adb_serial, x1, y1, x2, y2, ADB_SWIPE_MS, adb=self.adb_executable)
            code, output = self._runner(command)
            if code != 0:
                raise OSError(f"adb shell input swipe 失敗：{output.strip()}")
            self.last_backend = "adb_swipe"
            return
        for sample in pressed:
            x, y = self._device_point(sample.x, sample.y)
            code, output = self._runner(adb_tap_args(self.adb_serial, x, y, adb=self.adb_executable))
            if code != 0:
                raise OSError(f"adb shell input tap 失敗：{output.strip()}")
            self.last_backend = "adb_tap"


class MumuDriver:
    """用和擷取共用的 MuMu IPC session 送出原本的手勢。"""

    def __init__(self, connection, to_device) -> None:
        self.connection = connection
        self.to_device = to_device
        self._pressed = False

    def send(self, gesture: Gesture, pace: bool = True) -> None:
        def emit(sample: TouchSample, down: bool) -> None:
            if sample.pressed:
                x, y = self.to_device(sample.x, sample.y)
                self._pressed = True
                # 直式顯示的觸控以左上為原點，和 Android 遊戲像素同方向。
                w, h = LOGICAL_TOUCH_SIZE
                self.connection.touch_down(min(max(x, 0), w - 1), min(max(y, 0), h - 1))
            elif down:
                self.connection.touch_up()
                self._pressed = False

        try:
            _pace(gesture, pace, emit)
        except BaseException:
            with suppress(RuntimeError, OSError):
                self.release()
            raise
        self.release()

    def release(self) -> None:
        if self._pressed:
            self.connection.touch_up()
            self._pressed = False

    def close(self) -> None:
        self.release()

    def backend_name(self) -> str:
        return "mumu"


class SendInputDriver:
    """把 720×1280 校正像素送進模擬器客戶區。只在 Windows 上使用。"""

    def __init__(self, title_contains: str | None = None, viewport_crop=None) -> None:
        if sys.platform != "win32":
            raise RuntimeError("SendInput 只在 Windows 上可用")
        enable_dpi_awareness()
        self._user32 = ctypes.windll.user32
        self.title_contains = title_contains
        self.viewport_crop = viewport_crop
        self._hwnd: int | None = None
        self._sleep = time.sleep

    def close(self) -> None:
        return None

    def release(self) -> None:
        _release_pressed_inputs()

    def send(self, gesture: Gesture, pace: bool = True) -> None:
        self._focus()

        def emit(sample: TouchSample, down: bool) -> None:
            x, y = self._to_screen(sample.x, sample.y)
            self._move(x, y)
            if sample.pressed and not down:
                self._button(True)
            elif down and not sample.pressed:
                if gesture.mode == "drag":
                    self._sleep(DRAG_RELEASE_HOLD_S)
                self._button(False)

        after_down = None
        if gesture.mode == "drag":
            after_down = lambda: self._sleep(DRAG_PRESS_HOLD_S)
        _pace(gesture, pace, emit, after_down=after_down, sleep=self._sleep)

    def backend_name(self) -> str:
        return "sendinput"

    def _focus(self) -> None:
        if not self.title_contains:
            return
        from cr_agent.perception.capture import find_window_hwnd

        self._hwnd = find_window_hwnd(self.title_contains)
        focus_window(self._user32, self._hwnd)

    def _to_screen(self, x: float, y: float) -> tuple[float, float]:
        if not self.title_contains:
            return float(x), float(y)
        if self._hwnd is None:
            self._focus()
        from cr_agent.perception.capture import client_rect_on_screen

        rect = client_rect_on_screen(self._user32, self._hwnd)
        return screen_point_for_click(x, y, rect, self.viewport_crop)

    def _move(self, x: float, y: float) -> None:
        origin = (
            float(self._user32.GetSystemMetrics(SM_XVIRTUALSCREEN)),
            float(self._user32.GetSystemMetrics(SM_YVIRTUALSCREEN)),
        )
        size = (
            float(self._user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)),
            float(self._user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)),
        )
        ax, ay = to_absolute(x, y, origin, size)
        _send_mouse(self._user32, ax, ay, virtual_desktop_move_flags())

    def _button(self, pressed: bool) -> None:
        flag = MOUSEEVENTF_LEFTDOWN if pressed else MOUSEEVENTF_LEFTUP
        _send_mouse(self._user32, 0, 0, flag)


def _release_pressed_inputs() -> None:
    """放開滑鼠左鍵與常見修飾鍵。緊急停止時呼叫，避免游標卡在按下。"""
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    for vk in (0x10, 0x11, 0x12, 0x20):
        user32.keybd_event(vk, 0, 0x0002, 0)


STOP_HOLD_S = 0.8


class EmergencyStop:
    """F12 或游標停在主螢幕左上角，要持續 STOP_HOLD_S 才算。

    只看一瞬間會誤判：滑鼠滑進左邊的螢幕、別的程式用 F12，都曾可能中斷對戰。
    """

    def __init__(self, signal, clock=time.monotonic) -> None:
        self._signal, self._clock = signal, clock
        self._since: float | None = None

    def __call__(self) -> bool:
        reason = self._signal()
        if reason is None:
            self._since = None
            return False
        now = self._clock()
        if self._since is None:
            self._since = now
        if now - self._since < STOP_HOLD_S:
            return False
        print(f"緊急停止原因：{reason}", flush=True)
        return True


CORNER = (0, 0)
CORNER_POLL_S = 0.005
# 真的把滑鼠移到角落，路上會經過別的位置；遠端桌面連線時是一下子跳過去。
PATH_WINDOW_S = 1.0
MIN_PATH_POINTS = 2


class CornerWatch:
    """游標是不是被移到左上角。直接跳到角落的不算，會印出來。"""

    def __init__(self, log=lambda text: print(text, flush=True)) -> None:
        self._log = log
        self._path: list[tuple[float, tuple[int, int]]] = []
        self._last: tuple[int, int] | None = None
        self.held = False

    def feed(self, point: tuple[int, int], now: float) -> None:
        if point == self._last:
            return
        previous, self._last = self._last, point
        if point != CORNER:
            self.held = False
            if previous is not None:
                self._path = [item for item in self._path if now - item[0] <= PATH_WINDOW_S]
                self._path.append((now, point))
            return
        moved = {item[1] for item in self._path if now - item[0] <= PATH_WINDOW_S}
        self.held = len(moved) >= MIN_PATH_POINTS
        stamp = time.strftime("%H:%M:%S")
        verdict = "算緊急停止" if self.held else "是直接跳過去的，不算緊急停止"
        self._log(f"{stamp} 游標從 {previous} 到主螢幕左上角，前 1 秒經過 {len(moved)} 個位置，{verdict}")


_corner_watch = CornerWatch()
_corner_thread: threading.Thread | None = None


def _cursor() -> tuple[int, int] | None:
    point = wintypes.POINT()
    # 桌面鎖定或切換時會失敗，座標留在 (0, 0)，不能當成使用者移到角落。
    if ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
        return point.x, point.y
    return None


def _watch_corner() -> None:
    while True:
        point = _cursor()
        if point is not None:
            _corner_watch.feed(point, time.monotonic())
        time.sleep(CORNER_POLL_S)


def _stop_signal() -> str | None:
    global _corner_thread
    if sys.platform != "win32":
        return None
    if _corner_thread is None:
        _corner_thread = threading.Thread(target=_watch_corner, name="corner-watch", daemon=True)
        _corner_thread.start()
    if ctypes.windll.user32.GetAsyncKeyState(0x7B) & 0x8000:
        return "F12"
    if _corner_watch.held and _cursor() == CORNER:
        return "游標停在主螢幕左上角"
    return None


_emergency_stop = EmergencyStop(_stop_signal)


def emergency_stop_requested() -> bool:
    """按住 F12，或把滑鼠移到主螢幕左上角 (0, 0) 停約 1 秒。

    2027-01-01 使用者要求拿掉：平常用電腦就會碰到，每次都是誤停。預設關閉；
    要用回來就設環境變數 CR_EMERGENCY_STOP=1。連打改用輸出資料夾裡的 STOP 檔停。
    """
    return os.environ.get("CR_EMERGENCY_STOP") == "1" and _emergency_stop()


def _send_mouse(user32, dx: int, dy: int, flags: int) -> None:
    extra = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", extra),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", extra),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("union", INPUTUNION)]

    event = INPUT(type=0, union=INPUTUNION(mi=MOUSEINPUT(dx, dy, 0, flags, 0, 0)))
    sent = user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))
    if sent != 1:
        raise OSError("SendInput 沒有送出")
