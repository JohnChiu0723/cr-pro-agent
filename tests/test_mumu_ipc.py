import ctypes
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cr_agent.exec.humanizer import Gesture, TouchSample
from cr_agent.exec.input_driver import MumuDriver
from cr_agent.mumu_ipc import MumuConnection, MumuError, discover_mumu, select_instance
from cr_agent.perception.capture import BlankCaptureError, MumuCaptureSource, WindowCaptureSource


class FakeDLL:
    def __init__(self, *, width=720, failures=()):
        self.width = width
        self.failures = iter(failures)
        self.handles = 0
        self.closed = []
        self.events = []

    def nemu_connect(self, root, index):
        self.handles += 1
        return self.handles

    def nemu_disconnect(self, handle):
        self.closed.append(handle)

    def nemu_capture_display(self, handle, display, size, width, height, buffer):
        width._obj.value = self.width
        height._obj.value = 1280
        if size == 0:
            return 0
        code = next(self.failures, 0)
        if not code:
            ctypes.memset(buffer, 0, size)
            ctypes.memmove(buffer, b"\x01\x02\x03\xff", 4)
            ctypes.memmove(buffer + 1279 * 720 * 4, b"\x04\x05\x06\xff", 4)
        return code

    def nemu_input_event_touch_down(self, *args):
        self.events.append(("down", *args))
        return 0

    def nemu_input_event_touch_up(self, *args):
        self.events.append(("up", *args))
        return 0


def test_capture_returns_independent_top_down_rgb_and_timing():
    source = MumuCaptureSource(MumuConnection(".", 1, FakeDLL()))
    first = source.grab()
    second = source.grab()
    source.close()
    assert (first.width, first.height, first.origin_x, first.origin_y) == (720, 1280, 0, 0)
    assert first.image.shape == (1280, 720, 3)
    assert first.image.dtype == np.uint8 and first.image.flags.c_contiguous
    assert not np.shares_memory(first.image, second.image)
    assert first.image[0, 0].tolist() == [4, 5, 6]
    assert first.image[-1, 0].tolist() == [1, 2, 3]
    assert source.last_capture_ms == second.grab_s * 1000


def test_reconnect_replaces_handle_for_capture_and_touch():
    dll = FakeDLL(failures=[27])
    conn = MumuConnection(".", 1, dll)
    source = MumuCaptureSource(conn)
    driver = MumuDriver(conn, lambda x, y: (x + 1, y + 1))
    source.open()
    source.grab()
    driver.send(Gesture("drag", 0, 0.0, (
        TouchSample(0.0, 655, 135, True),
        TouchSample(0.1, 649, 139, True),
        TouchSample(0.2, 649, 139, False),
    )), pace=False)
    driver.close()
    assert dll.closed == [1]
    source.close()
    assert dll.closed == [1, 2]
    assert dll.events == [("down", 2, 0, 656, 136), ("down", 2, 0, 650, 140), ("up", 2, 0)]


def test_second_failure_is_reported_without_a_third_connection():
    dll = FakeDLL(failures=[27, 29])
    source = MumuCaptureSource(MumuConnection(".", 1, dll))
    with pytest.raises(MumuError, match=r"重連.*nemu_capture_display.*29"):
        source.grab()
    assert dll.handles == 2
    assert dll.closed == [1, 2]


def test_wrong_size_is_explicit_and_is_not_retried():
    dll = FakeDLL(width=900)
    source = MumuCaptureSource(MumuConnection(".", 1, dll))
    with pytest.raises(MumuError, match=r"900×1280.*720×1280"):
        source.grab()
    assert dll.handles == 1
    source.close()


def test_window_still_reports_known_black_frame_if_fallback_fails(monkeypatch):
    source = WindowCaptureSource("MuMu", viewport_crop=None)
    rect = (0, 0, 2, 2)
    monkeypatch.setattr(source, "_root_bitmap", lambda *_: np.zeros((2, 2, 3), np.uint8))

    def unavailable(*_):
        raise OSError("MSS unavailable")

    monkeypatch.setattr(source, "_mss_rgb", unavailable)
    with pytest.raises(BlankCaptureError, match="PrintWindow.*全黑"):
        source._client_rgb(rect, rect)


INSTANCES = {
    "0": {"index": "0", "name": "Alpha", "is_android_started": False},
    "1": {"index": "1", "name": "Android One", "is_android_started": True, "android_version": "15.0"},
    "2": {"index": "2", "name": "Android Two", "is_android_started": True, "android_version": "12.0"},
}


def test_instance_selection_running_title_and_index():
    assert select_instance({"1": INSTANCES["1"]}, "other") == (1, "15.0")
    assert select_instance(INSTANCES, "one") == (1, "15.0")
    assert select_instance(INSTANCES, "one", 2) == (2, "12.0")
    with pytest.raises(MumuError, match=r"1.*Android One.*2.*Android Two.*--mumu-index"):
        select_instance(INSTANCES, "Android")
    with pytest.raises(MumuError, match="--mumu-index"):
        select_instance(INSTANCES, "unknown")
    with pytest.raises(MumuError, match="0.*未啟動"):
        select_instance(INSTANCES, "", 0)
    with pytest.raises(MumuError, match="啟動"):
        select_instance({}, "")


def test_discovery_prefers_versioned_dll_then_main(tmp_path, monkeypatch):
    from cr_agent import mumu_ipc

    manager = tmp_path / "nx_main/MuMuManager.exe"
    manager.parent.mkdir()
    manager.touch()
    paths = [tmp_path / "nx_device/15.0/shell/sdk/external_renderer_ipc.dll",
             tmp_path / "nx_main/sdk/external_renderer_ipc.dll"]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.touch()

    def manager_info(command, **kwargs):
        assert command == [str(manager), "info", "-v", "all"]
        return type("Result", (), {"stdout": json.dumps(INSTANCES).encode()})()

    monkeypatch.setattr(mumu_ipc.subprocess, "run", manager_info)
    assert discover_mumu(tmp_path, "one") == (tmp_path, 1, paths[0])
    paths[0].unlink()
    assert discover_mumu(tmp_path, "one") == (tmp_path, 1, paths[1])


def test_unloadable_versioned_sdk_falls_back_to_main(tmp_path, monkeypatch):
    from cr_agent import mumu_ipc

    versioned = tmp_path / "nx_device/15.0/shell/sdk/external_renderer_ipc.dll"
    fallback = tmp_path / "nx_main/sdk/external_renderer_ipc.dll"
    fallback.parent.mkdir(parents=True)
    fallback.touch()
    monkeypatch.setattr(mumu_ipc, "discover_mumu", lambda *_: (tmp_path, 1, versioned))

    dll = type("DLL", (), {})()
    for name in ("connect", "disconnect", "capture_display", "input_event_touch_down", "input_event_touch_up"):
        setattr(dll, f"nemu_{name}", lambda: 0)

    def cdll(path):
        if Path(path) == versioned:
            raise OSError("versioned SDK could not load")
        assert Path(path) == fallback
        return dll

    monkeypatch.setattr(mumu_ipc.ctypes, "CDLL", cdll)
    assert mumu_ipc.load_mumu().dll is dll


def test_run_live_cli_defaults_and_shared_connection(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/run_live.py"
    spec = importlib.util.spec_from_file_location("mumu_run_live", path)
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    assert live.build_parser().parse_args(["--window-title", "legacy"]).capture == "window"
    args = live.build_parser().parse_args(["--capture", "mumu", "--driver", "mumu", "--mode", "live"])
    conn = MumuConnection(".", 1, FakeDLL())
    monkeypatch.setattr(live, "load_mumu", lambda *_: conn)

    def run_with_connection(args, active):
        assert active is conn
        assert active.dll.handles == 1
        return 0

    monkeypatch.setattr(live, "_run", run_with_connection)
    assert live.run(args) == 0
    assert conn.dll.closed == [1]


def test_missing_mumu_root_exits_with_readable_chinese(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/run_live.py"
    result = subprocess.run(
        [sys.executable, str(path), "--capture", "mumu", "--mumu-root", str(tmp_path)],
        capture_output=True, timeout=15,
    )
    assert result.returncode == 1
    assert "找不到 MuMuManager.exe" in result.stderr.decode("utf-8")


@pytest.mark.parametrize("capture,driver", [("window", "mumu"), ("mumu", "sendinput"), ("mumu", "maatouch")])
def test_live_rejects_backends_that_could_target_different_instances(capture, driver, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/run_live.py"
    spec = importlib.util.spec_from_file_location("mumu_run_live_pairing", path)
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    args = live.build_parser().parse_args(
        ["--mode", "live", "--capture", capture, "--driver", driver, "--window-title", "Android"],
    )

    def should_not_resolve(*args):
        pytest.fail("mixed backends must be rejected before opening either target")

    monkeypatch.setattr(live, "load_mumu", should_not_resolve)
    with pytest.raises(SystemExit, match="--capture mumu --driver mumu"):
        live.run(args)
