import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cr_agent.exec.humanizer import Humanizer, clamp_jitter, cubic_bezier
from cr_agent.exec.input_driver import encode_maatouch, to_absolute
from cr_agent.state.schemas import play_action, wait_action


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


class ReactionTests(unittest.TestCase):
    def test_lognormal_median_and_complexity(self):
        calm = Humanizer(random.Random(1))
        busy = Humanizer(random.Random(1))
        calm_samples = [calm.sample_reaction(0) for _ in range(800)]
        busy_samples = [busy.sample_reaction(1) for _ in range(800)]
        self.assertGreaterEqual(min(calm_samples), 0.08)
        self.assertGreater(_median(calm_samples), 0.16)
        self.assertLess(_median(calm_samples), 0.28)
        self.assertGreater(_median(busy_samples), _median(calm_samples) + 0.05)

    def test_jitter_is_capped_at_four_pixels(self):
        self.assertEqual(clamp_jitter(100, 0), (4.0, 0.0))
        self.assertEqual(clamp_jitter(0, 0), (0.0, 0.0))


class GestureTests(unittest.TestCase):
    def test_is_drag_forces_one_stroke(self):
        human = Humanizer(random.Random(0), drag_probability=0.0, clock=lambda: 0.0)
        gesture = human.plan(
            play_action(0, 4.0, 8.0, drag=True),
            (10.0, 20.0),
            (110.0, 220.0),
            5.0,
            (None,) * 4,
            mode="tap_tap",
            now_s=0.0,
        )
        self.assertIsNotNone(gesture)
        self.assertEqual(gesture.mode, "drag")
        self.assertGreaterEqual(len(gesture.samples), 2)
        self.assertTrue(gesture.samples[0].pressed)
        self.assertFalse(gesture.samples[-1].pressed)

    def test_tap_duration_drag_endpoints_and_slot_lock(self):
        human = Humanizer(random.Random(2), max_lock_s=1.5, clock=lambda: 0)
        command = play_action(0, 1.5, 2.25)
        hand = ("hog_rider", None, None, None)
        gesture = human.plan(
            command, (10, 20), (110, 220), 5.0, hand, mode="tap_tap", now_s=0
        )
        self.assertIsNotNone(gesture)
        holds = (
            gesture.samples[1].t_s - gesture.samples[0].t_s,
            gesture.samples[3].t_s - gesture.samples[2].t_s,
        )
        for hold in holds:
            self.assertGreaterEqual(hold, 0.045)
            self.assertLessEqual(hold, 0.115)
        self.assertGreater(gesture.samples[2].t_s, gesture.samples[1].t_s)
        self.assertIsNone(
            human.plan(command, (10, 20), (110, 220), 5.0, hand, mode="tap_tap", now_s=0.2)
        )
        human.observe_hud(4.0, hand, now_s=0.4)
        self.assertIsNotNone(
            human.plan(command, (10, 20), (110, 220), 4.0, hand, mode="drag", now_s=0.4)
        )

    def test_timeout_releases_and_wait_does_not_lock(self):
        human = Humanizer(random.Random(3), max_lock_s=1.5, clock=lambda: 0)
        command = play_action(1, 3, 4)
        self.assertIsNone(human.plan(wait_action(), (0, 0), (1, 1), 5, (None,) * 4, now_s=0))
        drag = human.plan(command, (0, 0), (80, 40), 5, (None,) * 4, mode="drag", now_s=0)
        self.assertEqual(drag.samples[0].x, 0)
        self.assertEqual(drag.samples[0].y, 0)
        end = drag.samples[-1]
        self.assertLessEqual(math.hypot(end.x - 80, end.y - 40), 4.01)
        self.assertGreaterEqual(end.t_s - drag.samples[0].t_s, 0.045)
        self.assertLessEqual(end.t_s - drag.samples[0].t_s, 0.115)
        self.assertIsNone(
            human.plan(command, (0, 0), (80, 40), 5, (None,) * 4, mode="drag", now_s=0.2)
        )
        released = human.plan(
            command, (0, 0), (80, 40), 5, (None,) * 4, mode="tap_tap", now_s=2.0
        )
        self.assertIsNotNone(released)

    def test_bezier_hits_endpoints(self):
        self.assertEqual(cubic_bezier((0, 0), (1, 2), (3, 4), (10, 10), 0), (0, 0))
        self.assertEqual(cubic_bezier((0, 0), (1, 2), (3, 4), (10, 10), 1), (10, 10))


class _Dpi:
    def __init__(self, context_ok: bool) -> None:
        self.context_ok = context_ok
        self.calls = []

    def SetProcessDpiAwarenessContext(self, handle):
        value = handle.value if hasattr(handle, "value") else handle
        self.calls.append(("context", value))
        return self.context_ok

    def SetProcessDPIAware(self):
        self.calls.append(("aware", None))
        return True


class _Window:
    def __init__(self) -> None:
        self.calls = []

    def ShowWindow(self, hwnd, command):
        self.calls.append(("show", hwnd, command))

    def SetForegroundWindow(self, hwnd):
        self.calls.append(("fg", hwnd))


class _Socket:
    def __init__(self) -> None:
        self.buf = b""

    def sendall(self, data):
        self.buf += data

    def recv(self, _size):
        return b""

    def settimeout(self, _timeout):
        return None

    def close(self):
        return None


class _Proc:
    def __init__(self) -> None:
        self.stopped = False

    def terminate(self):
        self.stopped = True


class DriverEncodingTests(unittest.TestCase):
    def test_maatouch_and_absolute_coords(self):
        from cr_agent.exec.humanizer import TouchSample

        text = encode_maatouch(
            (
                TouchSample(0.2, 10.2, 20.8, True),
                TouchSample(0.3, 10.2, 20.8, False),
            ),
            lambda x, y: (int(round(x)), int(round(y))),
        )
        self.assertIn("d 0 10 21 50\n", text)
        self.assertIn("u 0\n", text)
        self.assertIn("c\n", text)
        self.assertEqual(to_absolute(0, 0, (0, 0), (1920, 1080)), (0, 0))
        self.assertEqual(to_absolute(1919, 1079, (0, 0), (1920, 1080)), (65535, 65535))

    def test_dpi_awareness_uses_per_monitor_context(self):
        import ctypes

        from cr_agent.exec.input_driver import enable_dpi_awareness

        ready = _Dpi(True)
        enable_dpi_awareness(ready)
        self.assertEqual(ready.calls, [("context", ctypes.c_void_p(-4).value)])
        failed = _Dpi(False)
        enable_dpi_awareness(failed)
        self.assertEqual([name for name, _value in failed.calls], ["context", "aware"])

    def test_baseline_pixels_land_inside_the_client(self):
        from cr_agent.exec.input_driver import baseline_to_screen, focus_window

        self.assertEqual(
            baseline_to_screen(0, 0, (100, 200, 820, 1520), (0, 40, 720, 1320)),
            (100.0, 240.0),
        )
        self.assertEqual(
            baseline_to_screen(720, 1280, (100, 200, 820, 1520), (0, 40, 720, 1320)),
            (820.0, 1520.0),
        )
        window = _Window()
        focus_window(window, 42)
        self.assertEqual(window.calls, [("show", 42, 9), ("fg", 42)])

    def test_drag_holds_after_left_down(self):
        from cr_agent.exec.humanizer import Gesture, TouchSample
        from cr_agent.exec.input_driver import DRAG_PRESS_HOLD_S, DRAG_RELEASE_HOLD_S, SendInputDriver

        driver = SendInputDriver("MuMu", (0, 40, 720, 1320))
        log = []
        driver._focus = lambda: log.append("focus")
        driver._to_screen = lambda x, y: (x + 10, y + 20)
        driver._move = lambda x, y: log.append(("move", x, y))
        driver._button = lambda pressed: log.append("down" if pressed else "up")
        driver._sleep = lambda delay: log.append(("sleep", delay))
        driver.send(
            Gesture(
                "drag",
                0,
                0.0,
                (
                    TouchSample(0.0, 100, 200, True),
                    TouchSample(0.0, 180, 90, True),
                    TouchSample(0.0, 180, 90, False),
                ),
            ),
            pace=True,
        )
        self.assertEqual(
            log,
            [
                "focus",
                ("move", 110, 220),
                "down",
                ("sleep", DRAG_PRESS_HOLD_S),
                ("move", 190, 110),
                ("move", 190, 110),
                ("sleep", DRAG_RELEASE_HOLD_S),
                "up",
            ],
        )
        self.assertEqual(DRAG_PRESS_HOLD_S, 0.040)
        self.assertEqual(DRAG_RELEASE_HOLD_S, 0.050)
        tapped = []
        driver._sleep = lambda delay: tapped.append(delay)
        driver._focus = lambda: None
        driver._move = lambda x, y: None
        driver._button = lambda pressed: None
        driver.send(
            Gesture("tap_tap", 1, 0.0, (TouchSample(0.0, 1, 2, True), TouchSample(0.0, 1, 2, False))),
            pace=True,
        )
        self.assertEqual(tapped, [])

    def test_missing_maatouch_uses_adb_swipe_on_mumu(self):
        from cr_agent.exec.humanizer import Gesture, TouchSample
        from cr_agent.exec.input_driver import ADB_SWIPE_MS, MUMU12_ADB, MaatouchDriver

        calls = []

        def runner(args):
            calls.append(list(args))
            if "ls" in args:
                return 1, "No such file or directory"
            if args and isinstance(args[-1], str) and "motionevent" in args[-1]:
                return 1, "motionevent not supported"
            return 0, ""

        driver = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(round(x)), int(round(y))),
            adb_serial=MUMU12_ADB,
            adb_executable="adb",
            runner=runner,
        )
        driver._sleep = lambda _delay: None
        gesture = Gesture(
            "drag",
            0,
            0.0,
            (
                TouchSample(0.0, 100.2, 200.4, True),
                TouchSample(0.12, 140, 80, False),
            ),
        )
        driver.send(gesture, pace=False)
        self.assertEqual(driver._mode, "swipe")
        self.assertEqual(MUMU12_ADB, "127.0.0.1:16384")
        self.assertIn(["adb", "connect", "127.0.0.1:16384"], calls)
        self.assertEqual(ADB_SWIPE_MS, 360)
        self.assertIn(
            ["adb", "-s", "127.0.0.1:16384", "shell", "input", "swipe", "100", "200", "140", "80", "360"],
            calls,
        )

    def test_maatouch_socket_gets_the_touch_stream(self):
        from cr_agent.exec.humanizer import Gesture, TouchSample
        from cr_agent.exec.input_driver import MUMU12_ADB, MaatouchDriver

        calls = []
        sock = _Socket()

        def runner(args):
            calls.append(list(args))
            if "ls" in args:
                return 0, "/data/local/tmp/maatouch\n"
            return 0, ""

        def opener(address, timeout):
            self.assertEqual(address, ("127.0.0.1", 1111))
            self.assertEqual(timeout, 2.0)
            return sock

        driver = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(x), int(y)),
            adb_serial=MUMU12_ADB,
            adb_executable="adb",
            runner=runner,
            opener=opener,
            spawn=lambda args: calls.append(list(args)) or _Proc(),
        )
        driver._sleep = lambda _delay: None
        driver.send(
            Gesture(
                "drag",
                0,
                0.0,
                (
                    TouchSample(0.0, 10, 20, True),
                    TouchSample(0.0, 15, 25, True),
                    TouchSample(0.0, 15, 25, False),
                ),
            ),
            pace=False,
        )
        self.assertEqual(driver._mode, "maatouch")
        self.assertIn(b"d 0 10 20 50\nc\n", sock.buf)
        self.assertIn(b"m 0 15 25 50\nc\n", sock.buf)
        self.assertIn(b"u 0\nc\n", sock.buf)
        self.assertIn(["adb", "-s", "127.0.0.1:16384", "forward", "tcp:1111", "localabstract:maatouch"], calls)
        self.assertIn(["adb", "-s", "127.0.0.1:16384", "shell", "/data/local/tmp/maatouch"], calls)
        self.assertFalse(any("swipe" in item for item in calls))

    def test_mumu_adb_is_found_without_path(self):
        import tempfile
        from pathlib import Path

        from cr_agent.exec.input_driver import adb_above_process, find_mumu_adb

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            install = root / "MuMuPlayer-12.0"
            exe = install / "nx_main" / "MuMuNxMain.exe"
            adb = install / "shell" / "adb.exe"
            exe.parent.mkdir(parents=True)
            adb.parent.mkdir(parents=True)
            exe.write_bytes(b"")
            adb.write_bytes(b"")
            device = install / "nx_device" / "15.0" / "shell" / "MuMuNxDevice.exe"
            bundled = install / "nx_device" / "15.0" / "shell" / "adb.exe"
            device.parent.mkdir(parents=True)
            device.write_bytes(b"")
            bundled.write_bytes(b"")
            self.assertEqual(Path(adb_above_process(str(exe))).resolve(), adb.resolve())
            self.assertEqual(Path(adb_above_process(str(device))).resolve(), bundled.resolve())
            found = find_mumu_adb(which=lambda _name: None, process_paths=[str(exe)], install_globs=())
            self.assertEqual(Path(found).resolve(), adb.resolve())
            skipped = find_mumu_adb(which=lambda _name: r"D:\tools\adb.exe", process_paths=[str(exe)])
            self.assertEqual(skipped, r"D:\tools\adb.exe")
            pattern = str(root / "MuMu*" / "shell" / "adb.exe")
            from_glob = find_mumu_adb(which=lambda _name: None, process_paths=[], install_globs=(pattern,))
            self.assertEqual(Path(from_glob).resolve(), adb.resolve())

    def test_clicks_stay_inside_the_inset_game_client_and_use_virtual_desk(self):
        from cr_agent.exec.input_driver import (
            GAME_INSET_PX,
            GAME_TOOLBAR_PX,
            MOUSEEVENTF_ABSOLUTE,
            MOUSEEVENTF_MOVE,
            MOUSEEVENTF_VIRTUALDESK,
            SM_CXVIRTUALSCREEN,
            SM_CYVIRTUALSCREEN,
            SM_XVIRTUALSCREEN,
            SM_YVIRTUALSCREEN,
            clamp_to_game_client,
            screen_point_for_click,
            to_absolute,
            virtual_desktop_move_flags,
        )

        client = (100, 200, 820, 1520)
        self.assertEqual(GAME_TOOLBAR_PX, 40)
        self.assertEqual(GAME_INSET_PX, 8)
        self.assertEqual(clamp_to_game_client(400, 800, client), (400.0, 800.0))
        self.assertEqual(clamp_to_game_client(815, 205, client), (812.0, 248.0))
        self.assertEqual(clamp_to_game_client(0, 0, client), (108.0, 248.0))
        self.assertEqual(clamp_to_game_client(9000, 9000, client), (812.0, 1512.0))
        self.assertEqual(
            screen_point_for_click(5000, -100, client, (0, 40, 720, 1320)),
            (812.0, 248.0),
        )
        self.assertEqual(
            (SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN),
            (76, 77, 78, 79),
        )
        self.assertEqual(
            virtual_desktop_move_flags(),
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )
        self.assertEqual(to_absolute(-1920, 0, (-1920, 0), (3840, 1080)), (0, 0))
        self.assertEqual(to_absolute(1919, 1079, (-1920, 0), (3840, 1080)), (65535, 65535))

    def test_run_adb_reads_utf8(self):
        from cr_agent.exec import input_driver

        captured = {}

        def fake_run(*_args, **kwargs):
            captured.update(kwargs)

            class Completed:
                returncode = 0
                stdout = "無法連線"
                stderr = ""

            return Completed()

        original = input_driver.subprocess.run
        input_driver.subprocess.run = fake_run
        try:
            code, text = input_driver.run_adb(["adb", "devices"])
        finally:
            input_driver.subprocess.run = original
        self.assertEqual(code, 0)
        self.assertEqual(captured["encoding"], "utf-8")
        self.assertEqual(captured["errors"], "replace")
        self.assertIn("無法連線", text)

    def test_adb_serial_uses_online_device_then_common_ports(self):
        from cr_agent.exec.input_driver import ADB_SERIAL_HINT, MUMU_ADB_PORTS, select_adb_serial

        self.assertEqual(MUMU_ADB_PORTS, (16384, 7555, 16416, 16448))
        listed = select_adb_serial(
            lambda args: (0, "List of devices attached\nemulator-5554\tdevice\n127.0.0.1:16384\toffline\n"),
        )
        self.assertEqual(listed, "emulator-5554")
        from cr_agent.exec.input_driver import ADB_SWIPE_MS, preferred_emulator_serial

        self.assertEqual(ADB_SWIPE_MS, 360)
        preferred = preferred_emulator_serial(
            lambda args: (
                0,
                "List of devices attached\nemulator-5554\tdevice\nemulator-5556\tdevice\n49947c42b49eddb2\tdevice\n",
            )
        )
        self.assertEqual(preferred, "emulator-5556")

        calls = []

        def invoke(args):
            calls.append(list(args))
            if args[1:] == ["devices"]:
                return 0, "List of devices attached\n"
            serial = args[2]
            if serial == "127.0.0.1:7555":
                return 0, f"connected to {serial}\n"
            return 0, f"cannot connect to {serial}: 由於目標電腦積極拒絕，無法連線。\n"

        chosen = select_adb_serial(invoke, adb="adb")
        self.assertEqual(chosen, "127.0.0.1:7555")
        self.assertEqual(
            [item[1:] for item in calls],
            [
                ["devices"],
                ["connect", "127.0.0.1:16384"],
                ["connect", "127.0.0.1:7555"],
            ],
        )

        def nowhere(_args):
            return 1, "failed to connect\n"

        with self.assertRaises(OSError) as raised:
            select_adb_serial(nowhere)
        self.assertIn(ADB_SERIAL_HINT, str(raised.exception))

    def test_unspecified_serial_is_probed_before_shell(self):
        from cr_agent.exec.humanizer import Gesture, TouchSample
        from cr_agent.exec.input_driver import MaatouchDriver

        calls = []

        def runner(args):
            calls.append(list(args))
            if args[1:] == ["devices"]:
                return 0, "List of devices attached\n127.0.0.1:7555\tdevice\n"
            if "ls" in args:
                return 1, "No such file"
            return 0, ""

        driver = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(x), int(y)),
            adb_executable="adb",
            runner=runner,
        )
        driver._sleep = lambda _delay: None
        driver.send(
            Gesture("drag", 0, 0.0, (TouchSample(0.0, 1, 2, True), TouchSample(0.0, 3, 4, False))),
            pace=False,
        )
        self.assertEqual(driver.adb_serial, "127.0.0.1:7555")
        self.assertIn(["adb", "-s", "127.0.0.1:7555", "shell", "ls", "/data/local/tmp/maatouch"], calls)
        self.assertNotIn(["adb", "connect", "127.0.0.1:16384"], calls)

    def test_adb_prefers_emulator_serial_and_scales_wm_size(self):
        from cr_agent.exec.humanizer import Gesture, TouchSample
        from cr_agent.exec.input_driver import (
            ADB_SWIPE_MS,
            MaatouchDriver,
            is_emulator_serial,
            parse_wm_size,
            scale_baseline_point,
            select_adb_serial,
        )

        self.assertTrue(is_emulator_serial("emulator-5556"))
        self.assertTrue(is_emulator_serial("127.0.0.1:16384"))
        self.assertFalse(is_emulator_serial("49947c42b49eddb2"))
        listed = "List of devices attached\n49947c42b49eddb2\tdevice\nemulator-5556\tdevice\n"
        self.assertEqual(select_adb_serial(lambda _args: (0, listed)), "emulator-5556")
        loopback = "List of devices attached\n49947c42b49eddb2\tdevice\n127.0.0.1:5555\tdevice\n"
        self.assertEqual(select_adb_serial(lambda _args: (0, loopback)), "127.0.0.1:5555")
        self.assertEqual(parse_wm_size(""), (720, 1280))
        self.assertEqual(parse_wm_size("Physical size: 1080x1920\n"), (1080, 1920))
        self.assertEqual(
            parse_wm_size("Physical size: 1080x1920\nOverride size: 1440x2560\n"),
            (1440, 2560),
        )
        self.assertEqual(scale_baseline_point(360, 640, (1440, 2560)), (720, 1280))
        self.assertEqual(scale_baseline_point(720, 1280, (1440, 2560)), (1440, 2560))

        calls = []

        def runner(args):
            calls.append(list(args))
            if args[1:] == ["devices"]:
                return 0, listed
            if "ls" in args:
                return 1, "No such file"
            if "wm" in args and "size" in args:
                return 0, "Physical size: 1080x1920\nOverride size: 1440x2560\n"
            if args and isinstance(args[-1], str) and "motionevent" in args[-1]:
                return 1, "motionevent not supported"
            return 0, ""

        driver = MaatouchDriver(
            "127.0.0.1",
            1111,
            lambda x, y: (int(round(x)), int(round(y))),
            adb_executable="adb",
            runner=runner,
        )
        driver._sleep = lambda _delay: None
        driver.send(
            Gesture(
                "drag",
                0,
                0.0,
                (
                    TouchSample(0.0, 360, 640, True),
                    TouchSample(0.2, 720, 1280, False),
                ),
            ),
            pace=False,
        )
        self.assertEqual(driver.adb_serial, "emulator-5556")
        self.assertEqual(driver.device_size, (1440, 2560))
        self.assertIn(["adb", "-s", "emulator-5556", "shell", "wm", "size"], calls)
        self.assertNotIn(["adb", "-s", "49947c42b49eddb2", "shell", "wm", "size"], calls)
        self.assertIn(
            [
                "adb",
                "-s",
                "emulator-5556",
                "shell",
                "input",
                "swipe",
                "720",
                "1280",
                "1440",
                "2560",
                str(ADB_SWIPE_MS),
            ],
            calls,
        )


if __name__ == "__main__":
    unittest.main()
