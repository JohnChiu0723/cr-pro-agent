"""Execute a launcher-owned script with a cooperative stop signal."""
from __future__ import annotations

import argparse
import os
import runpy
import signal
import subprocess
import sys
import threading
from pathlib import Path


def parent_alive(pid: int) -> bool:
    if os.name != "nt":
        return os.getppid() == pid
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 5  # Don't stop on a permission failure.
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258
    finally:
        kernel.CloseHandle(handle)


def monitor(stop: Path, parent: int | None, finished: threading.Event) -> None:
    while not finished.wait(.3):
        if stop.exists() or (parent is not None and not parent_alive(parent)):
            signal.raise_signal(signal.SIGINT)
            if not finished.wait(15):
                try:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(os.getpid())],
                                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=5)
                finally:
                    os._exit(130)
            return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("target", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    target = args.target[1:] if args.target[:1] == ["--"] else args.target
    if not target:
        parser.error("missing target script")
    sys.argv[:] = target
    sys.path[0] = str(Path(target[0]).resolve().parent)
    finished = threading.Event()
    threading.Thread(target=monitor, args=(args.stop_file, args.parent_pid, finished), daemon=True).start()
    try:
        runpy.run_path(target[0], run_name="__main__")
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    finally:
        finished.set()


if __name__ == "__main__":
    main()
