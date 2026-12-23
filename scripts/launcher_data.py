"""Read-only views over artifacts that may be replaced by a running trainer."""
from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path


def open_shared(path: Path):
    """Request delete sharing; legacy Windows replacement can still require a closed target."""
    if os.name != "nt":
        return path.open("rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(fd, "rb")


def read_shared(path: Path) -> str:
    with open_shared(path) as file:
        if path.suffix == ".log":
            file.seek(max(0, os.fstat(file.fileno()).st_size - 65536))
        raw = file.read()
    return raw.decode("utf-8", errors="replace")


def rows(file):
    for line in file:
        try:
            row = json.loads(line, parse_constant=lambda s: None)
        except (ValueError, RecursionError):
            continue
        if isinstance(row, dict):
            yield row


def read_matches(root: Path) -> list[dict]:
    result = []
    paths = sorted((root / "runs/live").glob("*/metrics.jsonl"), reverse=True)[:20]
    for path in paths:
        plays = defaultdict(list)
        matches = []
        try:
            with open_shared(path) as file:
                for row in rows(file):
                    kind = row.get("kind")
                    key = row.get("match") if kind == "play" else row.get("matches")
                    if type(key) is not int:
                        key = len(matches) + 1
                    if kind == "play":
                        plays[key].append({k: row.get(k) for k in ("card", "t", "elixir", "cost")})
                    if kind == "match":
                        matches.append({**row, "matches": key, "run": path.parent.name, "timeline": plays.pop(key, [])})
        except OSError:
            continue
        result.extend(reversed(matches))
        if len(result) >= 40:
            break
    return result[:40]


PROGRESS = re.compile(r"\b(\d+)\s*/\s*(\d+)\s+states\b")
RATE = re.compile(r"\b(\d+(?:\.\d+)?)/s interval")
ELAPSED = re.compile(r"\|\s*(\d+(?:\.\d+)?)s\s*\|")


def stage_progress(base, status, read, started):
    iteration, name = status.get("iteration"), status.get("stage")
    if type(iteration) is not int or not isinstance(name, str) or not re.fullmatch(r"[a-z-]+", name):
        return None
    paths = []
    for path in (base / f"round-{iteration}").glob(f".{name}-*/child.log"):
        try:
            paths.append((path.stat().st_mtime, path))
        except OSError:
            pass
    if not paths:
        return None
    try:
        _, latest = max(paths)
        progress = {}
        if started is not None:
            progress["elapsed"] = max(0, time.time() - started)
        lines = read(latest).splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        match = PROGRESS.search(line)
        if not match:
            continue
        done, total = map(int, match.groups())
        if 0 <= done <= total and total > 0:
            progress.update(done=done, total=total)
            elapsed = ELAPSED.search(line)
            if elapsed:
                seconds = float(elapsed[1])
                progress["elapsed"] = seconds
                if seconds > 0 and done > 0:
                    progress["eta"] = (total - done) * seconds / done
            break
    # 每次回報的推論速度，供主控台畫曲線。
    rates = [float(m[1]) for m in map(RATE.search, lines) if m][-120:]
    if rates:
        progress["rates"] = rates
    return progress
