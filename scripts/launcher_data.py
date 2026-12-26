"""Read-only views over artifacts that may be replaced by a running trainer."""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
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


class MatchBook:
    """Finished live matches: the launcher's own runs and the automatic battles, newest first."""

    limit = 60

    def __init__(self, root: Path):
        self.root = root
        self.cache = {}

    def cached(self, path, parse):
        try:
            stat = path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            if self.cache.get(path, (None,))[0] != key:
                with open_shared(path) as file:
                    self.cache[path] = (key, parse(file))
            return self.cache[path][1]
        except OSError:
            return []

    @staticmethod
    def session(file):
        plays = defaultdict(list)
        matches = []
        for row in rows(file):
            kind = row.get("kind")
            if kind not in ("play", "match"):
                continue
            key = row.get("match") if kind == "play" else row.get("matches")
            if type(key) is not int:
                key = len(matches) + 1
            if kind == "play":
                plays[key].append({k: row.get(k) for k in ("card", "t", "elixir", "cost")})
            else:
                matches.append(dict(matches=key, outcome=row.get("outcome"), plays=row.get("plays"),
                                    react=row.get("react_ms_p50"), timeline=plays.pop(key, [])))
        return matches

    def automatic(self):
        """Matches played by scripts/auto_battle.py, here or in another checkout of this project."""
        logs = [*self.root.glob("runs/autoplay/*/matches.jsonl"),
                *self.root.glob(".claude/worktrees/*/runs/autoplay/*/matches.jsonl")]
        for log in logs:
            for row in self.cached(log, lambda file: list(rows(file))):
                ended, folder = row.get("ended_at"), row.get("folder")
                if row.get("mode") == "battle" and isinstance(ended, str) and re.fullmatch(r"match\d+", str(folder)):
                    yield dict(id=f"{log.parent.name}/{folder}", at=ended, outcome=row.get("outcome"),
                               plays=row.get("plays"), version=row.get("round"), react=row.get("react_ms_p50"),
                               path=log.parent / folder / "metrics.jsonl")

    def read(self):
        found = []
        for path in sorted((self.root / "runs/live").glob("*/metrics.jsonl"), reverse=True)[:20]:
            stamp = re.sub(r"^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d).*", r"\1-\2-\3T\4:\5:\6", path.parent.name)
            found += [dict(match, id=f"{path.parent.name}/{match['matches']}", at=stamp, version=None)
                      for match in self.cached(path, self.session)]
        automatic = list(self.automatic())
        found = sorted(found + automatic, key=lambda match: match["at"], reverse=True)
        tally = {}
        for match in automatic:
            if match["version"] is not None and match["outcome"] in ("victory", "defeat", "draw"):
                tally.setdefault(match["version"], Counter())[match["outcome"]] += 1
        result = []
        for match in found[:self.limit]:
            match = dict(match)
            if path := match.pop("path", None):
                played = self.cached(path, self.session)
                match["timeline"] = played[-1]["timeline"] if played else []
            match.pop("matches", None)
            result.append(match)
        return dict(matches=result, tally=[dict(version=v, **c) for v, c in sorted(tally.items())])
