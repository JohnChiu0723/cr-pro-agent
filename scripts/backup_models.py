"""把不能重生的模型和訓練資料備份到專案外。

只複製還沒備份過的檔案，不刪除、不覆蓋已有備份，也不碰正在寫入的檔案。
備份和專案在同一顆硬碟時，擋得住誤刪和寫壞，擋不住硬碟故障。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 每一輪的檔案寫好後就不再改；best.pt 和 state.json 會被訓練程式替換，開著會讓它失敗，所以不讀。
PATTERNS = (
    "models/*.pt", "models/*.json", "models/firstlight/*.pt", "models/firstlight/*.json",
    "runs/crforge/base/*.pt", "runs/detector_real/*.pt",
    "runs/crforge/*/round-*/policy.pt", "runs/crforge/*/round-*/value.pt", "runs/crforge/*/keep-*.pt",
    "runs/crforge/*/round-*/*.metrics.json", "runs/crforge/*/eval-*.json",
)
DATA_PATTERNS = ("runs/crforge/*/round-*/data/*",)
SETTLE_S = 60


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def backup(source_root: Path, target_root: Path, patterns, *, now=None) -> dict:
    now = time.time() if now is None else now
    done = {"copied": [], "kept": 0, "busy": [], "bytes": 0}
    for source in sorted({p for pattern in patterns for p in source_root.glob(pattern) if p.is_file()}):
        info = source.stat()
        relative = source.relative_to(source_root)
        if now - info.st_mtime < SETTLE_S:
            done["busy"].append(str(relative))
            continue
        target = target_root / relative
        if target.exists():
            old = target.stat()
            if (old.st_size, int(old.st_mtime)) == (info.st_size, int(info.st_mtime)):
                done["kept"] += 1
                continue
            # 內容換過的檔案另存一份，舊的留著。
            target = target.with_name(f"{target.stem}.{int(info.st_mtime)}{target.suffix}")
            if target.exists():
                done["kept"] += 1
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        shutil.copy2(source, partial)
        if digest(partial) != digest(source):
            partial.unlink()
            raise OSError(f"備份後內容不一致：{relative}")
        os.replace(partial, target)
        done["copied"].append(str(relative))
        done["bytes"] += info.st_size
    return done


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--target", type=Path, required=True, help="備份資料夾，必須在專案外。")
    parser.add_argument("--no-data", action="store_true", help="只備份模型，不含訓練資料。")
    args = parser.parse_args(argv)
    source, target = args.source.resolve(), args.target.resolve()
    if target.is_relative_to(source):
        parser.error("--target 必須在專案資料夾外")
    result = backup(source, target, PATTERNS + (() if args.no_data else DATA_PATTERNS))
    print(f"新備份 {len(result['copied'])} 個檔案（{result['bytes'] / 2**20:.0f} MB），"
          f"已有 {result['kept']} 個，剛寫好先跳過 {len(result['busy'])} 個。\n位置：{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
