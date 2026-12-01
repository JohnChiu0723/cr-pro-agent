"""從 RoyaleAPI/cr-api-assets 批次下載卡圖，裁成手牌模板。

cards-150 的卡圖是 150×180，外圈是邊框，底部是聖水滴。
裁掉之後大約是 109×118，對手牌 ROI（約 108–110×118）的比例。
既有的 assets/cards/*.png 預設保留，要覆蓋才加 --overwrite。
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.state.tables import load_mapping, resolve_card_name, set_aliases


ROOT = Path(__file__).resolve().parents[1]
ASSET_FOLDERS = ("cards-150", "cards")
RAW_URL = "https://raw.githubusercontent.com/RoyaleAPI/cr-api-assets/master/{folder}/{name}.png"
LIST_URL = "https://api.github.com/repos/RoyaleAPI/cr-api-assets/contents/{folder}"
USER_AGENT = "cr-pro-agent"

# 在 150×180 的卡圖上量過：這塊內圖和手動截下來的手牌模板對得上。
CROP_LEFT = 19
CROP_TOP = 22
CROP_RIGHT = 128
CROP_BOTTOM = 140
CROP_WIDTH = 150
CROP_HEIGHT = 180


def card_keys(config_path: Path) -> list[str]:
    data = load_mapping(str(config_path))
    set_aliases({str(key): str(value) for key, value in (data.get("aliases") or {}).items()})
    keys: list[str] = []
    seen: set[str] = set()
    for raw in data.get("cards") or {}:
        name = resolve_card_name(str(raw))
        if not name or name in seen:
            continue
        seen.add(name)
        keys.append(name)
    return keys


def _request(url: str, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as handle:
        return handle.read()


def list_asset_names(folder: str) -> set[str] | None:
    """列目錄失敗時回 None，呼叫端改成直接試下載網址。"""
    try:
        import json

        payload = _request(LIST_URL.format(folder=folder), timeout=30.0)
        entries = json.loads(payload.decode("utf-8"))
    except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"警告：列不出 {folder} 目錄（{exc}），改成逐張嘗試下載")
        return None
    names: set[str] = set()
    if isinstance(entries, list):
        for item in entries:
            name = str(item.get("name") or "")
            if name.endswith(".png"):
                names.add(name)
    return names


def asset_slug(card_key: str) -> str:
    return card_key.replace("_", "-")


def download_png(card_key: str, available: dict[str, set[str] | None]) -> bytes | None:
    filename = f"{asset_slug(card_key)}.png"
    last_error: Exception | None = None
    tried = False
    for folder in ASSET_FOLDERS:
        names = available.get(folder)
        if names is not None and filename not in names:
            continue
        tried = True
        url = RAW_URL.format(folder=folder, name=asset_slug(card_key))
        try:
            return _request(url, timeout=30.0)
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
    if last_error is not None and tried:
        raise last_error
    return None


def crop_portrait(image):
    """裁掉外圈邊框與底部聖水滴，留下和手牌模板同比例的頭像。"""
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("圖太小")
    left = min(width - 1, max(0, width * CROP_LEFT // CROP_WIDTH))
    top = min(height - 1, max(0, height * CROP_TOP // CROP_HEIGHT))
    right = min(width, max(left + 1, width * CROP_RIGHT // CROP_WIDTH))
    bottom = min(height, max(top + 1, height * CROP_BOTTOM // CROP_HEIGHT))
    cropped = image[top:bottom, left:right]
    if cropped.size == 0:
        raise ValueError("裁切結果是空的")
    if cropped.ndim == 3 and cropped.shape[2] == 4:
        cropped = cropped[:, :, :3]
    return cropped


def save_card(payload: bytes, dest: Path) -> None:
    import cv2
    import numpy as np

    encoded = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("不是有效的 PNG")
    portrait = crop_portrait(image)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), portrait):
        raise RuntimeError(f"寫不了模板：{dest}")


def fetch_icons(config_path: Path, out_dir: Path, *, overwrite: bool = False) -> tuple[int, int, int]:
    try:
        import cv2  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("裁卡圖需要 opencv：py -3.12 -m pip install opencv-python") from exc
    keys = card_keys(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    available = {folder: list_asset_names(folder) for folder in ASSET_FOLDERS}
    downloaded = 0
    skipped = 0
    failed = 0
    for key in keys:
        dest = out_dir / f"{key}.png"
        if dest.is_file() and not overwrite:
            skipped += 1
            continue
        try:
            payload = download_png(key, available)
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"警告：{key} 下載失敗（{exc}）")
            failed += 1
            continue
        if payload is None:
            print(f"警告：{key} 在 cards-150 / cards 都沒有對應圖檔")
            failed += 1
            continue
        try:
            save_card(payload, dest)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"警告：{key} 裁切或寫入失敗（{exc}）")
            failed += 1
            continue
        downloaded += 1
    return downloaded, skipped, failed


def main() -> int:
    parser = argparse.ArgumentParser(description="下載並裁切全卡庫圖示")
    parser.add_argument("--cards", default="configs/cards.yaml")
    parser.add_argument("--out", default="assets/cards")
    parser.add_argument("--overwrite", action="store_true", help="覆蓋 assets/cards 裡已經有的模板")
    args = parser.parse_args()
    config_path = Path(args.cards)
    if not config_path.is_file():
        print(f"找不到卡表：{config_path}")
        return 2
    try:
        downloaded, skipped, failed = fetch_icons(config_path, Path(args.out), overwrite=args.overwrite)
    except RuntimeError as exc:
        print(exc)
        return 2
    print(f"成功下載：{downloaded}")
    print(f"跳過：{skipped}")
    print(f"失敗：{failed}")
    if downloaded == 0 and skipped == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
