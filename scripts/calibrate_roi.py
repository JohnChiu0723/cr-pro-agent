"""把校正框畫在 720×1280 的截圖上，並印出聖水、手牌就緒與塔血比例。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.perception.capture import ImageOrVideoSource
from cr_agent.perception.hp_reader import crop, hp_ratio
from cr_agent.perception.hud_reader import TemplateCardClassifier, elixir_from_image, is_ready
from cr_agent.state.tables import load_arena


def read_overlay(image, arena, classifier=None) -> dict:
    """image 是已經對齊 720×1280 的 RGB 圖。"""
    elixir = None
    if arena.elixir_roi is not None:
        elixir = elixir_from_image(crop(image, arena.elixir_roi))
    hands = []
    names = []
    for index, roi in enumerate(arena.hand_rois):
        patch = crop(image, roi)
        hands.append(is_ready(patch))
        names.append(None if classifier is None else classifier.identify(patch))
    next_name = None
    if arena.next_roi is not None and classifier is not None:
        next_name = classifier.identify(crop(image, arena.next_roi))
    towers = {}
    for name, roi in arena.tower_rois.items():
        towers[name] = hp_ratio(crop(image, roi))
    return {
        "own_elixir": elixir,
        "hands_ready": hands,
        "hand_names": names,
        "next_card": next_name,
        "towers": towers,
    }


def draw_overlay(image, arena):
    import cv2

    canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    boxes = []
    if arena.elixir_roi is not None:
        boxes.append((arena.elixir_roi, (180, 80, 220), "elixir"))
    for index, roi in enumerate(arena.hand_rois):
        boxes.append((roi, (40, 180, 40), f"hand{index}"))
    if arena.next_roi is not None:
        boxes.append((arena.next_roi, (200, 180, 40), "next"))
    for name, roi in arena.tower_rois.items():
        boxes.append((roi, (40, 140, 220), name))
    for roi, color, label in boxes:
        left, top, right, bottom = (int(v) for v in roi)
        cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)
        cv2.putText(
            canvas,
            label,
            (left, max(16, top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    left, top, right, bottom = (int(v) for v in arena.roi)
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 220, 255), 2)
    for x, y in ((left, top), (right, top), (left, bottom), (right, bottom)):
        cv2.circle(canvas, (x, y), 6, (0, 220, 255), -1)
    return canvas


def calibrate(image_path: str, config_path: str, out_path: str) -> dict:
    import cv2

    arena = load_arena(config_path)
    source = ImageOrVideoSource(image_path, viewport_crop=arena.viewport_crop)
    frame = source.grab()
    source.close()
    if frame is None or frame.image is None:
        raise RuntimeError(f"讀不到畫面：{image_path}")
    cards = TemplateCardClassifier(Path(__file__).resolve().parents[1] / "assets" / "cards")
    readings = read_overlay(frame.image, arena, cards)
    canvas = draw_overlay(frame.image, arena)
    if not cv2.imwrite(out_path, canvas):
        raise RuntimeError(f"寫不了疊圖：{out_path}")
    return readings


def print_readings(readings: dict) -> None:
    elixir = readings["own_elixir"]
    print(f"own_elixir: {elixir if elixir is not None else 'none'}")
    for index, ready in enumerate(readings["hands_ready"]):
        name = readings.get("hand_names", [None] * len(readings["hands_ready"]))[index]
        shown = "none" if name is None else name
        print(f"hand[{index}] ready={ready} name={shown}")
    next_card = readings.get("next_card")
    print(f"next_card: {'none' if next_card is None else next_card}")
    for name, ratio in readings["towers"].items():
        shown = "none" if ratio is None else f"{ratio:.3f}"
        print(f"tower {name} hp_ratio={shown}")


def _is_toolbar_row(row) -> bool:
    """分頁列的中位色是淺灰，文字和圖示不會把中位數拉走。"""
    import numpy as np

    median = np.median(np.asarray(row)[:, :3], axis=0)
    spread = float(median.max() - median.min())
    luma = float(median.mean())
    return spread <= 14.0 and luma >= 168.0


def detect_toolbar_height(image, *, max_scan: int = 80, min_height: int = 12) -> int:
    """MuMu 頂部分頁列是一塊淺灰。從上往下量到遊戲畫面的第一列。"""
    import numpy as np

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        return 0
    height, width = array.shape[:2]
    if height < min_height + 8 or width < 32:
        return 0
    rgb = array[:, :, :3]
    limit = min(max_scan, height // 3)
    if limit <= min_height:
        return 0
    found = 0
    for y in range(limit):
        if _is_toolbar_row(rgb[y]):
            found = y + 1
            continue
        break
    if found < min_height or found >= limit:
        return 0
    return found


def viewport_crop_for(image):
    """裁掉頂部工具列後的客戶區框。沒有工具列就回 None。"""
    import numpy as np

    toolbar = detect_toolbar_height(image)
    if toolbar <= 0:
        return None
    array = np.asarray(image)
    return (0, int(toolbar), int(array.shape[1]), int(array.shape[0]))


def write_viewport_crop(config_path: str, crop) -> None:
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    if crop is None:
        rendered = "null"
    else:
        rendered = f"[{int(crop[0])}, {int(crop[1])}, {int(crop[2])}, {int(crop[3])}]"
    import re

    updated, count = re.subn(
        r"(?m)^viewport_crop:\s.*$",
        f"viewport_crop: {rendered}",
        text,
        count=1,
    )
    if count != 1:
        raise RuntimeError(f"設定檔沒有 viewport_crop：{config_path}")
    path.write_text(updated, encoding="utf-8")


def grab_raw_window(title: str):
    """抓模擬器客戶區，先不套 viewport_crop，才能量到工具列本身。"""
    from cr_agent.perception.capture import BetterCamCapture, find_window_rect

    camera = BetterCamCapture()
    camera.region = find_window_rect(title)
    camera.open()
    try:
        frame = camera.grab()
    finally:
        camera.close()
    if frame is None or frame.image is None:
        raise RuntimeError("bettercam 沒有拿到畫面")
    return frame.image


def align_window(raw, config_path: str):
    """量工具列、寫進校正檔，並回傳已經對齊 720×1280 的遊戲畫面。"""
    from cr_agent.perception.capture import prepare_window_image

    crop = viewport_crop_for(raw)
    if crop is None:
        print("沒有偵測到頂部純色工具列，viewport_crop 維持不變")
    else:
        write_viewport_crop(config_path, crop)
        print(f"viewport_crop: [{crop[0]}, {crop[1]}, {crop[2]}, {crop[3]}]")
    image = prepare_window_image(raw, crop)
    if image.shape[0] != 1280 or image.shape[1] != 720:
        raise RuntimeError(f"裁切後不是 720×1280，而是 {image.shape[1]}×{image.shape[0]}")
    return image, crop


def main() -> int:
    parser = argparse.ArgumentParser(description="把 ROI 畫到截圖上並讀一次數值")
    parser.add_argument("--image", default=None, help="截圖或影片的第一幀")
    parser.add_argument("--window-title", default=None, help="模擬器視窗標題。會偵測頂部工具列並寫入 viewport_crop")
    parser.add_argument("--config", default="configs/arena_calibration.yaml")
    parser.add_argument("--out", default="debug_roi_overlay.png")
    args = parser.parse_args()
    if args.window_title:
        try:
            raw = grab_raw_window(args.window_title)
        except RuntimeError as exc:
            print(exc)
            return 2
        image, _crop = align_window(raw, args.config)
        arena = load_arena(args.config)
        cards = TemplateCardClassifier(Path(__file__).resolve().parents[1] / "assets" / "cards")
        readings = read_overlay(image, arena, cards)
        import cv2

        canvas = draw_overlay(image, arena)
        if not cv2.imwrite(args.out, canvas):
            print(f"寫不了疊圖：{args.out}")
            return 2
        print_readings(readings)
        print(f"已寫入 {args.out}")
        return 0
    if not args.image or not Path(args.image).is_file():
        print("要給 --image，或用 --window-title 抓模擬器視窗")
        return 2
    readings = calibrate(args.image, args.config, args.out)
    print_readings(readings)
    print(f"已寫入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
