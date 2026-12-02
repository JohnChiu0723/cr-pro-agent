"""只用滑鼠的標框。labelImg 按鍵會閃退，所以這裡不接鍵盤。

py -3.12 scripts/label_boxes.py

左鍵拖框，右鍵刪掉點到的框。右邊點類別、翻頁、存檔。
class id 沿用 data/yolo_dataset/data.yaml，寫進 data/annotation/labels。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "annotation" / "images"
LABELS = ROOT / "data" / "annotation" / "labels"

# (class_id, 英文名, 畫面上的字)。id 對 data.yaml，不重排。
CLASSES = (
    (10, "ally_giant", "我方巨人"),
    (78, "enemy_giant", "敵方巨人"),
    (20, "ally_knight", "我方騎士"),
    (100, "enemy_knight", "敵方騎士"),
    (23, "ally_musketeer", "我方火槍"),
    (116, "enemy_musketeer", "敵方火槍"),
    (140, "enemy_spear_goblins", "敵方矛哥布林"),
    (34, "enemy_archers", "敵方弓箭手"),
    (111, "enemy_minions", "敵方飛兵"),
    (110, "enemy_mini_pekka", "敵方迷你皮卡"),
)
COLORS = (
    (40, 90, 220),
    (40, 40, 200),
    (40, 160, 220),
    (30, 120, 200),
    (180, 80, 40),
    (160, 60, 30),
    (40, 180, 40),
    (180, 180, 40),
    (180, 40, 180),
    (80, 80, 200),
)


_FONTS = {}


def _font(size: int):
    from PIL import ImageFont

    cached = _FONTS.get(size)
    if cached is not None:
        return cached
    chosen = ImageFont.load_default()
    for path in (r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\mingliu.ttc"):
        if Path(path).is_file():
            chosen = ImageFont.truetype(path, size)
            break
    _FONTS[size] = chosen
    return chosen


def paint_text(canvas, text: str, origin: tuple[int, int], size: int, color: tuple[int, int, int]) -> None:
    from PIL import Image, ImageDraw

    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(image).text(origin, text, font=_font(size), fill=(color[2], color[1], color[0]))
    canvas[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def class_index(class_id: int) -> int:
    for index, (cid, _name, _label) in enumerate(CLASSES):
        if cid == class_id:
            return index
    return 0


def load_boxes(path: Path, width: int, height: int) -> list[tuple[int, int, int, int, int]]:
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(part) for part in parts[1:])
        x1 = int(round((cx - bw / 2) * width))
        y1 = int(round((cy - bh / 2) * height))
        x2 = int(round((cx + bw / 2) * width))
        y2 = int(round((cy + bh / 2) * height))
        boxes.append((class_id, x1, y1, x2, y2))
    return boxes


def save_boxes(path: Path, boxes, width: int, height: int) -> None:
    lines = []
    for class_id, x1, y1, x2, y2 in boxes:
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        cx = ((left + right) / 2) / width
        cy = ((top + bottom) / 2) / height
        bw = (right - left) / width
        bh = (bottom - top) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="只用滑鼠的標框工具")
    parser.add_argument(
        "--workdir",
        default=str(ROOT / "data" / "annotation"),
        help="標註工作區（內含 images/ 與 labels/）。預設 data/annotation",
    )
    args = parser.parse_args()
    global IMAGES, LABELS
    IMAGES = Path(args.workdir) / "images"
    LABELS = Path(args.workdir) / "labels"

    if not IMAGES.is_dir():
        print(f"找不到圖片目錄：{IMAGES}\n請用 --workdir 指向正確工作區（例如 data/annotation 或 data/annotation_spear）")
        return 2
    files = sorted(IMAGES.glob("*.jpg"), key=lambda path: path.name)
    if not files:
        print(f"{IMAGES} 沒有 jpg")
        return 2
    LABELS.mkdir(parents=True, exist_ok=True)
    state = {
        "index": 0,
        "selected": 0,
        "boxes": [],
        "drag": None,
        "image": None,
        "scale": 1.0,
        "dirty": False,
    }

    def current_path() -> Path:
        return files[state["index"]]

    def load_current() -> None:
        image = cv2.imread(str(current_path()))
        if image is None:
            raise RuntimeError(f"讀不到 {current_path()}")
        state["image"] = image
        height, width = image.shape[:2]
        state["scale"] = min(1.0, 940 / height, 1100 / width)
        state["boxes"] = load_boxes(LABELS / f"{current_path().stem}.txt", width, height)
        state["dirty"] = False
        state["drag"] = None

    def persist() -> None:
        image = state["image"]
        height, width = image.shape[:2]
        save_boxes(LABELS / f"{current_path().stem}.txt", state["boxes"], width, height)
        state["dirty"] = False

    def to_image(px: int, py: int) -> tuple[int, int]:
        scale = state["scale"]
        return int(round(px / scale)), int(round(py / scale))

    def hit_box(px: int, py: int) -> int | None:
        ix, iy = to_image(px, py)
        for index in range(len(state["boxes"]) - 1, -1, -1):
            _cid, x1, y1, x2, y2 = state["boxes"][index]
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            if left <= ix <= right and top <= iy <= bottom:
                return index
        return None

    buttons = []

    def rebuild_buttons(panel_x: int, panel_h: int) -> None:
        buttons.clear()
        y = 12
        for index, (_cid, _name, label) in enumerate(CLASSES):
            buttons.append((panel_x + 10, y, panel_x + 250, y + 36, ("class", index), label))
            y += 42
        y = panel_h - 168
        for key, label in (
            ("prev", "上一張"),
            ("next", "下一張"),
            ("save", "存檔"),
            ("empty", "存成空場"),
        ):
            buttons.append((panel_x + 10, y, panel_x + 250, y + 34, ("nav", key), label))
            y += 40

    def on_mouse(event, x, y, _flags, _param) -> None:
        image = state["image"]
        scale = state["scale"]
        view_w = int(image.shape[1] * scale)
        if event == cv2.EVENT_LBUTTONDOWN and x < view_w:
            state["drag"] = (x, y, x, y)
            return
        if event == cv2.EVENT_MOUSEMOVE and state["drag"] is not None:
            x0, y0, _x1, _y1 = state["drag"]
            state["drag"] = (x0, y0, x, y)
            return
        if event == cv2.EVENT_LBUTTONUP and state["drag"] is not None:
            x0, y0, x1, y1 = state["drag"]
            state["drag"] = None
            if abs(x1 - x0) < 4 or abs(y1 - y0) < 4:
                return
            ix0, iy0 = to_image(x0, y0)
            ix1, iy1 = to_image(x1, y1)
            class_id = CLASSES[state["selected"]][0]
            state["boxes"].append((class_id, ix0, iy0, ix1, iy1))
            state["dirty"] = True
            persist()
            return
        if event == cv2.EVENT_RBUTTONDOWN and x < view_w:
            found = hit_box(x, y)
            if found is not None:
                state["boxes"].pop(found)
                state["dirty"] = True
                persist()
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for left, top, right, bottom, action, _label in buttons:
            if left <= x <= right and top <= y <= bottom:
                kind, value = action
                if kind == "class":
                    state["selected"] = value
                    return
                if value == "save":
                    persist()
                    return
                if value == "empty":
                    state["boxes"] = []
                    persist()
                    return
                if value == "prev" and state["index"] > 0:
                    persist()
                    state["index"] -= 1
                    load_current()
                    return
                if value == "next" and state["index"] + 1 < len(files):
                    persist()
                    state["index"] += 1
                    load_current()
                return

    load_current()
    window = "label boxes"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        image = state["image"]
        scale = state["scale"]
        view = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        for class_id, x1, y1, x2, y2 in state["boxes"]:
            color = COLORS[class_index(class_id)]
            p1 = (int(round(min(x1, x2) * scale)), int(round(min(y1, y2) * scale)))
            p2 = (int(round(max(x1, x2) * scale)), int(round(max(y1, y2) * scale)))
            cv2.rectangle(view, p1, p2, color, 2)
            paint_text(view, CLASSES[class_index(class_id)][2], (p1[0], max(0, p1[1] - 22)), 16, color)
        if state["drag"] is not None:
            x0, y0, x1, y1 = state["drag"]
            cv2.rectangle(view, (x0, y0), (x1, y1), COLORS[state["selected"]], 1)
        panel = np.full((view.shape[0], 270, 3), 32, np.uint8)
        canvas = np.hstack([view, panel])
        rebuild_buttons(view.shape[1], canvas.shape[0])
        for left, top, right, bottom, action, label in buttons:
            kind, value = action
            active = kind == "class" and value == state["selected"]
            cv2.rectangle(canvas, (left, top), (right, bottom), (70, 110, 70) if active else (60, 60, 60), -1)
            paint_text(canvas, label, (left + 8, top + 6), 18, (240, 240, 240))
        title = f"{state['index'] + 1}/{len(files)}  {current_path().name}  框 {len(state['boxes'])}"
        paint_text(canvas, title, (8, 4), 18, (255, 255, 255))
        cv2.imshow(window, canvas)
        key = cv2.waitKey(20)
        if key == 27:
            # Esc 只是關掉視窗，不當標註快捷鍵。labelImg 的鍵盤路徑會閃退。
            persist()
            break
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            persist()
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
