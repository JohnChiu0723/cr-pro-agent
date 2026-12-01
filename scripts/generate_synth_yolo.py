"""用競技場截圖和卡牌圖示貼出一份 YOLO 合成集。

真實 Roboflow / KataCR 資料還沒下載時，先靠隨機縮放、旋轉、側向染色確認
RTX 4070 的訓練迴圈。類別名稱帶 ally_ / enemy_，對得回 configs/cards.yaml。
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]


def list_card_sprites(cards_dir: Path, catalog) -> list[tuple[str, Path]]:
    found = []
    for path in sorted(cards_dir.glob("*.png")):
        name = path.stem.lower().replace("-", "_").replace(" ", "_")
        if catalog.get(name) is None:
            continue
        found.append((name, path))
    return found


def generate(
    *,
    background: Path,
    cards_dir: Path,
    out_dir: Path,
    catalog_path: Path,
    arena_path: Path,
    count: int = 128,
    val_ratio: float = 0.1,
    seed: int = 0,
    max_cards: int = 0,
) -> Path:
    import cv2
    import numpy as np

    from cr_agent.state.tables import load_arena, load_catalog

    if not background.is_file():
        raise FileNotFoundError(f"找不到背景 {background}")
    catalog = load_catalog(str(catalog_path))
    arena = load_arena(str(arena_path))
    sprites = list_card_sprites(cards_dir, catalog)
    if max_cards > 0:
        sprites = sprites[:max_cards]
    if not sprites:
        raise FileNotFoundError(f"{cards_dir} 裡沒有對得上卡表的 png")
    base = cv2.imread(str(background), cv2.IMREAD_COLOR)
    if base is None:
        raise FileNotFoundError(f"讀不到背景 {background}")
    height, width = base.shape[:2]
    ref_w, ref_h = arena.device_size
    sx = width / float(ref_w)
    sy = height / float(ref_h)
    mask = _walkable_mask(height, width, arena, sx, sy)
    loaded = []
    for name, path in sprites:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            continue
        loaded.append((name, _to_bgra(image)))
    if not loaded:
        raise FileNotFoundError(f"{cards_dir} 的 png 讀取失敗")
    names = [f"{side}_{name}" for side in ("ally", "enemy") for name, _image in loaded]
    class_of = {name: index for index, name in enumerate(names)}
    rng = random.Random(seed)
    order = list(range(count))
    rng.shuffle(order)
    n_val = 0 if count < 2 else min(count - 1, max(1, int(round(count * val_ratio))))
    val_ids = set(order[:n_val])
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    for index in range(count):
        split = "val" if index in val_ids else "train"
        canvas, lines = _compose(base, loaded, class_of, mask, rng, np)
        stem = f"synth_{index:04d}"
        image_path = out_dir / "images" / split / f"{stem}.jpg"
        label_path = out_dir / "labels" / split / f"{stem}.txt"
        cv2.imwrite(str(image_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if n_val == 0:
        _duplicate_first(out_dir)
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(_data_yaml(out_dir, names), encoding="utf-8")
    print(f"合成資料集 {out_dir}：{count} 張、類別 {len(names)} → {yaml_path}")
    return yaml_path


def _data_yaml(out_dir: Path, names: list[str]) -> str:
    lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines.extend(f"  {index}: {name}" for index, name in enumerate(names))
    return "\n".join(lines) + "\n"


def _duplicate_first(out_dir: Path) -> None:
    import shutil

    images = sorted((out_dir / "images" / "train").glob("*.jpg"))
    if not images:
        return
    image = images[0]
    label = out_dir / "labels" / "train" / f"{image.stem}.txt"
    shutil.copy2(image, out_dir / "images" / "val" / image.name)
    if label.is_file():
        shutil.copy2(label, out_dir / "labels" / "val" / label.name)


def _walkable_mask(height: int, width: int, arena, sx: float, sy: float):
    import cv2
    import numpy as np

    mask = np.zeros((height, width), np.uint8)
    left, top, right, bottom = _scale_quad(arena.roi, sx, sy, width, height)
    cv2.rectangle(mask, (left, top), (right, bottom), 1, thickness=-1)
    raw = mask.copy()
    kernel = np.ones((9, 9), np.uint8)
    eroded = cv2.erode(mask, kernel)
    if int(eroded.sum()) >= 100:
        mask = eroded
    for roi in getattr(arena, "tower_rois", {}).values():
        box = _scale_quad(roi, sx, sy, width, height)
        pad = 8
        cv2.rectangle(
            mask,
            (max(0, box[0] - pad), max(0, box[1] - pad)),
            (min(width - 1, box[2] + pad), min(height - 1, box[3] + pad)),
            0,
            thickness=-1,
        )
    if int(mask.sum()) < 100:
        return raw
    return mask


def _scale_quad(quad, sx: float, sy: float, width: int, height: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = quad
    return (
        max(0, min(width - 1, int(round(left * sx)))),
        max(0, min(height - 1, int(round(top * sy)))),
        max(0, min(width - 1, int(round(right * sx)))),
        max(0, min(height - 1, int(round(bottom * sy)))),
    )


def _to_bgra(image):
    import cv2

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


def _compose(base, loaded, class_of, mask, rng: random.Random, np):
    canvas = base.copy()
    gain = rng.uniform(0.9, 1.1)
    bias = rng.uniform(-8.0, 8.0)
    canvas = np.clip(canvas.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    height, width = canvas.shape[:2]
    arena_width = max(32, int(mask.shape[1] * 0.8))
    boxes: list[tuple[int, int, int, int]] = []
    lines: list[str] = []
    instances = rng.randint(2, 5)
    for _ in range(instances):
        name, image = loaded[rng.randrange(len(loaded))]
        side = "ally" if rng.random() < 0.5 else "enemy"
        sprite = _transform(image, side, arena_width, rng)
        placed = _try_place(canvas, sprite, mask, boxes, rng, np)
        if placed is None:
            continue
        x0, y0, x1, y1 = placed
        lines.append(_yolo_line(class_of[f"{side}_{name}"], x0, y0, x1, y1, width, height))
    if not lines:
        name, image = loaded[0]
        side = "ally"
        sprite = _transform(image, side, arena_width, rng, angle=0.0, scale=0.08)
        center = _mask_center(mask)
        left = int(center[0] - sprite.shape[1] / 2)
        top = int(center[1] - sprite.shape[0] / 2)
        box = _alpha_paste(canvas, sprite, left, top)
        if box is not None:
            lines.append(_yolo_line(class_of[f"{side}_{name}"], *box, width, height))
    return canvas, lines


def _mask_center(mask) -> tuple[float, float]:
    import numpy as np

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return mask.shape[1] / 2, mask.shape[0] / 2
    return float(xs.mean()), float(ys.mean())


def _transform(image, side: str, arena_width: int, rng: random.Random, angle: float | None = None, scale: float | None = None):
    import cv2

    tinted = _tint(image, side)
    base = arena_width * (rng.uniform(0.045, 0.11) if scale is None else scale)
    source_h, source_w = tinted.shape[:2]
    ratio = base / max(source_h, source_w, 1)
    resized = cv2.resize(
        tinted,
        (max(8, int(source_w * ratio)), max(8, int(source_h * ratio))),
        interpolation=cv2.INTER_AREA,
    )
    degrees = rng.uniform(-28.0, 28.0) if angle is None else angle
    height, width = resized.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    bound_w = int(height * sin + width * cos)
    bound_h = int(height * cos + width * sin)
    matrix[0, 2] += bound_w / 2 - width / 2
    matrix[1, 2] += bound_h / 2 - height / 2
    return cv2.warpAffine(
        resized,
        matrix,
        (max(1, bound_w), max(1, bound_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _tint(image, side: str):
    import numpy as np

    out = image.copy()
    blue = out[:, :, 0].astype(np.int16)
    red = out[:, :, 2].astype(np.int16)
    if side == "enemy":
        out[:, :, 2] = np.clip(red + 48, 0, 255).astype(np.uint8)
        out[:, :, 0] = np.clip(blue * 0.65, 0, 255).astype(np.uint8)
    else:
        out[:, :, 0] = np.clip(blue + 48, 0, 255).astype(np.uint8)
        out[:, :, 2] = np.clip(red * 0.65, 0, 255).astype(np.uint8)
    return out


def _try_place(canvas, sprite, mask, boxes, rng: random.Random, np):
    import numpy as np

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    sprite_h, sprite_w = sprite.shape[:2]
    for _ in range(40):
        pick = rng.randrange(len(xs))
        left = int(xs[pick] - sprite_w / 2)
        top = int(ys[pick] - sprite_h / 2)
        if left < 0 or top < 0 or left + sprite_w > canvas.shape[1] or top + sprite_h > canvas.shape[0]:
            continue
        cover = mask[top : top + sprite_h, left : left + sprite_w]
        if cover.size == 0 or float(cover.mean()) < 0.75:
            continue
        candidate = (left, top, left + sprite_w, top + sprite_h)
        if any(_iou(candidate, old) > 0.35 for old in boxes):
            continue
        box = _alpha_paste(canvas, sprite, left, top)
        if box is None:
            continue
        boxes.append(box)
        return box
    return None


def _alpha_paste(canvas, sprite, left: int, top: int):
    import numpy as np

    height, width = canvas.shape[:2]
    sprite_h, sprite_w = sprite.shape[:2]
    if left >= width or top >= height or left + sprite_w <= 0 or top + sprite_h <= 0:
        return None
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(width, left + sprite_w), min(height, top + sprite_h)
    crop = sprite[y0 - top : y0 - top + (y1 - y0), x0 - left : x0 - left + (x1 - x0)]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    color = crop[:, :, :3].astype(np.float32)
    visible = alpha[:, :, 0] > 0.08
    if not bool(visible.any()):
        return None
    dest = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = np.clip(color * alpha + dest * (1.0 - alpha), 0, 255).astype(np.uint8)
    ys, xs = np.where(visible)
    return x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / float(area_a + area_b - inter)


def _yolo_line(class_id: int, x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> str:
    cx = ((x0 + x1) / 2.0) / width
    cy = ((y0 + y1) / 2.0) / height
    box_w = (x1 - x0) / width
    box_h = (y1 - y0) / height
    cx = min(1.0, max(0.0, cx))
    cy = min(1.0, max(0.0, cy))
    box_w = min(1.0, max(0.0, box_w))
    box_h = min(1.0, max(0.0, box_h))
    return f"{class_id} {cx:.6f} {cy:.6f} {box_w:.6f} {box_h:.6f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="貼卡牌圖示，產生帶 YOLO 框的合成訓練集")
    parser.add_argument("--background", default=str(ROOT / "sample_battle.png"))
    parser.add_argument("--cards", default=str(ROOT / "assets" / "cards"))
    parser.add_argument("--catalog", default=str(ROOT / "configs" / "cards.yaml"))
    parser.add_argument("--arena", default=str(ROOT / "configs" / "arena_calibration.yaml"))
    parser.add_argument("--out", default=str(ROOT / "data" / "yolo_dataset_synth"))
    parser.add_argument("--images", type=int, default=128)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-cards", type=int, default=0, help="0 表示使用全部對得上卡表的圖示")
    args = parser.parse_args()
    try:
        generate(
            background=Path(args.background),
            cards_dir=Path(args.cards),
            out_dir=Path(args.out),
            catalog_path=Path(args.catalog),
            arena_path=Path(args.arena),
            count=args.images,
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_cards=args.max_cards,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
