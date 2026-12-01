"""把 KataCR 的去背切片貼上競技場背景，做成 YOLOv11 用的資料集。

素材布局跟 README_en.md 一樣：`images/segment/<類別>/<類別>_<0|1>_編號.png`，
0 是下方我方、1 是上方敵方；背景在 `images/segment/backgrounds/`。
`bar`、`text`、`emote`、`clock`、`elixir` 這類介面不進資料集。
類別名收成卡表鍵值，並留下 `ally_`、`enemy_` 與 `_evo`。
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import generate_synth_yolo as synth

DEFAULT_SOURCE = ROOT / "data" / "katacr_raw"
DEFAULT_OUT = ROOT / "data" / "yolo_dataset"
DEFAULT_CARDS = ROOT / "configs" / "cards.yaml"

# 純介面或特效，不是場上的兵、建築、法術或防禦塔。
_UI = {
    "bar",
    "bar-level",
    "text",
    "big-text",
    "small-text",
    "emote",
    "clock",
    "elixir",
    "selected",
    "dirt",
    "background-items",
    "backgrounds",
    "evolution-symbol",
}
# 切片資料夾名和卡表不一致的那些。進化後綴另外剝掉。
_ALIAS = {
    "archer": "archers",
    "skeleton": "skeletons",
    "bat": "bats",
    "goblin": "goblins",
    "barbarian": "barbarians",
    "elite_barbarian": "elite_barbarians",
    "royal_hog": "royal_hogs",
    "wall_breaker": "wall_breakers",
    "spear_goblin": "spear_goblins",
    "minion": "minions",
    "guard": "guards",
    "skeleton_dragon": "skeleton_dragons",
    "royal_recruit": "royal_recruits",
    "queen_tower": "tower_princess",
    "cannoneer_tower": "cannoneer",
    "dagger_duchess_tower": "dagger_duchess",
    "phoenix_big": "phoenix",
    "phoenix_egg": "phoenix",
    "phoenix_small": "phoenix",
    "elixir_golem_big": "elixir_golem",
    "elixir_golem_mid": "elixir_golemite",
    "elixir_golem_small": "elixir_golemite",
    "lava_pup": "lava_hound",
    "golemite": "golem",
    "rascal_boy": "rascals",
    "rascal_girl": "rascals",
    "bomb": "bomb_tower",
    "axe": "executioner",
    "zappy": "zappies",
    "goblin_ball": "goblin_barrel",
    "tesla_shock": "tesla",
}


def is_ui_class(name: str) -> bool:
    token = str(name).strip().lower().replace("_", "-")
    if token in _UI:
        return True
    if token.endswith(("-bar", "-symbol", "-text", "-skill")):
        return True
    return False


def card_from_folder(folder: str, catalog) -> tuple[str, bool] | None:
    """切片資料夾 → (卡表鍵, 是否進化)。對不到卡表或是介面就回 None。"""
    from cr_agent.state.tables import resolve_card_name

    if is_ui_class(folder):
        return None
    text = str(folder).strip().lower().replace("_", "-")
    evo = "-evolution" in text
    if evo:
        text = text.replace("-evolution", "")
    text = text.strip("-")
    if not text or is_ui_class(text):
        return None
    snake = text.replace("-", "_")
    snake = _ALIAS.get(snake, snake)
    resolved = resolve_card_name(snake)
    resolved = _ALIAS.get(resolved, resolved)
    if catalog.get(resolved) is None:
        return None
    card = catalog.get(resolved)
    return card.name, evo


def class_name(side: str, card: str, evolved: bool) -> str:
    stem = f"{side}_{card}"
    if evolved:
        return f"{stem}_evo"
    return stem


def side_from_filename(folder: str, filename: str) -> str | None:
    """`hog-rider_0_0001.png` 的 0 是我方、1 是敵方。"""
    prefix = f"{folder}_"
    stem = Path(filename).stem
    if not stem.startswith(prefix):
        return None
    token = stem[len(prefix) :].split("_", 1)[0]
    if token == "0":
        return "ally"
    if token == "1":
        return "enemy"
    return None


def index_sprites(segment_root: Path, catalog, *, per_side: int, seed: int) -> tuple[dict[str, list[Path]], list[str]]:
    rng = random.Random(seed)
    grouped: dict[str, list[Path]] = {}
    skipped: list[str] = []
    if not segment_root.is_dir():
        raise FileNotFoundError(f"找不到切片目錄 {segment_root}")
    for folder in sorted(path for path in segment_root.iterdir() if path.is_dir()):
        parsed = card_from_folder(folder.name, catalog)
        if parsed is None:
            if folder.name != "backgrounds":
                skipped.append(folder.name)
            continue
        card, evolved = parsed
        by_side: dict[str, list[Path]] = {"ally": [], "enemy": []}
        files = sorted(folder.glob("*.png"))
        for path in files:
            side = side_from_filename(folder.name, path.name)
            if side is None:
                continue
            by_side[side].append(path)
        if not by_side["ally"] and not by_side["enemy"]:
            skipped.append(folder.name)
            continue
        for side, paths in by_side.items():
            if not paths:
                continue
            chosen = paths if len(paths) <= per_side else rng.sample(paths, per_side)
            grouped.setdefault(class_name(side, card, evolved), []).extend(sorted(chosen))
    return grouped, skipped


def build_dataset(
    *,
    source: Path,
    out_dir: Path,
    catalog_path: Path,
    count: int = 3000,
    val_ratio: float = 0.1,
    seed: int = 0,
    per_side: int = 24,
) -> Path:
    import cv2
    import numpy as np

    from cr_agent.state.tables import load_catalog

    catalog = load_catalog(str(catalog_path))
    segment_root = source / "images" / "segment"
    backgrounds = sorted((segment_root / "backgrounds").glob("*.jpg"))
    if not backgrounds:
        backgrounds = sorted((source / "images" / "part2" / "background").glob("background*.jpg"))
    if not backgrounds:
        raise FileNotFoundError(f"{source} 裡沒有競技場背景")
    grouped, skipped = index_sprites(segment_root, catalog, per_side=per_side, seed=seed)
    if not grouped:
        raise FileNotFoundError(f"{segment_root} 沒有能對上卡表的切片")
    names = sorted(grouped)
    unmatched = [name for name in names if catalog.get(name) is None]
    if unmatched:
        raise ValueError("這些類別對不到卡表：" + ", ".join(unmatched))
    class_of = {name: index for index, name in enumerate(names)}
    loaded = _load_sprites(grouped, class_of, cv2)
    if not loaded:
        raise FileNotFoundError("切片圖讀取失敗")
    plates = []
    for path in backgrounds:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            plates.append(image)
    if not plates:
        raise FileNotFoundError("競技場背景讀取失敗")
    rng = random.Random(seed)
    n_valid = 0 if count < 2 else min(count - 1, max(1, int(round(count * val_ratio))))
    order = list(range(count))
    rng.shuffle(order)
    valid_ids = set(order[:n_valid])
    _reset_splits(out_dir)
    for index in range(count):
        split = "valid" if index in valid_ids else "train"
        background = plates[rng.randrange(len(plates))]
        canvas, lines = _compose(background, loaded, rng, np)
        stem = f"katacr_{index:05d}"
        image_path = out_dir / split / "images" / f"{stem}.jpg"
        label_path = out_dir / split / "labels" / f"{stem}.txt"
        cv2.imwrite(str(image_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if (index + 1) % 250 == 0 or index + 1 == count:
            print(f"已生成 {index + 1}/{count}", flush=True)
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(_data_yaml(out_dir, names), encoding="utf-8")
    train_n = len(list((out_dir / "train" / "images").glob("*.jpg")))
    valid_n = len(list((out_dir / "valid" / "images").glob("*.jpg")))
    print("略過：" + ", ".join(skipped))
    print(f"資料集 {out_dir}：train {train_n}、valid {valid_n}、類別 {len(names)} → {yaml_path}")
    return yaml_path


def _load_sprites(grouped: dict[str, list[Path]], class_of: dict[str, int], cv2) -> list[tuple[int, str, object]]:
    loaded = []
    for name, paths in grouped.items():
        class_id = class_of[name]
        side = "enemy" if name.startswith("enemy_") else "ally"
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                continue
            if max(image.shape[:2]) > 420 or min(image.shape[:2]) < 4:
                continue
            loaded.append((class_id, side, synth._to_bgra(image)))
    return loaded


def _reset_splits(out_dir: Path) -> None:
    for split in ("train", "valid"):
        for kind in ("images", "labels"):
            folder = out_dir / split / kind
            folder.mkdir(parents=True, exist_ok=True)
            for child in folder.iterdir():
                if child.is_file():
                    child.unlink()


def _data_yaml(out_dir: Path, names: list[str]) -> str:
    lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: train/images",
        "val: valid/images",
        "names:",
    ]
    lines.extend(f"  {index}: {name}" for index, name in enumerate(names))
    return "\n".join(lines) + "\n"


def _field_points(mask, side: str, np):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return xs, ys
    height = mask.shape[0]
    if side == "ally":
        keep = ys > height * 0.40
    else:
        keep = ys < height * 0.60
    if int(keep.sum()) >= 80:
        return xs[keep], ys[keep]
    return xs, ys


def _compose(background, loaded, rng: random.Random, np):
    canvas = background.copy()
    gain = rng.uniform(0.92, 1.08)
    bias = rng.uniform(-6.0, 6.0)
    canvas = np.clip(canvas.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    height, width = canvas.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    left, top = int(width * 0.06), int(height * 0.16)
    right, bottom = int(width * 0.94), int(height * 0.84)
    mask[top:bottom, left:right] = 1
    ally_points = _field_points(mask, "ally", np)
    enemy_points = _field_points(mask, "enemy", np)
    boxes: list[tuple[int, int, int, int]] = []
    lines: list[str] = []
    for _ in range(rng.randint(4, 8)):
        class_id, side, image = loaded[rng.randrange(len(loaded))]
        sprite = _vary(image, width, rng)
        points = ally_points if side == "ally" else enemy_points
        placed = _try_place(canvas, sprite, points, mask, boxes, rng, np)
        if placed is None:
            continue
        x0, y0, x1, y1 = placed
        lines.append(synth._yolo_line(class_id, x0, y0, x1, y1, width, height))
    if not lines:
        class_id, _side, image = loaded[0]
        sprite = _vary(image, width, rng, scale=1.0, angle=0.0)
        cx, cy = width // 2, height // 2
        box = synth._alpha_paste(canvas, sprite, int(cx - sprite.shape[1] / 2), int(cy - sprite.shape[0] / 2))
        if box is not None:
            lines.append(synth._yolo_line(class_id, *box, width, height))
    return canvas, lines


def _vary(image, arena_width: int, rng: random.Random, scale: float | None = None, angle: float | None = None):
    import cv2

    factor = rng.uniform(0.82, 1.18) if scale is None else scale
    target = max(8, int(max(image.shape[:2]) * factor))
    target = min(target, max(12, int(arena_width * 0.22)))
    source_h, source_w = image.shape[:2]
    ratio = target / max(source_h, source_w, 1)
    resized = cv2.resize(
        image,
        (max(8, int(source_w * ratio)), max(8, int(source_h * ratio))),
        interpolation=cv2.INTER_AREA,
    )
    degrees = rng.uniform(-16.0, 16.0) if angle is None else angle
    if abs(degrees) < 1.0:
        return resized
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


def _try_place(canvas, sprite, points, mask, boxes, rng: random.Random, np):
    xs, ys = points
    if len(xs) == 0:
        return None
    sprite_h, sprite_w = sprite.shape[:2]
    for _ in range(30):
        pick = rng.randrange(len(xs))
        left = int(xs[pick] - sprite_w / 2)
        top = int(ys[pick] - sprite_h / 2)
        if left < 0 or top < 0 or left + sprite_w > canvas.shape[1] or top + sprite_h > canvas.shape[0]:
            continue
        cover = mask[top : top + sprite_h, left : left + sprite_w]
        if cover.size == 0 or float(cover.mean()) < 0.7:
            continue
        candidate = (left, top, left + sprite_w, top + sprite_h)
        if any(synth._iou(candidate, old) > 0.3 for old in boxes):
            continue
        box = synth._alpha_paste(canvas, sprite, left, top)
        if box is None:
            continue
        boxes.append(box)
        return box
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="用 KataCR 去背切片合成 YOLO 訓練集")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--cards", default=str(DEFAULT_CARDS))
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-side", type=int, default=24, help="每一邊最多抽幾張切片")
    args = parser.parse_args()
    try:
        build_dataset(
            source=Path(args.source),
            out_dir=Path(args.out),
            catalog_path=Path(args.cards),
            count=args.count,
            val_ratio=args.val_ratio,
            seed=args.seed,
            per_side=args.per_side,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
