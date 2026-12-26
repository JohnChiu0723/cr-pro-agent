"""用 KataCR 的真實標註畫面，加上本機競技場背景的合成畫面，做偵測器訓練集。

舊的 build_katacr_yolo.py 只有合成圖，驗證集也來自同一個產生器，分數不代表實戰。
這裡的真實畫面以「整段影片」切分，同一段不會同時出現在訓練與驗證。
類別順序沿用 data/yolo_dataset/data.canonical.yaml，class id 不變。
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import yaml

import build_katacr_yolo as katacr
import generate_synth_yolo as synth
from cr_agent.perception.detector import ARENA_CROP_XYXY
from cr_agent.state.tables import load_catalog

PART2 = ROOT / "data" / "katacr_raw" / "images" / "part2"
SEGMENT = ROOT / "data" / "katacr_raw" / "images" / "segment"
# KataCR 兩路相距 345 像素，本機裁圖後相距 374。
SPRITE_SCALE = 374.0 / 345.0
# 遊戲內示範畫面兩塔相距 412 像素，實戰 377。
DEMO_SCALE = 377.0 / 412.0
_TOWERS = frozenset({"tower_princess", "cannoneer", "dagger_duchess"})
# 一次出好幾隻的牌，合成時成群貼上。
_GROUPS = {
    "skeletons": 4, "goblins": 4, "spear_goblins": 3, "bats": 5, "minions": 3, "archers": 2,
    "guards": 3, "barbarians": 5, "wall_breakers": 2, "royal_hogs": 4, "elite_barbarians": 2,
    "zappies": 3, "skeleton_dragons": 2, "royal_recruits": 3, "rascals": 2,
}


def load_names(path: Path) -> list[str]:
    names = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    return [names[key] for key in sorted(names)] if isinstance(names, dict) else list(names)


def canonical_name(side: str, card: str, evolved: bool) -> str:
    return f"{side}_evo_{card}" if evolved else f"{side}_{card}"


def other_side(name: str) -> str:
    side, rest = name.split("_", 1)
    return f"{'enemy' if side == 'ally' else 'ally'}_{rest}"


def extend_names(names: list[str], extra) -> list[str]:
    """舊類別的編號不動，缺的那一側接在最後面。"""
    wanted = {*names, *extra}
    wanted |= {other_side(name) for name in wanted}
    return [*names, *sorted(wanted - set(names))]


def episode_of(rel: str) -> str:
    return "/".join(rel.split("/")[:2])


def is_val_episode(episode: str, ratio: float) -> bool:
    return int(hashlib.md5(episode.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < ratio


def map_label_lines(lines, katacr_names, class_of, catalog, dropped: Counter) -> list[str]:
    """KataCR 一列是 cls cx cy w h side …，side 0 是我方、1 是敵方。"""
    out = []
    for line in lines:
        parts = line.split()
        if len(parts) < 6:
            continue
        folder = katacr_names[int(float(parts[0]))]
        hit = katacr.card_from_folder(folder, catalog)
        if hit is None:
            dropped[folder] += 1
            continue
        if hit[0] in _TOWERS:
            # 塔由固定座標讀，不當單位學。合成背景上的塔也沒有標。
            dropped[folder] += 1
            continue
        side = "ally" if int(float(parts[5])) == 0 else "enemy"
        name = canonical_name(side, hit[0], hit[1])
        if name not in class_of:
            dropped[name] += 1
            continue
        out.append(" ".join([str(class_of[name]), *parts[1:5]]))
    return out


def median_backgrounds(raw_dirs: list[Path], window: int = 31, step: int = 24) -> list:
    """同一場連續畫面取中位數，走動的單位會消失，留下當時的塔況。"""
    x0, y0, x1, y1 = ARENA_CROP_XYXY
    plates = []
    for folder in raw_dirs:
        paths = sorted(folder.glob("*.jpg"))
        for start in range(25, len(paths) - window - 10, step):
            stack = [cv2.imread(str(p))[y0:y1, x0:x1] for p in paths[start : start + window]]
            plates.append(np.median(np.stack(stack), axis=0).astype(np.uint8))
    return plates


def load_sprites(catalog) -> dict[str, list]:
    grouped, _skipped = katacr.index_sprites(SEGMENT, catalog, per_side=10_000, seed=0)
    loaded: dict[str, list] = {}
    for raw_name, paths in grouped.items():
        side, card = raw_name.split("_", 1)
        name = canonical_name(side, card.removesuffix("_evo"), card.endswith("_evo"))
        if card in _TOWERS:
            continue
        images = [cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in paths]
        images = [synth._to_bgra(im) for im in images if im is not None and 4 <= min(im.shape[:2]) and max(im.shape[:2]) <= 420]
        if images:
            loaded[name] = images
    # 切片只有單側的類別，另一側先借用同一批圖，敵我由等級牌顏色區分。
    for name in list(loaded):
        loaded.setdefault(other_side(name), loaded[name])
    return loaded


def team_red(image):
    """我方單位身上的藍色布料換成紅色，當作敵方版本。"""
    hsv = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] > 98) & (hsv[..., 0] < 125) & (hsv[..., 1] > 90)
    hsv[..., 0][blue] = 177
    out = image.copy()
    out[..., :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return out


def load_extra_sprites(root: Path, scale: float) -> dict[str, list]:
    """遊戲內示範影片切出的單位，都是我方；敵方一半換成紅色布料、一半維持原樣。"""
    loaded: dict[str, list] = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        images = [cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in sorted(folder.glob("*.png"))]
        images = [_resize(synth._to_bgra(image), scale) for image in images if image is not None]
        if images:
            loaded[f"ally_{folder.name}"] = images
            loaded[f"enemy_{folder.name}"] = [team_red(image) for image in images] + images
    return loaded


def load_bars() -> dict[str, dict[str, list]]:
    out = {}
    for kind in ("bar-level", "bar"):
        out[kind] = {"ally": [], "enemy": []}
        for path in sorted((SEGMENT / kind).glob("*.png")):
            side = katacr.side_from_filename(kind, path.name)
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if side and image is not None:
                out[kind][side].append(synth._to_bgra(image))
    return out


def _resize(image, scale: float):
    h, w = image.shape[:2]
    mode = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (max(3, round(w * scale)), max(3, round(h * scale))), interpolation=mode)


def draw_badge(side: str, level: int):
    """訓練營是 1 到 5 級的方牌，KataCR 切片只有 11 級以上，低等級的自己畫。"""
    size, up = 17, 4
    fill = (62, 34, 205) if side == "enemy" else (225, 140, 40)
    edge = (40, 16, 120) if side == "enemy" else (130, 70, 15)
    big = np.zeros((size * up, size * up, 4), np.uint8)
    big[:] = (*edge, 255)
    cv2.rectangle(big, (2 * up, 2 * up), ((size - 2) * up, (size - 2) * up), (*fill, 255), -1)
    text = str(level)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.6, 6)
    cv2.putText(big, text, ((size * up - w) // 2, (size * up + h) // 2), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255, 255), 6)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def compose(plate, sprites, bars, class_of, own_deck, rng: random.Random, focus=(), focus_share: float = 0.0):
    canvas = np.clip(plate.astype(np.float32) * rng.uniform(0.92, 1.08) + rng.uniform(-6, 6), 0, 255).astype(np.uint8)
    height, width = canvas.shape[:2]
    enemy_names = [n for n in sprites if n.startswith("enemy_")]
    ally_names = [n for n in sprites if n.startswith("ally_")]
    deck_names = [n for n in ally_names if n[5:] in own_deck]
    items = []
    for _ in range(rng.randint(2, 10)):
        if focus and rng.random() < focus_share:
            name = rng.choice(focus)
        elif rng.random() < 0.55:
            name = rng.choice(enemy_names)
        else:
            name = rng.choice(deck_names if deck_names and rng.random() < 0.6 else ally_names)
        side, base = name.split("_", 1)
        cx, cy = rng.uniform(0.07, 0.93) * width, rng.uniform(0.14, 0.92) * height
        for _member in range(rng.randint(1, _GROUPS.get(base.removeprefix("evo_"), 1))):
            sprite = rng.choice(sprites[name])
            if rng.random() < 0.5:
                sprite = sprite[:, ::-1]
            sprite = _resize(sprite, SPRITE_SCALE * rng.uniform(0.92, 1.08))
            x = cx + rng.uniform(-38, 38)
            y = cy + rng.uniform(-38, 38)
            items.append((y + sprite.shape[0] / 2, x, y, sprite, name, side))
    items.sort(key=lambda item: item[0])
    owner = np.full((height, width), -1, np.int16)
    boxes = []
    overlays = []
    for _foot, x, y, sprite, name, side in items:
        left, top = int(x - sprite.shape[1] / 2), int(y - sprite.shape[0] / 2)
        if left < -8 or top < 10 or left + sprite.shape[1] > width + 8 or top + sprite.shape[0] > height:
            continue
        box = synth._alpha_paste(canvas, sprite, left, top)
        if box is None:
            continue
        index = len(boxes)
        ox0, oy0 = max(0, left), max(0, top)
        ox1, oy1 = min(width, left + sprite.shape[1]), min(height, top + sprite.shape[0])
        solid = sprite[oy0 - top : oy1 - top, ox0 - left : ox1 - left, 3] > 100
        owner[oy0:oy1, ox0:ox1][solid] = index
        boxes.append((box, name, int(solid.sum())))
        damaged = rng.random() < 0.5
        # 沒受傷的我方單位畫面上不顯示等級牌，敵方一直顯示。
        if side == "enemy" or damaged:
            overlays.append((box, side, damaged))
    for box, side, damaged in overlays:
        if rng.random() < 0.6:
            badge = _resize(draw_badge(side, rng.randint(1, 5)), rng.uniform(0.95, 1.15))
        else:
            badge = _resize(rng.choice(bars["bar-level"][side]), SPRITE_SCALE)
        bar = _resize(rng.choice(bars["bar"][side]), SPRITE_SCALE) if damaged else None
        total = badge.shape[1] + (bar.shape[1] if bar is not None else 0)
        left = int((box[0] + box[2]) / 2 - total / 2)
        top = int(box[1] - badge.shape[0] - rng.uniform(-2, 7))
        if bar is not None:
            synth._alpha_paste(canvas, bar, left + badge.shape[1] - 2, top + (badge.shape[0] - bar.shape[0]) // 2)
        synth._alpha_paste(canvas, badge, left, top)
    lines = []
    for index, (box, name, area) in enumerate(boxes):
        if area <= 0 or int((owner == index).sum()) < 0.35 * area:
            continue
        lines.append(synth._yolo_line(class_of[name], *box, width, height))
    return canvas, lines


def build(out_dir: Path, raw_dirs: list[Path], *, own_deck: set[str], synth_count: int, val_ratio: float, seed: int,
          extra_sprites: Path | None = None, extra_share: float = 0.35, base_names: Path | None = None) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} 已有內容，請換一個資料夾")
    catalog = load_catalog(str(ROOT / "configs" / "cards.yaml"))
    sprites = load_sprites(catalog)
    base = load_names(base_names or ROOT / "data" / "yolo_dataset" / "data.canonical.yaml")
    names = extend_names(base, sprites)
    focus: list[str] = []
    if extra_sprites is not None:
        # 新類別一律接在最後，舊編號不動。
        extra = load_extra_sprites(extra_sprites, DEMO_SCALE / SPRITE_SCALE)
        names = extend_names(names, extra)
        for name, images in extra.items():
            sprites[name] = [*sprites.get(name, []), *images]
        focus = sorted(extra)
    class_of = {name: i for i, name in enumerate(names)}
    raw_names = yaml.safe_load((PART2 / "ClashRoyale_detection.yaml").read_text(encoding="utf-8"))["names"]
    for split in ("train", "real_val", "synth_val"):
        for kind in ("images", "labels"):
            (out_dir / kind / split).mkdir(parents=True)
    dropped: Counter = Counter()
    counts: Counter = Counter()
    for rel in (PART2 / "annotation.txt").read_text(encoding="utf-8").split("\n"):
        if not rel.strip():
            continue
        # 每列是「圖片 標籤」兩個相對路徑。
        rel = rel.split()[0].removeprefix("./")
        source = PART2 / rel
        label = source.with_suffix(".txt")
        if not source.is_file() or not label.is_file():
            counts["missing"] += 1
            continue
        split = "real_val" if is_val_episode(episode_of(rel), val_ratio) else "train"
        lines = map_label_lines(label.read_text().splitlines(), raw_names, class_of, catalog, dropped)
        stem = rel.replace("/", "_").removesuffix(".jpg")
        target = out_dir / "images" / split / f"{stem}.jpg"
        target.hardlink_to(source)
        (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts[split] += 1
    plates = median_backgrounds(raw_dirs)
    bars = load_bars()
    rng = random.Random(seed)
    for index in range(synth_count):
        split = "synth_val" if index < synth_count * 0.05 else "train"
        canvas, lines = compose(rng.choice(plates), sprites, bars, class_of, own_deck, rng, focus, extra_share)
        cv2.imwrite(str(out_dir / "images" / split / f"synth_{index:05d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_dir / "labels" / split / f"synth_{index:05d}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts["synth_" + split] += 1
    body = [f"path: {out_dir.resolve().as_posix()}", "train: images/train", "val: images/real_val", "names:"]
    body += [f"  {i}: {name}" for i, name in enumerate(names)]
    (out_dir / "data.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")
    print("張數", dict(counts), "背景", len(plates), "切片類別", len(sprites))
    print("沒有對應類別", dropped.most_common(60))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, nargs="+", required=True, help="取背景用的 raw 資料夾，不可含驗收場次")
    parser.add_argument("--own-deck", default="")
    parser.add_argument("--synth", type=int, default=4000)
    parser.add_argument("--val-ratio", type=float, default=0.12)
    parser.add_argument("--base-names", type=Path,
                        help="接著訓練既有權重時，給它當時的 data.yaml；那份的類別編號不動，新類別接在最後")
    parser.add_argument("--extra-sprites", type=Path, help="data/unit_sprites：<單位>/*.png，遊戲內示範畫面的切片")
    parser.add_argument("--extra-share", type=float, default=0.35, help="合成畫面裡每個單位抽自新切片的機率")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    deck = {item.strip() for item in args.own_deck.split(",") if item.strip()}
    build(args.out, args.raw, own_deck=deck, synth_count=args.synth, val_ratio=args.val_ratio, seed=args.seed,
          extra_sprites=args.extra_sprites, extra_share=args.extra_share, base_names=args.base_names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
