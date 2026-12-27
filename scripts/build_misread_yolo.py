"""把實戰裡漏看、認錯的單位做成訓練資料：英雄、進化牌、飛行中的火球、自己剛出的牌。

讀 select.json（人工確認過的目標）和 dets.jsonl（現有模型在同一張畫面看到的東西）。目標用確認過的名字，
其他單位沿用現有模型的答案；同一張畫面只要還有說不準的東西就整張不用，免得把錯的教進去。
留出的場次只進 images/holdout，不給訓練用。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np

import build_real_yolo as real
import generate_synth_yolo as synth
from cr_agent.perception.badge import find_badges
from cr_agent.perception.detector import ARENA_CROP_XYXY
from cr_agent.perception.own_units import OWN_BRAWLER_READ_AS, SPAWNS
from cr_agent.perception.unit_tracker import BRAWLER_READ_AS

X0, Y0, X1, Y1 = ARENA_CROP_XYXY
SURE, MAYBE = 0.5, 0.3


def overlap(a, b) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h) if w > 0 and h > 0 else 0.0


def under(badge, box) -> bool:
    """框是不是掛在這塊等級牌下面。"""
    x, y = badge
    return abs(box[0] + box[2] / 2 - x) <= max(26, box[2] * 0.45) and -14 <= box[1] - y <= 42


def match_key(path: str) -> str:
    return re.search(r"autoplay/(.+?)/frames", path).group(1).removesuffix("/match001") if "/g" in path else re.search(
        r"autoplay/(.+?)/frames", path).group(1)


def opponent_names(folder: Path) -> set[str]:
    """這一場對手的牌組可能出現的單位。"""
    known: set[str] = set()
    for line in (folder / "decision.jsonl").open(encoding="utf-8"):
        cycle = json.loads(line).get("opponent_cycle") or {}
        known |= set(cycle.get("known_cards") or ())
    if "goblin_cage" in known:
        known.add(BRAWLER_READ_AS)
    return known.union(*(SPAWNS.get(name, ()) for name in known))


class Labeller:
    def __init__(self, sizes) -> None:
        self.sizes = sizes  # 每種目標：框相對等級牌的 (dx, dy, w, h) 中位數
        self.why: Counter = Counter()

    def frame(self, image, dets, targets, own_deck, enemies):
        """回傳 [(類別, 框)]，有說不準的東西就回 None。"""
        badges = [badge for badge in find_badges(image[:, :, ::-1].copy())]
        boxes, used, targeted = [], set(), []
        for target in targets:
            if "box" in target:
                box = target["box"]
                used |= {i for i, (_n, _c, other) in enumerate(dets) if overlap(box, other) > 0.2}
            else:
                near = [(conf, i) for i, (name, conf, other) in enumerate(dets)
                        if name.startswith("enemy") and under(target["badge"], other)]
                dx, dy, w, h = self.sizes[target["name"]]
                guess = [target["badge"][0] + dx - w / 2, target["badge"][1] + dy, w, h]
                fits = [(overlap(guess, dets[i][2]), conf, i) for conf, i in near]
                best = max(fits, default=(0, 0, None))
                box = dets[best[2]][2] if best[0] >= 0.55 else guess
                used |= {i for share, _conf, i in fits if share > 0.3 or overlap(box, dets[i][2]) > 0.45}
                targeted.append(target["badge"])
            boxes.append((target["name"], box))
        for i, (name, conf, box) in enumerate(dets):
            if i in used or conf < MAYBE:
                continue
            side, card = name.split("_", 1)
            card = card.removeprefix("evo_")
            clash = max((overlap(box, other) for _n, other in boxes), default=0)
            if clash > 0.6:
                continue
            allowed = card in (own_deck if side == "ally" else enemies)
            if conf < SURE or not allowed:
                self.why["有單位說不準"] += 1
                return None
            boxes.append((name, box))
        for badge in badges:
            if badge.side == "enemy" and not any(abs(badge.x - x) < 16 and abs(badge.y - y) < 16 for x, y in targeted) \
                    and not any(under((badge.x, badge.y), box) or (box[0] - 20 < badge.x < box[0] + box[2] + 20 and
                                -48 <= badge.y - box[1] <= box[3] * 0.6) for name, box in boxes if name.startswith("enemy")):
                self.why["有牌不知道是誰"] += 1
                return None
        return boxes


def learn_sizes(targets, dets) -> dict:
    found = defaultdict(list)
    for path, rows in targets.items():
        for target in rows:
            if "badge" not in target:
                continue
            x, y = target["badge"]
            near = [(conf, box) for name, conf, box in dets.get(path, ()) if name.startswith("enemy") and under((x, y), box)
                    and box[2] * box[3] > (500 if "skeletons" in target["name"] else 1600)]
            if near:
                box = max(near)[1]
                found[target["name"]].append((box[0] + box[2] / 2 - x, box[1] - y, box[2], box[3]))
    return {name: tuple(float(v) for v in np.median(rows, axis=0)) for name, rows in found.items()}


def cut_flame(image, box):
    """飛行中的火球剪下來，連同後面的火尾；背景只留橘黃色的部分。"""
    left, top, w, h = (int(round(v)) for v in box)
    patch = image[max(top - 30, 0):top + h + 30, max(left - 12, 0):left + w + 12].astype(np.int16)
    blue, _green, red = cv2.split(patch)
    alpha = np.clip((red - blue - 85) * 5, 0, 255) * (red > 165)
    alpha = cv2.GaussianBlur(alpha.astype(np.uint8), (0, 0), 1.2)
    return np.dstack([patch.astype(np.uint8), alpha]), (left - max(left - 12, 0), top - max(top - 30, 0), w, h)


def paste_flame(arena, lines, flame, side: str, class_of, rng):
    """把剪下的火球貼到另一張畫面。敵方往下飛、我方往上飛，只差上下轉半圈。"""
    sprite, (dx, dy, w, h) = flame
    if side == "ally":
        sprite = sprite[::-1, ::-1]
        dx, dy = sprite.shape[1] - dx - w, sprite.shape[0] - dy - h
    height, width = sprite.shape[:2]
    left = rng.randint(0, arena.shape[1] - width)
    top = rng.randint(20, arena.shape[0] - height)
    share = sprite[..., 3:].astype(np.float32) / 255
    spot = arena[top:top + height, left:left + width]
    spot[:] = (spot * (1 - share) + sprite[..., :3] * share).astype(np.uint8)
    line = synth._yolo_line(class_of[f"{side}_fireball"], left + dx, top + dy, left + dx + w, top + dy + h,
                            arena.shape[1], arena.shape[0])
    return [*lines, line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="放 select.json、dets.jsonl 的資料夾。")
    parser.add_argument("--base", type=Path, required=True, help="上一版資料夾，訓練圖和考題用硬連結沿用。")
    parser.add_argument("--holdout", required=True, help="留出的場次（正規表示式）。")
    parser.add_argument("--never", default="a^", help="兩邊都不用的場次。")
    parser.add_argument("--repeat", type=int, default=3, help="目標畫面在一輪裡出現幾次。")
    parser.add_argument("--flames", type=int, default=600, help="貼上飛行火球的訓練圖張數。")
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"{args.out} 已有內容")
    select = json.loads((args.work / "select.json").read_text(encoding="utf-8"))
    dets = dict(json.loads(line) for line in (args.work / "dets.jsonl").open(encoding="utf-8"))
    names = real.load_names(args.base / "data.yaml")
    class_of = {name: index for index, name in enumerate(names)}
    for kind in ("images", "labels"):
        for split in ("train", "real_val", "holdout"):
            (args.out / kind / split).mkdir(parents=True)
        for split in ("train", "real_val"):
            for path in (args.base / kind / split).iterdir():
                (args.out / kind / split / path.name).hardlink_to(path)
    labeller = Labeller(learn_sizes(select["targets"], dets))
    print("目標相對等級牌的框", labeller.sizes)
    counts, matches, enemies, decks = Counter(), defaultdict(set), {}, {}
    index, flames, plain = [], [], []
    for path, found in dets.items():
        key = match_key(path)
        if re.search(args.never, key) or path in select.get("drop", ()):
            continue
        folder = Path(path).parents[1]
        if folder not in enemies:
            enemies[folder] = opponent_names(folder)
            decks[folder] = next((row["own_deck"] for row in map(json.loads, (folder / "decision.jsonl").open(encoding="utf-8"))
                                  if row.get("own_deck")), [])
        image = cv2.imread(path)
        if not re.search(args.holdout, key):
            for target in select["targets"].get(path, ()):
                if target["name"] == "enemy_fireball":
                    flames.append(cut_flame(image, target["box"]))
        deck = decks[folder]
        own = {name for card in deck for name in (card, *SPAWNS.get(card, ()))}
        if "goblin_cage" in deck:
            own |= set(OWN_BRAWLER_READ_AS)
        targets = select["targets"].get(path, [])
        extra = {target["name"].split("_", 1)[1].removeprefix("evo_") for target in targets}
        boxes = labeller.frame(image, found, targets, own, enemies[folder] | extra)
        if boxes is None:
            continue
        lines, kept = [], []
        for name, (left, top, w, h) in boxes:
            x0, y0, x1, y1 = max(left, X0), max(top, Y0), min(left + w, X1), min(top + h, Y1)
            if x1 - x0 >= 6 and y1 - y0 >= 6:
                lines.append(synth._yolo_line(class_of[name], x0 - X0, y0 - Y0, x1 - X0, y1 - Y0, X1 - X0, Y1 - Y0))
                kept.append((name, [round(v) for v in (x0, y0, x1 - x0, y1 - y0)]))
        split = "holdout" if re.search(args.holdout, key) else "train"
        if split == "train":
            plain.append((image[Y0:Y1, X0:X1].copy(), lines))
        stem = f"miss_{key.replace('/', '_')}_{Path(path).stem}"
        for copy in range(args.repeat if split == "train" and targets else 1):
            target = args.out / "images" / split / f"{stem}_{copy}.jpg"
            if copy == 0:
                cv2.imwrite(str(target), image[Y0:Y1, X0:X1], [cv2.IMWRITE_JPEG_QUALITY, 94])
                first = target
            else:
                target.hardlink_to(first)
            (args.out / "labels" / split / f"{stem}_{copy}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts[split, "畫面"] += 1
        for name in {target["name"] + "/" + target["kind"] for target in targets} | {name for name, _box in kept if name.startswith("ally")}:
            counts[split, name] += 1
            matches[split, name].add(key)
        index.append({"split": split, "match": key, "frame": path, "targets": [t["name"] + "/" + t["kind"] for t in targets], "boxes": kept})
    rng = random.Random(args.seed)
    for number in range(args.flames if flames else 0):
        arena, lines = rng.choice(plain)
        arena, side = arena.copy(), "enemy" if number % 3 else "ally"
        lines = paste_flame(arena, lines, rng.choice(flames), side, class_of, rng)
        cv2.imwrite(str(args.out / "images" / "train" / f"flame_{number:04d}.jpg"), arena, [cv2.IMWRITE_JPEG_QUALITY, 93])
        (args.out / "labels" / "train" / f"flame_{number:04d}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("剪下的飛行火球", len(flames))
    body = [f"path: {args.out.resolve().as_posix()}", "train: images/train", "val: images/real_val", "names:"]
    body += [f"  {number}: {name}" for number, name in enumerate(names)]
    (args.out / "data.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")
    (args.out / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print("不用的畫面", dict(labeller.why))
    for key in sorted(counts):
        print(*key, counts[key], "場數", len(matches[key]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
