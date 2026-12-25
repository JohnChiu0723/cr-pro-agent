"""辨識模型第 4 版的資料：在 build_real_yolo 的真實標註之外，加上自己的實戰畫面和各種等級牌。

實戰畫面的標註來自追蹤結果：同一隻單位前後好幾幀都認成同一張卡才算，偵測器中間漏看、靠等級牌跟住的
那幾幀也會標上，讓模型學會當時漏掉的樣子。有敵方等級牌卻不知道是誰的畫面整張不用，免得教錯。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np

import build_real_yolo as real
import generate_synth_yolo as synth
from cr_agent.perception.badge import find_badges
from cr_agent.perception.detector import ARENA_CROP_XYXY
from cr_agent.perception.unit_tracker import BRAWLER_READ_AS

X0, Y0, X1, Y1 = ARENA_CROP_XYXY
SURE_FRAMES = 4
OWN_DECK = {"arrows", "fireball", "giant", "goblin_cage", "minions", "musketeer", "skeletons", "valkyrie"}
# 小於這個間隔的相鄰畫面幾乎一樣，只留一張。
APART_S = 0.7
# 舊模型在這批錄影裡固定認錯的名字，逐軌看圖核對過（2026-12-25）：16 條 pekka 全是迷你皮卡，砲車全是加農砲。
FIXED_NAMES = {("enemy", "pekka"): "mini_pekka", ("enemy", "cannon_cart"): "cannon"}
# 同一批裡多半是認錯、又說不準是誰的，出現就整張不用。
UNSURE = {"baby_dragon", "bandit", "battle_healer", "electro_wizard", "elite_barbarians", "executioner", "hunter",
          "night_witch", "rascals", "royal_recruits"}


def cut_badges(image, found) -> dict[str, list]:
    """把畫面上沒被蓋住的等級牌剪下來，貼到合成畫面上用。"""
    out: dict[str, list] = {"ally": [], "enemy": []}
    for badge in found:
        x, y = int(badge.x), int(badge.y)
        if any(one is not badge and abs(one.x - x) < 22 and abs(one.y - y) < 24 for one in found):
            continue
        patch = image[y - 10 : y + 11, x - 9 : x + 10]
        if patch.shape[:2] == (21, 19):
            out[badge.side].append(np.dstack([patch, np.full(patch.shape[:2], 255, np.uint8)]))
    return out


def diamond(side: str, level: int):
    """覺醒單位的菱形牌。"""
    up, size = 4, 25
    big = np.zeros((size * up, size * up, 4), np.uint8)
    middle = size * up // 2
    for radius, colour in ((middle - 1, (70, 160, 255, 255)), (middle - 2 * up, (30, 10, 150, 255) if side == "enemy"
                                                              else (170, 80, 20, 255))):
        cv2.fillPoly(big, [np.array([(middle, middle - radius), (middle + radius, middle), (middle, middle + radius),
                                     (middle - radius, middle)])], colour)
    text = str(level)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.4, 6)
    cv2.putText(big, text, (middle - w // 2, middle + h // 2), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255, 255), 6)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def steady(rows) -> set[tuple[int, str]]:
    """連續出現夠多次的（軌編號, 卡名）。"""
    seen = Counter((unit[7], unit[0]) for row in rows for unit in row["units"] if unit[7] is not None)
    return {key for key, count in seen.items() if count >= SURE_FRAMES}


def label_row(row, sure, class_of, badges, dropped: Counter):
    """這張畫面的標註；有單位說不準時回 None。"""
    boxes = []
    for name, side, _x, _y, _category, bbox, _hp, track, evolved in row["units"]:
        if bbox is None:
            dropped["剛放下還沒看到"] += 1
            return None
        if name == "goblin_brawler":
            # 沒有這一類；unit_tracker 把頭上有牌的火箭當成牠，標籤照同一個約定，不能當背景教。
            boxes.append((f"{side}_{BRAWLER_READ_AS}", bbox))
            continue
        # 覺醒版只有爆竹是真的；我方出現牌組以外的名字也是認錯。
        if (name in UNSURE if side == "enemy" else name not in OWN_DECK) or (evolved and name != "firecracker"):
            dropped["名字多半認錯"] += 1
            return None
        if (track, name) not in sure or side not in ("ally", "enemy"):
            dropped["名字不穩"] += 1
            return None
        full = real.canonical_name(side, FIXED_NAMES.get((side, name), name), bool(evolved))
        if full not in class_of:
            dropped["沒有這個類別"] += 1
            return None
        boxes.append((full, bbox))
    for name, side, bbox, confidence, category, _evolved in row["conf"]:
        if category == "spell_projectile" and name != BRAWLER_READ_AS and confidence >= 0.6 and f"{side}_{name}" in class_of:
            boxes.append((f"{side}_{name}", bbox))
    for badge in badges:
        if badge.side == "enemy" and not any(
            abs(badge.x - (left + width / 2) * 720) <= width * 360 + 20 and -48 <= badge.y - top * 1280 <= height * 800
            for _name, (left, top, width, height) in boxes
        ):
            dropped["有牌不知道是誰"] += 1
            return None
    lines = []
    for full, (left, top, width, height) in boxes:
        x0, y0 = max(left * 720, X0), max(top * 1280, Y0)
        x1, y1 = min((left + width) * 720, X1), min((top + height) * 1280, Y1)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        lines.append(synth._yolo_line(class_of[full], x0 - X0, y0 - Y0, x1 - X0, y1 - Y0, X1 - X0, Y1 - Y0))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="上一版資料夾；真實標註和考題直接沿用（硬連結）。")
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--frames", type=Path, default=ROOT / "runs" / "autoplay")
    parser.add_argument("--segment", type=Path, default=real.SEGMENT, help="KataCR 切片資料夾。")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deck", default="", help="之後要用的牌組會出現在場上的單位，逗號分隔；合成畫面多貼我方的這些。")
    parser.add_argument("--plates", type=Path, help="額外背景：沒有單位的 720x1280 畫面資料夾，補還沒錄到的競技場。")
    parser.add_argument("--synth", type=int, default=4500)
    parser.add_argument("--repeat", type=int, default=2, help="實戰畫面在一輪裡出現幾次。")
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"{args.out} 已有內容")
    if not args.segment.is_dir():
        raise FileNotFoundError(args.segment)
    real.SEGMENT = args.segment
    names = real.load_names(args.base / "data.yaml")
    class_of = {name: index for index, name in enumerate(names)}
    counts, dropped, cards = Counter(), Counter(), Counter()
    for split in ("train", "real_val"):
        for kind in ("images", "labels"):
            (args.out / kind / split).mkdir(parents=True)
            for path in (args.base / kind / split).iterdir():
                if not path.name.startswith("synth_"):
                    (args.out / kind / split / path.name).hardlink_to(path)
                    counts[f"{split}_{kind}"] += 1
    cut: dict[str, list] = {"ally": [], "enemy": []}
    plates = []
    rng = random.Random(args.seed)
    for match in json.loads(args.tracks.read_text(encoding="utf-8")):
        folder = next(path for path in args.frames.glob("*/match*") if path.as_posix().endswith(match["match"].replace("\\", "/").lstrip("/"))
                      and (path / "frames" / match["rows"][0]["file"]).is_file())
        sure, last, files = steady(match["rows"]), -9.0, set()
        still = []
        for row in match["rows"][8:]:
            if row["t"] - last < APART_S or row["file"] in files:
                continue
            files.add(row["file"])
            last = row["t"]
            image = cv2.imread(str(folder / "frames" / row["file"]))
            if image is None or image.shape[:2] != (1280, 720):
                continue
            arena = image[Y0:Y1, X0:X1]
            still.append(arena)
            badges = find_badges(image[:, :, ::-1].copy())
            for side, patches in cut_badges(image, badges).items():
                cut[side].extend(patches)
            lines = label_row(row, sure, class_of, badges, dropped)
            if lines is None:
                continue
            for copy in range(args.repeat):
                stem = f"live_{folder.parent.name}_{folder.name}_{Path(row['file']).stem}_{copy}"
                target = args.out / "images" / "train" / f"{stem}.jpg"
                if copy == 0:
                    cv2.imwrite(str(target), arena, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    first = target
                else:
                    target.hardlink_to(first)
                (args.out / "labels" / "train" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            counts["live"] += 1
            cards.update(names[int(line.split()[0])] for line in lines)
        half = len(still) // 2
        for part in (still[:half], still[half:]):
            pick = rng.sample(part, min(21, len(part)))
            if len(pick) >= 9:
                plates.append(np.median(np.stack(pick), axis=0).astype(np.uint8))
    for path in sorted(args.plates.glob("*")) if args.plates else ():
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1280, 720):
            raise ValueError(f"背景不是 720x1280：{path}")
        plates.append(image[Y0:Y1, X0:X1].copy())
    print("剪下的牌", {side: len(patches) for side, patches in cut.items()}, "背景", len(plates), flush=True)
    from cr_agent.state.tables import load_catalog

    sprites = {name: images for name, images in real.load_sprites(load_catalog(str(ROOT / "configs" / "cards.yaml"))).items()
               if name in class_of}
    drawn = real.draw_badge

    def badge_for(side: str, level: int):
        roll = rng.random()
        if roll < 0.75 and cut[side]:
            return rng.choice(cut[side])
        return diamond(side, rng.randint(6, 15)) if roll < 0.87 else drawn(side, rng.randint(1, 15))

    real.draw_badge = badge_for
    bars = real.load_bars()
    # 考題裡漏看最多的，和實戰錄影裡沒穩定出現過的卡，多貼一些。
    seen = {name.split("_", 1)[1] for name in cards}
    weak = {"ice_spirit", "electro_spirit", "royal_hogs", "barbarians", "skeletons", "prince", "fire_spirit", "heal_spirit"}
    focus = sorted(name for name in sprites if name.startswith("enemy_")
                   and (name[6:].removeprefix("evo_") in weak or name[6:] not in seen))
    deck = {name.strip() for name in args.deck.split(",") if name.strip()}
    if missing := [name for name in deck if f"ally_{name}" not in sprites]:
        raise SystemExit(f"沒有這些單位的切片：{missing}")
    for index in range(args.synth):
        canvas, lines = real.compose(rng.choice(plates), sprites, bars, class_of, deck, rng, focus, 0.35 if deck else 0.4)
        cv2.imwrite(str(args.out / "images" / "train" / f"synth_{index:05d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (args.out / "labels" / "train" / f"synth_{index:05d}.txt").write_text("\n".join(lines), encoding="utf-8")
    body = [f"path: {args.out.resolve().as_posix()}", "train: images/train", "val: images/real_val", "names:"]
    body += [f"  {index}: {name}" for index, name in enumerate(names)]
    (args.out / "data.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")
    print(dict(counts), "不用的畫面", dict(dropped))
    print("實戰標註", cards.most_common(60))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
