"""訓練手牌槽 CNN，並把權重寫到 models/card_cnn.pt。

卡圖來源有兩個：assets/cards（RoyaleAPI 圖庫）與 assets/cards_game（遊戲內卡片說明頁）。
預設寫到 runs/card_cnn/，驗收過再換掉 models/card_cnn.pt。加 --fetch 才會連網補圖。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.perception.card_cnn import IMAGE_SIZE, CardSlotCNN, image_to_tensor


ROOT = Path(__file__).resolve().parents[1]
TARGET_CARDS = 125


def _fetch_module():
    path = ROOT / "scripts" / "fetch_card_icons.py"
    spec = importlib.util.spec_from_file_location("fetch_card_icons", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def card_paths(folder: Path) -> list[Path]:
    return sorted(path for path in folder.glob("*.png") if not path.stem.startswith("unlabeled_"))


def fill_missing_cards(folder: Path, raw_dir: Path, *, target: int = TARGET_CARDS) -> int:
    have = {path.stem for path in card_paths(folder)}
    if len(have) >= target:
        return 0
    fetch = _fetch_module()
    raw_dir.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    wanted = []
    for key in fetch.card_keys(ROOT / "configs" / "cards.yaml"):
        if key not in have:
            wanted.append(key)
    available = {name: fetch.list_asset_names(name) for name in fetch.ASSET_FOLDERS}
    remote = available.get("cards-150")
    if remote:
        for filename in sorted(remote):
            key = filename[:-4].replace("-", "_")
            if key not in have and key not in wanted:
                wanted.append(key)
    added = 0
    for key in wanted:
        if len(have) >= target:
            break
        try:
            payload = fetch.download_png(key, available)
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"補圖失敗 {key}: {exc}")
            continue
        if payload is None:
            continue
        raw_path = raw_dir / f"{key}.png"
        raw_path.write_bytes(payload)
        dest = folder / f"{key}.png"
        if not dest.is_file():
            try:
                fetch.save_card(payload, dest)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"裁切失敗 {key}: {exc}")
                continue
        have.add(key)
        added += 1
    return added


def _read_rgb(path: Path):
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _grey_wipe(canvas, rng):
    """聖水不足的手牌：整張去色，從 12 點鐘起掃出一塊比較亮的扇形。"""

    import cv2
    import numpy as np

    grey = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY).astype(np.float32) * float(rng.uniform(0.8, 1.1))
    height, width = grey.shape
    pick = float(rng.random())
    sweep = 0.0 if pick < 0.05 else 360.0 if pick < 0.10 else float(rng.uniform(0.0, 360.0))
    ys, xs = np.mgrid[0:height, 0:width]
    angle = np.degrees(np.arctan2(xs - width / 2.0, height / 2.0 - ys)) % 360.0
    if rng.random() < 0.5:
        angle = (360.0 - angle) % 360.0
    lit = angle < sweep
    grey[lit] += (255.0 - grey[lit]) * float(rng.uniform(0.3, 0.55))
    grey = np.clip(grey, 0, 255).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


def _elixir_drop(canvas, rng, *, grey: bool):
    """底部中央露出的一小塊聖水滴。"""

    import cv2

    height, width = canvas.shape[:2]
    radius = max(3, int(width * float(rng.uniform(0.13, 0.2))))
    centre = (width // 2 + int(rng.integers(-3, 4)), height + int(rng.integers(-radius, radius // 2 + 1)))
    shade = int(rng.integers(50, 110))
    colour = (shade, shade, shade) if grey else tuple(int(v + rng.integers(-15, 16)) for v in (205, 30, 210))
    cv2.circle(canvas, centre, radius + 2, (15, 15, 15), -1, cv2.LINE_AA)
    cv2.circle(canvas, centre, radius, colour, -1, cv2.LINE_AA)
    if rng.random() < 0.5:
        scale = radius / 20.0
        origin = (centre[0] - int(10 * scale), centre[1] + int(11 * scale))
        cv2.putText(canvas, str(int(rng.integers(1, 10))), origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 2, cv2.LINE_AA)
    return canvas


def augment(image, rng, *, heavy: bool, grey: bool | None = None):
    """heavy 是乾淨卡圖，補上實機手牌的樣子；grey 指定要不要變灰，None 表示隨機。"""

    import cv2
    import numpy as np

    canvas = np.ascontiguousarray(image).copy()
    if heavy:
        make_grey = rng.random() < 0.55 if grey is None else bool(grey)
        if make_grey:
            canvas = np.ascontiguousarray(_grey_wipe(canvas, rng))
        if rng.random() < 0.8:
            canvas = _elixir_drop(canvas, rng, grey=make_grey)
    height, width = canvas.shape[:2]
    dx = int(rng.integers(-7, 8))
    dy = int(rng.integers(-7, 8))
    scale = float(rng.uniform(0.9, 1.12))
    matrix = np.array(
        [[scale, 0.0, dx + (1.0 - scale) * width / 2.0], [0.0, scale, dy + (1.0 - scale) * height / 2.0]],
        dtype=np.float32,
    )
    canvas = cv2.warpAffine(
        canvas,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    canvas = np.clip(canvas.astype(np.float32) * float(rng.uniform(0.9, 1.1)), 0, 255).astype(np.uint8)
    if heavy and float(rng.random()) < 0.7:
        canvas = cv2.GaussianBlur(canvas, (3, 3), float(rng.uniform(0.2, 0.85)))
    if float(rng.random()) < 0.9:
        quality = int(rng.integers(38, 82))
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is not None:
                canvas = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return canvas


class _CardSet:
    def __init__(self, groups: list[list], copies: int, *, train: bool, seed: int) -> None:
        self.groups = groups
        self.copies = copies
        self.train = train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.groups) * self.copies

    def __getitem__(self, index: int):
        import numpy as np

        class_id = index % len(self.groups)
        replica = index // len(self.groups)
        images = self.groups[class_id]
        # 卡圖要補上實機手牌的樣子；實機槽位本來就有，不再加工。
        image, heavy = images[replica % len(images)]
        if self.train:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.seed + class_id * 1009 + replica)
        view = augment(image, rng, heavy=heavy)
        tensor = image_to_tensor(view, IMAGE_SIZE).squeeze(0)
        return tensor, class_id


def _stride(images: list, limit: int) -> list:
    if len(images) <= limit:
        return list(images)
    step = max(1, len(images) // limit)
    return list(images[::step][:limit])


def _framed_like(icon, exemplar):
    import cv2

    height, width = exemplar.shape[:2]
    art = cv2.resize(icon, (width, height), interpolation=cv2.INTER_AREA)
    pip = min(22, height // 4)
    art = art.copy()
    art[-pip:] = exemplar[-pip:]
    art[:8] = exemplar[:8]
    return art


def load_live_groups(labels_path: Path, overlay_dir: Path, arena_path: Path, icons: dict) -> dict[str, list]:
    """實機槽位。空槽與結算草地都進 empty。迷你皮卡、破牆者互相當正負樣本。"""

    import cv2

    from cr_agent.state.tables import load_arena

    if not labels_path.is_file() or not overlay_dir.is_dir():
        return {}
    rois = [tuple(int(v) for v in roi) for roi in load_arena(str(arena_path)).hand_rois]
    grouped: dict[str, list] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        bgr = cv2.imread(str(overlay_dir / row["frame"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for slot, (x1, y1, x2, y2) in enumerate(rois):
            crop = rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            name = row["hand"][slot].get("name")
            key = "empty" if name in (None, "", "?") else str(name)
            grouped.setdefault(key, []).append(crop)
    extras = {key: _stride(images, 16) for key, images in grouped.items()}
    exemplars = extras.get("musketeer", [])[:2] + extras.get("giant", [])[:2]
    icon = icons.get("wall_breakers")
    if icon is not None and exemplars:
        framed = [_framed_like(icon, exemplar) for exemplar in exemplars]
        extras.setdefault("wall_breakers", [])
        extras["wall_breakers"] = framed + extras["wall_breakers"]
    pekka = icons.get("mini_pekka")
    if pekka is not None and exemplars:
        framed = [_framed_like(pekka, exemplar) for exemplar in exemplars[:2]]
        extras.setdefault("mini_pekka", [])
        extras["mini_pekka"] = framed + extras["mini_pekka"]
    return extras


def _accuracy(model, loader, device) -> float:
    import torch

    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            pred = model(images).argmax(dim=-1)
            correct += int((pred == labels).sum().item())
            total += int(labels.shape[0])
    if total == 0:
        return 0.0
    return correct / total


def playable_names(pool_path: Path) -> set[str] | None:
    """能放進牌組的卡。活動卡常和本尊同圖，塔兵不會出現在手牌，都不當類別。"""

    if not pool_path.is_file():
        return None
    cards = json.loads(pool_path.read_text(encoding="utf-8"))["cards"]
    return {str(card["name"]) for card in cards}


def load_art(folders: list[Path], keep: set[str] | None = None) -> dict[str, list]:
    """同名卡圖收在一起，每個來源各算一張。覺醒版（_ev1）跟著本尊保留。"""

    art: dict[str, list] = {}
    for folder in folders:
        for path in card_paths(folder) if folder.is_dir() else []:
            if keep is not None and path.stem.removesuffix("_ev1") not in keep:
                continue
            rgb = _read_rgb(path)
            if rgb is not None:
                art.setdefault(path.stem, []).append(rgb)
    return art


def class_order(names, base_meta: Path | None) -> list[str]:
    """舊類別的位置不動，新類別依字母接在最後。"""

    names = set(names)
    base = []
    if base_meta is not None and base_meta.is_file():
        base = [str(name) for name in json.loads(base_meta.read_text(encoding="utf-8"))["classes"]]
    kept = [name for name in base if name in names]
    return kept + sorted(names - set(kept))


def source_holdout(model, classes: list[str], held: dict[str, list], device, *, copies: int = 20) -> dict:
    """用另一個來源的卡圖驗收：彩色與灰階各 copies 份固定增強。"""

    import numpy as np
    import torch

    model.eval()
    report: dict = {"cards": 0, "wrong": {}}
    report["cards"] = sum(name in held for name in classes)
    for mode, grey in (("color", False), ("gray", True)):
        hits = total = 0
        for name in classes:
            for image in held.get(name, []):
                views = [
                    image_to_tensor(augment(image, np.random.default_rng(7000 + k), heavy=True, grey=grey), IMAGE_SIZE)
                    for k in range(copies)
                ]
                with torch.inference_mode():
                    guesses = model(torch.cat(views).to(device)).argmax(-1).tolist()
                good = sum(classes[g] == name for g in guesses)
                hits += good
                total += copies
                if good < copies:
                    bad = [classes[g] for g in guesses if classes[g] != name]
                    report["wrong"][f"{name}/{mode}"] = {b: bad.count(b) for b in sorted(set(bad))}
        report[mode] = hits / max(1, total)
    return report


def warm_start(model, classes: list[str], weights: Path) -> None:
    """接著現有權重練：舊卡的輸出列照卡名搬過來，新卡的列維持隨機起始。"""
    import torch

    old_classes = json.loads(weights.with_name("card_cnn_meta.json").read_text(encoding="utf-8"))["classes"]
    old = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    state = {key: value.clone() for key, value in model.state_dict().items()}
    for key, value in old.items():
        if value.ndim and value.shape[0] == len(old_classes) and state[key].shape[0] == len(classes):
            for row, name in enumerate(old_classes):
                if name in classes:
                    state[key][classes.index(name)] = value[row].to(state[key].device)
        else:
            state[key] = value
    model.load_state_dict(state)


def train(
    art: dict[str, list],
    out_path: Path,
    meta_path: Path,
    *,
    epochs: int,
    copies: int,
    batch_size: int,
    extras: dict[str, list] | None = None,
    base_meta: Path | None = None,
    held: dict[str, list] | None = None,
    device_name: str = "auto",
    init: Path | None = None,
) -> dict:
    import torch
    from torch.utils.data import DataLoader

    extras = extras or {}
    names = set(art)
    if extras.get("empty"):
        names.add("empty")
    classes = class_order(names, base_meta)
    groups = [
        [(image, True) for image in art.get(name, [])] + [(image, False) for image in extras.get(name, [])]
        for name in classes
    ]
    if len(classes) < 8:
        raise RuntimeError(f"可用卡圖只有 {len(classes)} 張")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = CardSlotCNN(len(classes)).to(device)
    if init is not None:
        warm_start(model, classes, init)
    train_set = _CardSet(groups, copies, train=True, seed=11)
    val_set = _CardSet(groups, max(4, copies // 6), train=False, seed=29)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3 if init is None else 5e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    best = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for images_batch, labels in train_loader:
            images_batch = images_batch.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images_batch), labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * int(labels.shape[0])
            seen += int(labels.shape[0])
        schedule.step()
        accuracy = _accuracy(model, val_loader, device)
        print(f"epoch {epoch} loss={running / max(1, seen):.4f} val={accuracy:.4f}", flush=True)
        if accuracy >= best:
            best = accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("沒有訓出權重")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state}, out_path)
    meta = {
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "arch": "dsconv4",
        "val_accuracy": best,
        "min_confidence": 0.0,
    }
    if held:
        model.load_state_dict(best_state)
        meta["source_holdout"] = source_holdout(model, classes, held, device)
        print(f"另一來源卡圖 {json.dumps(meta['source_holdout'], ensure_ascii=False)}", flush=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"classes": len(classes), "val_accuracy": best, "device": str(device), "classes_list": classes}


def calibrate_confidence(weights: Path, meta_path: Path, labels_path: Path, overlay_dir: Path, arena_path: Path) -> float | None:
    """在手標槽位上挑門檻。準確率幾乎一樣時，取較高的那個，把沒把握的猜法拒掉。"""

    import cv2
    import torch

    from cr_agent.perception.card_cnn import EMPTY_LABELS, CardSlotCNNClassifier, image_to_tensor
    from cr_agent.state.tables import load_arena

    if not labels_path.is_file():
        return None
    classifier = CardSlotCNNClassifier(weights, meta_path)
    rois = [tuple(int(v) for v in roi) for roi in load_arena(str(arena_path)).hand_rois]
    rows = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        bgr = cv2.imread(str(overlay_dir / row["frame"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crops = []
        truths = []
        for slot, (x1, y1, x2, y2) in enumerate(rois):
            crops.append(image_to_tensor(rgb[y1:y2, x1:x2], classifier.image_size))
            truths.append(row["hand"][slot].get("name"))
        batch = torch.cat(crops, dim=0).to(classifier.device)
        with torch.inference_mode():
            probabilities = torch.softmax(classifier.net(batch), dim=-1)
            confidence, chosen = probabilities.max(dim=-1)
        for slot, truth in enumerate(truths):
            name = classifier.classes[int(chosen[slot])]
            rows.append((truth, name, float(confidence[slot])))
    if not rows:
        return None
    best_hits = -1
    best_threshold = 0.0
    for step in range(0, 96):
        threshold = step / 100.0
        hits = 0
        for truth, name, confidence in rows:
            guess = None if name in EMPTY_LABELS or confidence < threshold else name
            if (truth in (None, "", "?")) == (guess in (None, "", "?")) and (truth in (None, "", "?") or truth == guess):
                hits += 1
        if hits > best_hits or (hits == best_hits and threshold > best_threshold):
            best_hits = hits
            best_threshold = threshold
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["min_confidence"] = best_threshold
    payload["label_name_accuracy"] = best_hits / len(rows)
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"信心門檻 {best_threshold:.2f}，手標卡名 {best_hits}/{len(rows)} = {best_hits / len(rows):.4f}",
        flush=True,
    )
    return best_threshold


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="訓練 CardSlotCNN")
    parser.add_argument("--cards", default="assets/cards")
    parser.add_argument("--extra-cards", action="append", help="其他來源的卡圖資料夾（預設 assets/cards_game）")
    parser.add_argument("--raw", default="assets/cards_raw")
    parser.add_argument("--fetch", action="store_true", help="缺圖時連網補下載；預設完全離線")
    parser.add_argument("--out", default="runs/card_cnn/card_cnn.pt")
    parser.add_argument("--meta", default="runs/card_cnn/card_cnn_meta.json")
    parser.add_argument("--base-meta", default="models/card_cnn_meta.json", help="沿用這份類別順序")
    parser.add_argument("--pool", default="training/crforge_rl/card_pool.json", help="只訓練這份清單裡的卡")
    parser.add_argument("--holdout-source", choices=("none", "cards", "extra"), default="none",
                        help="把一個來源整個留出，訓練後只拿來驗收")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--init", type=Path, help="接著這份權重練（旁邊要有 card_cnn_meta.json），補新卡時用")
    parser.add_argument("--copies", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--target-cards", type=int, default=TARGET_CARDS)
    parser.add_argument("--labels", default="data/perception_labels/live_b.jsonl")
    parser.add_argument("--overlay-dir", default="runs/live_b/overlay")
    parser.add_argument("--arena", default="configs/arena_calibration.yaml")
    args = parser.parse_args(argv)
    if args.threads > 0:
        import torch

        torch.set_num_threads(args.threads)
    folder = ROOT / args.cards
    if args.fetch:
        try:
            print(f"補上 {fill_missing_cards(folder, ROOT / args.raw, target=args.target_cards)} 張卡圖", flush=True)
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"補圖中斷：{exc}")
    keep = playable_names(ROOT / args.pool)
    main_art = load_art([folder], keep)
    extra_art = load_art([ROOT / name for name in (args.extra_cards or ["assets/cards_game"])], keep)
    held = None
    if args.holdout_source == "none":
        art = {name: main_art.get(name, []) + extra_art.get(name, []) for name in set(main_art) | set(extra_art)}
    else:
        art, held = (extra_art, main_art) if args.holdout_source == "cards" else (main_art, extra_art)
    print(f"卡圖 {len(art)} 類、{sum(map(len, art.values()))} 張", flush=True)
    icons = {name: images[0] for name, images in art.items()}
    extras = load_live_groups(ROOT / args.labels, ROOT / args.overlay_dir, ROOT / args.arena, icons)
    print(f"實機槽位 { {key: len(value) for key, value in extras.items()} }", flush=True)
    result = train(
        art,
        ROOT / args.out,
        ROOT / args.meta,
        epochs=args.epochs,
        copies=args.copies,
        batch_size=args.batch_size,
        extras=extras,
        base_meta=ROOT / args.base_meta,
        held=held,
        device_name=args.device,
        init=args.init and ROOT / args.init,
    )
    print(f"驗證準確率 {result['val_accuracy']:.4f}", flush=True)
    print(f"已寫入 {args.out}（{result['classes']} 類，{result['device']}）", flush=True)
    calibrate_confidence(
        ROOT / args.out,
        ROOT / args.meta,
        ROOT / args.labels,
        ROOT / args.overlay_dir,
        ROOT / args.arena,
    )
    if args.device != "cpu":
        _print_batch_latency(ROOT / args.out, ROOT / args.meta)
    return 0


def _print_batch_latency(weights: Path, meta: Path) -> None:
    import torch

    from cr_agent.perception.card_cnn import CardSlotCNNClassifier

    classifier = CardSlotCNNClassifier(weights, meta)
    if classifier.device.type != "cuda":
        return
    batch = torch.rand(5, 3, IMAGE_SIZE, IMAGE_SIZE, device=classifier.device)
    for _ in range(5):
        classifier.net(batch)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(30):
        classifier.net(batch)
    finish.record()
    torch.cuda.synchronize()
    print(f"批次 5 張推論 {start.elapsed_time(finish) / 30.0:.3f} ms", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
