"""訓練手牌槽 CNN，並把權重寫到 models/card_cnn.pt。

卡圖不足 125 張時，沿用 fetch_card_icons 的 RoyaleAPI 圖庫把原圖補進 assets/cards_raw/。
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


def augment(image, rng, *, heavy: bool):
    import cv2
    import numpy as np

    canvas = np.ascontiguousarray(image)
    if heavy and rng.random() < 0.65:
        gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
        scale = float(rng.uniform(0.45, 0.75))
        gray = np.clip(gray.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    height, width = canvas.shape[:2]
    if heavy and rng.random() < 0.85:
        bar = max(4, int(height * float(rng.uniform(0.16, 0.28))))
        shade = int(rng.integers(18, 55))
        canvas[height - bar :, :] = (shade, shade, shade)
        cv2.putText(
            canvas,
            str(int(rng.integers(1, 15))),
            (3, height - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    if heavy and rng.random() < 0.85:
        cv2.putText(
            canvas,
            str(int(rng.integers(1, 10))),
            (2, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    dx = int(rng.integers(-4, 5))
    dy = int(rng.integers(-4, 5))
    scale = float(rng.uniform(0.94, 1.06))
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
        image = images[replica % len(images)]
        # 第 0 張是卡圖。後面是實機槽位，已經帶費用圈，不再整張塗灰。
        heavy = replica % len(images) == 0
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


def train(
    folder: Path,
    out_path: Path,
    meta_path: Path,
    *,
    epochs: int,
    copies: int,
    batch_size: int,
    extras: dict[str, list] | None = None,
) -> dict:
    import torch
    from torch.utils.data import DataLoader

    extras = extras or {}
    paths = card_paths(folder)
    groups = []
    classes = []
    for path in paths:
        rgb = _read_rgb(path)
        if rgb is None:
            continue
        samples = [rgb]
        samples.extend(extras.get(path.stem, []))
        groups.append(samples)
        classes.append(path.stem)
    empty = extras.get("empty") or []
    if empty:
        groups.append(list(empty))
        classes.append("empty")
    if len(classes) < 8:
        raise RuntimeError(f"可用卡圖只有 {len(classes)} 張")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CardSlotCNN(len(classes)).to(device)
    train_set = _CardSet(groups, copies, train=True, seed=11)
    val_set = _CardSet(groups, max(4, copies // 6), train=False, seed=29)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="訓練 CardSlotCNN")
    parser.add_argument("--cards", default="assets/cards")
    parser.add_argument("--raw", default="assets/cards_raw")
    parser.add_argument("--out", default="models/card_cnn.pt")
    parser.add_argument("--meta", default="models/card_cnn_meta.json")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--copies", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--target-cards", type=int, default=TARGET_CARDS)
    parser.add_argument("--labels", default="data/perception_labels/live_b.jsonl")
    parser.add_argument("--overlay-dir", default="runs/live_b/overlay")
    parser.add_argument("--arena", default="configs/arena_calibration.yaml")
    args = parser.parse_args()
    folder = ROOT / args.cards
    try:
        added = fill_missing_cards(folder, ROOT / args.raw, target=args.target_cards)
    except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"補圖中斷：{exc}")
        added = 0
    count = len(card_paths(folder))
    print(f"卡圖 {count} 張，這次補上 {added} 張", flush=True)
    if count < args.target_cards:
        print(f"尚未到 {args.target_cards} 張，用現有圖庫繼續訓練", flush=True)
    icons = {}
    for path in card_paths(folder):
        rgb = _read_rgb(path)
        if rgb is not None:
            icons[path.stem] = rgb
    extras = load_live_groups(ROOT / args.labels, ROOT / args.overlay_dir, ROOT / args.arena, icons)
    live_counts = {key: len(value) for key, value in extras.items()}
    print(f"實機槽位 {live_counts}", flush=True)
    result = train(
        folder,
        ROOT / args.out,
        ROOT / args.meta,
        epochs=args.epochs,
        copies=args.copies,
        batch_size=args.batch_size,
        extras=extras,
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
