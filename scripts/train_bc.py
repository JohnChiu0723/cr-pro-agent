"""用錄好的對戰樣本做行為克隆。預設在 CUDA 上訓練，最佳權重寫到 models/bc_policy.pt。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.policy.bc_policy import build_net

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "models" / "bc_policy.pt"
DEFAULT_DATASET = ROOT / "data" / "bc_dataset"
DEFAULT_CARDS = ROOT / "configs" / "cards.yaml"


def load_samples(path: Path) -> list[dict]:
    if path.suffix == ".npz":
        import numpy as np

        payload = np.load(path, allow_pickle=True)
        rows = []
        for item in payload["samples"]:
            text = item.decode("utf-8") if isinstance(item, bytes) else str(item)
            rows.append(json.loads(text))
        return rows
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_dataset(path: Path) -> list[dict]:
    if path.is_file():
        return load_samples(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    files = sorted(path.glob("*.npz")) + sorted(path.glob("*.jsonl"))
    for item in files:
        rows.extend(load_samples(item))
    return rows


def encode_label(label: dict) -> tuple[int, int, float, float]:
    """action：0 是 wait、1 是 play。座標先收進 0..1，給 sigmoid 回歸。"""
    slot = int(label.get("slot", 4))
    if "action" in label:
        raw = label["action"]
        action = 1 if raw == "play" or int(raw) == 1 else 0
    else:
        action = 0 if slot >= 4 or label.get("kind") == "wait" else 1
    if action == 0:
        return 0, 0, 0.0, 0.0
    x = min(18.0, max(0.0, float(label.get("x") or 0.0))) / 18.0
    y = min(32.0, max(0.0, float(label.get("y") or 0.0))) / 32.0
    return 1, min(3, max(0, slot)), x, y


def focal_cross_entropy(logits, target, weight, gamma: float = 2.0):
    """加權交叉熵再乘 (1-pt)^gamma。wait 幀遠多於 play 時，少數類不會被平均掉。"""
    import torch.nn.functional as F

    log_prob = F.log_softmax(logits, dim=-1)
    nll = F.nll_loss(log_prob, target, weight=weight, reduction="none")
    prob = log_prob.exp().gather(1, target.unsqueeze(1)).squeeze(1)
    return ((1.0 - prob) ** gamma * nll).mean()


def card_index_from_catalog(path: Path) -> dict[str, int]:
    from cr_agent.state.tables import load_catalog

    catalog = load_catalog(str(path))
    return {name: index + 1 for index, name in enumerate(sorted(catalog.cards))}


def _max_id(samples: list[dict], card_index: dict[str, int]) -> int:
    highest = max(card_index.values()) if card_index else 1
    for sample in samples:
        features = sample.get("features") or {}
        highest = max(highest, int(features.get("next_id") or 0))
        for key in ("hand_ids", "unit_ids", "cycle_ids"):
            for value in features.get(key) or []:
                highest = max(highest, int(value))
    return max(1, highest)


def _split(count: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(count, generator=generator).tolist()
    if count < 2:
        return order, []
    n_val = int(round(count * val_ratio))
    n_val = min(count - 1, max(1, n_val))
    return order[n_val:], order[:n_val]


def _class_weight(samples: list[dict], train_ids: list[int], device):
    import torch

    actions = [encode_label(samples[index]["label"])[0] for index in train_ids]
    counts = torch.tensor(
        [float(actions.count(0)), float(actions.count(1))],
        dtype=torch.float32,
    )
    weight = counts.sum() / counts.clamp(min=1.0)
    weight = weight / weight.mean().clamp(min=1e-6)
    return weight.to(device)


def _tensors(samples: list[dict], ids: list[int], device):
    import torch

    from cr_agent.policy.bc_policy import collate_features

    batch = {key: value.to(device) for key, value in collate_features([samples[i]["features"] for i in ids]).items()}
    encoded = [encode_label(samples[i]["label"]) for i in ids]
    actions = torch.tensor([item[0] for item in encoded], dtype=torch.long, device=device)
    slots = torch.tensor([item[1] for item in encoded], dtype=torch.long, device=device)
    points = torch.tensor([[item[2], item[3]] for item in encoded], dtype=torch.float32, device=device)
    return batch, actions, slots, points


def _loss(net, batch, actions, slots, points, class_weight):
    import torch.nn.functional as F

    action_logits, slot_logits, xy = net(batch)
    loss = focal_cross_entropy(action_logits, actions, class_weight)
    play = actions == 1
    if bool(play.any()):
        loss = loss + F.cross_entropy(slot_logits[play], slots[play])
        loss = loss + F.smooth_l1_loss(torch_sigmoid(xy[play]), points[play])
    return loss


def torch_sigmoid(values):
    import torch

    return torch.sigmoid(values)


def _run_epoch(net, samples, ids, *, train_mode: bool, optimizer, device, class_weight, batch_size: int) -> float:
    import torch

    net.train(train_mode)
    order = list(ids)
    if train_mode:
        order = [ids[index] for index in torch.randperm(len(ids)).tolist()]
    total = 0.0
    seen = 0
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        batch, actions, slots, points = _tensors(samples, chunk, device)
        if train_mode:
            loss = _loss(net, batch, actions, slots, points, class_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        else:
            with torch.no_grad():
                loss = _loss(net, batch, actions, slots, points, class_weight)
        total += float(loss.detach()) * len(chunk)
        seen += len(chunk)
    return total / max(seen, 1)


def train(
    samples: list[dict],
    *,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cuda",
    out_path: Path | str | None = None,
    seed: int = 0,
    val_ratio: float = 0.1,
    card_index: dict[str, int] | None = None,
    cards_path: Path | str | None = None,
) -> dict:
    import torch

    if not samples:
        raise ValueError("沒有樣本可訓練")
    if isinstance(device, torch.device):
        torch_device = device
    elif str(device) in ("cuda", "gpu") and not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() 為 False，這台機器的 CUDA 沒有被 PyTorch 看到")
    else:
        torch_device = torch.device(device)
    torch.manual_seed(seed)
    if torch_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        print(f"BC 訓練裝置 {torch.cuda.get_device_name(torch_device)}", flush=True)
    if card_index is None and cards_path is not None and Path(cards_path).is_file():
        card_index = card_index_from_catalog(Path(cards_path))
    card_index = dict(card_index or {})
    num_cards = _max_id(samples, card_index)
    net = build_net(num_cards).to(torch_device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01)
    train_ids, val_ids = _split(len(samples), val_ratio, seed)
    class_weight = _class_weight(samples, train_ids, torch_device)
    target = Path(out_path) if out_path is not None else DEFAULT_OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    train_losses: list[float] = []
    val_losses: list[float] = []
    best = math.inf
    for epoch in range(epochs):
        train_loss = _run_epoch(
            net,
            samples,
            train_ids,
            train_mode=True,
            optimizer=optimizer,
            device=torch_device,
            class_weight=class_weight,
            batch_size=batch_size,
        )
        val_source = val_ids or train_ids
        val_loss = _run_epoch(
            net,
            samples,
            val_source,
            train_mode=False,
            optimizer=optimizer,
            device=torch_device,
            class_weight=class_weight,
            batch_size=batch_size,
        )
        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"epoch {epoch + 1}/{epochs} train {train_loss:.4f} val {val_loss:.4f}", flush=True)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"loss 不是有限數：train {train_loss} val {val_loss}")
        if val_loss < best:
            best = val_loss
            from cr_agent.policy.bc_policy import BCPolicy

            BCPolicy(net, card_index).save(str(target))
    return {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "best_val": best,
        "out": str(target),
        "device": str(torch_device),
        "num_cards": num_cards,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="在 CUDA 上訓練行為克隆決策網路")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    parser.add_argument("--data", default=None, help="單一 jsonl 或 npz。指定時不再讀 dataset-dir")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--cards", default=str(DEFAULT_CARDS))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        import torch  # noqa: F401
    except ImportError:
        print("尚未安裝 PyTorch。py -3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        return 2
    source = Path(args.data) if args.data else Path(args.dataset_dir)
    samples = load_dataset(source)
    if not samples:
        print(f"找不到樣本 {source}。先跑 scripts/record_dataset.py，或用 --data 指向 jsonl。")
        return 2
    try:
        result = train(
            samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            out_path=args.out,
            seed=args.seed,
            val_ratio=args.val_ratio,
            cards_path=args.cards,
        )
    except RuntimeError as exc:
        print(exc)
        return 2
    print(
        "loss",
        " ".join(f"{item:.4f}" for item in result["train_loss"]),
        f"best_val {result['best_val']:.4f}",
        f"-> {result['out']}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
