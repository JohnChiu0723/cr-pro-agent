"""用 TV Royale 的 V4 觀測微調 everlight。

熱啟動是 models/firstlight/everlight.pt。損失是行為克隆，加上對這份原始權重的
KL，避免小樣本把大局觀和出牌節奏洗掉。結果寫到 everlight_vision_ft.pt，並更新 manifest。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def torch_device(name: str) -> str:
    text = str(name).strip().lower()
    if text in {"gpu", "cuda"}:
        return "cuda"
    if text.isdigit():
        return f"cuda:{text}"
    return str(name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="用 data/firstlight_tv 微調 Everlight")
    parser.add_argument("--init", default=str(ROOT / "models" / "firstlight" / "everlight.pt"))
    parser.add_argument("--data", default=str(ROOT / "data" / "firstlight_tv"))
    parser.add_argument("--out", default=str(ROOT / "models" / "firstlight" / "everlight_vision_ft.pt"))
    parser.add_argument("--manifest", default=str(ROOT / "models" / "firstlight" / "manifest.json"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--kl-coef", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    init = Path(args.init)
    if not init.is_file():
        print(f"找不到熱啟動權重 {init}")
        return 2
    from cr_agent.policy.firstlight_store import load_vision_dataset

    samples = load_vision_dataset(args.data)
    if not samples:
        print(f"{args.data} 沒有視覺樣本。先跑 scripts/auto_harvest_tv.py。")
        return 2
    try:
        import torch
    except ImportError:
        print("尚未安裝 PyTorch。py -3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        return 2
    device = torch_device(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("torch.cuda.is_available() 為 False，這台機器的 CUDA 沒有被 PyTorch 看到")
        return 2
    from cr_agent.policy.firstlight_update import export_firstlight, finetune_firstlight
    from cr_agent.policy.firstlight_v4.build import load_firstlight_model

    bundle = init.parent / "catalog_bundle.pt"
    student = load_firstlight_model(init, bundle_path=bundle, device=device)
    teacher = load_firstlight_model(init, bundle_path=bundle, device=device)
    plays = sum(1 for row in samples if row.get("kind") == "play")
    print(f"樣本 {len(samples)}，其中 play {plays}，KL {args.kl_coef}，裝置 {device}")
    result = finetune_firstlight(
        samples,
        student,
        teacher,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        kl_coef=args.kl_coef,
        device=device,
        seed=args.seed,
    )
    result.pop("optimizer", None)
    print(f"微調 loss {result['loss']:.4f}，nll {result['nll']:.4f}，kl {result['kl']:.4f}")
    export_firstlight(
        student,
        init,
        args.out,
        args.manifest,
        name="everlight_vision_ft",
        stage="vision-ft",
        kl_coef=args.kl_coef,
    )
    print(f"權重 {args.out}")
    print(f"清單 {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
