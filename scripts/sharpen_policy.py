"""Bake gate and action temperatures into a local FirstLight policy."""

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch
from torch import nn

from cr_agent.policy.firstlight_v4.build import load_firstlight_model
from training.crforge_rl.ppo_core import export_policy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gate-temperature", type=float, required=True)
    parser.add_argument("--action-temperature", type=float, required=True)
    args = parser.parse_args(argv)

    out = args.out.resolve()
    models = ROOT / "models"
    if args.out.absolute().is_relative_to(models) or out.is_relative_to(models.resolve()):
        parser.error("--out must not write into models/")
    if not args.weights.is_file():
        parser.error(f"--weights must be a local file: {args.weights}")
    if any(not math.isfinite(t) or t <= 0 for t in (args.gate_temperature, args.action_temperature)):
        parser.error("temperatures must be finite and positive")

    net = load_firstlight_model(args.weights, device="cpu")
    with torch.no_grad():
        for head, temperature in ((net.gate_head, args.gate_temperature),
                                  (net.candidate_query, args.action_temperature),
                                  (net.location_query, args.action_temperature)):
            linear = [layer for layer in head.modules() if isinstance(layer, nn.Linear)][-1]
            linear.weight.div_(temperature)
            if linear.bias is not None:
                linear.bias.div_(temperature)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_policy(net, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
