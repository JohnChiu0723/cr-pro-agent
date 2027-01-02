"""Convert human replays, fit a FirstLight policy, and score demonstration likelihood."""

from __future__ import annotations

import argparse
from math import isfinite
from pathlib import Path


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    convert_parser = commands.add_parser("convert", help="reconstruct and encode one replay split")
    convert_parser.add_argument("--data", type=Path, default=Path("runs/il_replay"))
    convert_parser.add_argument("--out", type=Path, required=True)
    convert_parser.add_argument("--split", choices=("train", "valid", "held"), required=True)
    convert_parser.add_argument("--workers", type=_positive_int, default=1)
    convert_parser.add_argument("--limit", type=_positive_int)

    train_parser = commands.add_parser("train", help="fit an exported policy with supervised PPO action logp")
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--valid", type=Path, required=True)
    train_parser.add_argument("--base", type=Path, required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.add_argument("--lr", type=_positive_float, default=1e-5)
    train_parser.add_argument("--epochs", type=_positive_int, default=3)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--limit-steps", type=_positive_int)
    train_parser.add_argument("--streams", type=_positive_int, default=32,
                              help="concurrent games per optimizer update (default: 32)")
    train_parser.add_argument("--replay-chunk", type=_positive_int, default=8,
                              help="sequences per replay chunk before accumulating gradients (default: 8)")

    score_parser = commands.add_parser("score", help="compare policies on demonstration decisions")
    score_parser.add_argument("--data", type=Path, required=True)
    score_parser.add_argument("--policies", type=Path, nargs="+", required=True)
    score_parser.add_argument("--out", type=Path, required=True)
    score_parser.add_argument("--device", default="cpu")
    score_parser.add_argument("--streams", type=_positive_int, default=32,
                              help="concurrent games for inference (default: 32)")

    args = parser.parse_args(argv)
    if args.command == "convert":
        from .human_demo_convert import convert

        return convert(args)

    from .human_demo_learning import score, train

    return train(args) if args.command == "train" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
