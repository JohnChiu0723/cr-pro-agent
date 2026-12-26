"""Distill local lookahead shards into a FirstLight policy, using linear Q targets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch

from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model, preferred_device
from cr_agent.policy.firstlight_v4.tensors import (
    GATE_ACT,
    RecurrentPolicyStateV4,
    UniversalSemanticBatchV4,
    concatenate_padded_tensor_records,
    concatenate_tensor_records,
)

from .duel import ROOT
from .lookahead import restore_obs
from .ppo_core import _categorical_kl, export_policy, first_distribution
from .rollout import autocast
from .train_ppo import ADAM_EPS, DECISION_HEADS


# Bound activation memory independently of the optimizer's --batch size, like
# PPO's replay chunks. Each chunk still encodes each situation only once.
REPLAY_CHUNK = 8


@dataclass
class Example:
    game: tuple[Path, int]
    obs: UniversalSemanticBatchV4
    initial: RecurrentPolicyStateV4
    actions: torch.Tensor
    q: torch.Tensor
    q0: float


@torch.no_grad()
def score_options(states, marks, value, *, mark, device):
    """One tensor of mean Qs per state; NaN denotes an unavailable option."""
    marks = tuple(marks)
    if not marks or (mark is not None and mark not in marks):
        raise ValueError(f"requested mark {mark!r} unavailable in shard marks {marks}")
    index = len(marks) - 1 if mark is None else marks.index(mark)
    target = marks[index]
    pending = []
    records = []
    for state in states:
        valid = state["valid"] & state["option_mask"][:, None]
        end = state["end_step"]
        terminal = valid & (end >= 0) & (end <= target)
        bootstrap = valid & ~terminal
        results = state["result"].float()
        scores = torch.zeros_like(results)
        scores[terminal] = results[terminal]
        x = state["mark_features"][:, :, index][bootstrap]
        if not (torch.isfinite(scores).all() and torch.isfinite(x).all()):
            raise ValueError(f"non-finite target for a valid repeat at mark {target}")
        if x.numel():
            pending.append(x)
        records.append((scores, valid, bootstrap, len(x)))

    predictions = (value(torch.cat(pending).to(device)).detach().float().reshape(-1).cpu()
                   if pending else torch.empty(0))
    if predictions.numel() != sum(len(x) for x in pending) or not torch.isfinite(predictions).all():
        raise ValueError(f"value model returned invalid predictions at mark {target}")
    offset, out = 0, []
    for scores, valid, bootstrap, size in records:
        scores[bootstrap] = predictions[offset:offset + size]
        offset += size
        count = valid.sum(dim=1)
        out.append((scores.sum(dim=1) / count.clamp_min(1)).masked_fill(count == 0, float("nan")))
    return out


def make_examples(shards, value, *, mark, device, train_gate):
    examples = []
    for source, shard in shards:
        states = shard["states"]
        if not states:
            continue
        # iter_shards yields a resolved shard file; games persist across files
        # of the same run, but game IDs can be reused by another directory.
        directory = source.parent
        scores = score_options(states, shard["marks"], value, mark=mark, device=device)
        for state, q in zip(states, scores, strict=True):
            actions = state["action"]
            keep = state["option_mask"] & q.isfinite()
            if not train_gate:
                keep &= actions[:, 0] == GATE_ACT
            if not keep.any():
                continue
            examples.append(Example(
                (directory, int(state["game_id"])), restore_obs(state["obs"]),
                RecurrentPolicyStateV4(**state["initial"]), actions[keep], q[keep], float(q[0]),
            ))
    return examples


def split_games(examples, holdout, seed):
    games = sorted({example.game for example in examples})
    if len(games) < 2:
        raise ValueError("need eligible examples from at least two games for train/holdout")
    random.Random(seed).shuffle(games)
    n = min(len(games) - 1, max(1, round(len(games) * holdout)))
    held_out = set(games[:n])
    train, valid = [], []
    for example in examples:
        (valid if example.game in held_out else train).append(example)
    return train, valid


def configure_heads(net, train_gate=False):
    net.eval()
    parameters = []
    for name, p in net.named_parameters():
        module = name.split(".", 1)[0]
        trainable = module in DECISION_HEADS or module.startswith("location_")
        p.requires_grad_(trainable and (train_gate or module != "gate_head"))
        if p.requires_grad:
            parameters.append(p)
    return parameters


def option_objective(logp, q):
    """Return p restricted to each state's scored options and linear centered utility."""
    keep = q.isfinite()
    q_safe = q.masked_fill(~keep, 0.)
    q_mean = q_safe.sum(dim=-1, keepdim=True) / keep.sum(dim=-1, keepdim=True)
    p = logp.masked_fill(~keep, -torch.inf).softmax(-1)
    return p, (p * (q_safe - q_mean)).sum(dim=-1)


@dataclass
class BatchResult:
    objective: torch.Tensor
    improvement: torch.Tensor
    kl: torch.Tensor
    vs_option0: torch.Tensor


def evaluate_batch(net, reference, examples, *, device, train_gate):
    """Evaluate a chunk, sharing its frozen context over options and policies."""
    obs = concatenate_padded_tensor_records(tuple(ex.obs for ex in examples)).to(device)
    initial = concatenate_tensor_records(tuple(ex.initial for ex in examples)).to(device)
    width = max(len(ex.q) for ex in examples)
    shape = len(examples), width
    pairs = {}
    parents, candidates, first, has_play = [], [], [], []
    option_pair = torch.zeros(shape, dtype=torch.long)
    option_cell = torch.zeros_like(option_pair)
    option_play = torch.zeros(shape, dtype=torch.bool)
    q = torch.full(shape, float("nan"))
    for i, ex in enumerate(examples):
        first.append(len(parents))
        for j, (gate, candidate, cell) in enumerate(ex.actions.tolist()):
            play = gate == GATE_ACT
            # A WAIT needs a gate row only. Its dummy candidate carries no KL
            # unless this row is also reused by a real play of candidate 0.
            candidate = candidate if play else 0
            key = (i, candidate)
            if key not in pairs:
                pairs[key] = len(parents)
                parents.append(i)
                candidates.append(candidate)
                has_play.append(False)
            row = pairs[key]
            option_pair[i, j] = row
            option_cell[i, j] = cell if play else 0
            option_play[i, j] = play
            has_play[row] |= play
        q[i, :len(ex.q)] = ex.q

    parent = torch.tensor(parents, device=device)
    candidate = torch.tensor(candidates, device=device)
    first = torch.tensor(first, device=device)
    has_play = torch.tensor(has_play, device=device)
    option_pair = option_pair.to(device)
    option_cell = option_cell.to(device)
    option_play = option_play.to(device)
    q = q.to(device)
    q0 = torch.tensor([ex.q0 for ex in examples], device=device)
    dummy = torch.stack((torch.full_like(candidate, GATE_ACT), candidate, torch.zeros_like(candidate)), dim=-1)
    with autocast(device, True):
        with torch.no_grad():
            context = net(obs, initial, validate=False).index_select(parent)
            expanded_obs = obs.index_select(parent)
            ref = first_distribution(reference, expanded_obs, context, action=dummy)
        now = first_distribution(net, expanded_obs, context, action=dummy)

    def logp(step):
        candidate_logp = step.candidate.gather(1, candidate[:, None]).squeeze(1)
        location_logp = step.location[option_pair, option_cell]
        play_logp = candidate_logp[option_pair] + torch.where(step.grid[option_pair], location_logp, 0.)
        if train_gate:
            return torch.where(option_play, play_logp + step.gate[option_pair, GATE_ACT],
                               step.gate[option_pair, 0])
        return play_logp

    p_now, objective = option_objective(logp(now), q)
    p_ref, _ = option_objective(logp(ref), q)
    # Full KL over every legal candidate. For locations sum full-grid KL
    # exactly once per observed unique grid candidate, weighting by the
    # current full-policy p(candidate | play), not by its multiplicity in S.
    kl = _categorical_kl(now.candidate[first], ref.candidate[first])
    p_candidate = now.candidate.gather(1, candidate[:, None]).squeeze(1).exp()
    location_kl = p_candidate * _categorical_kl(now.location, ref.location)
    location_kl = torch.where(has_play & now.grid, location_kl, 0.)
    kl = kl + torch.zeros_like(kl).scatter_add(0, parent, location_kl)
    if train_gate:
        gate_now, gate_ref = now.gate[first], ref.gate[first]
        kl = _categorical_kl(gate_now, gate_ref) + gate_now[:, GATE_ACT].exp() * kl

    q_safe = q.nan_to_num(nan=0.)
    improvement = ((p_now - p_ref) * q_safe).sum(dim=-1)
    vs_option0 = (p_now * q_safe).sum(dim=-1) - q0
    return BatchResult(objective, improvement, kl, vs_option0)


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


@torch.no_grad()
def _metrics(net, reference, examples, *, device, train_gate):
    rows = []
    for chunk in _batches(examples, REPLAY_CHUNK):
        result = evaluate_batch(net, reference, chunk, device=device, train_gate=train_gate)
        rows.append(torch.stack((result.improvement, result.kl, result.vs_option0)))
    improvement, kl, vs_option0 = torch.cat(rows, dim=1).cpu().double()
    if not (improvement.isfinite().all() and kl.isfinite().all()):
        raise ValueError("non-finite policy evaluation")
    vs_option0 = vs_option0[vs_option0.isfinite()]
    n = improvement.numel()
    mean = improvement.mean().item()
    # Keep the state-weighted mean, but cluster centered residuals by game.
    residuals = {}
    for ex, delta in zip(examples, (improvement - mean).tolist(), strict=True):
        residuals[ex.game] = residuals.get(ex.game, 0.) + delta
    games = len(residuals)
    se = (math.sqrt(games / (games - 1) * math.fsum(r * r for r in residuals.values())) / n
          if games > 1 else None)
    return {
        "states": n,
        "games": games,
        "improvement_mean": mean,
        "improvement_se": se,
        "kl": kl.mean().item(),
        "vs_option0_mean": vs_option0.mean().item() if vs_option0.numel() else None,
        "vs_option0_states": vs_option0.numel(),
    }


def _output_paths(out):
    models = (ROOT / "models").resolve()
    metrics = out.with_suffix(".metrics.json")
    for path in (out, metrics, metrics.with_name(metrics.name + ".tmp")):
        if path.resolve().is_relative_to(models):
            raise ValueError("refusing to write distillation output under models/")
    return out, metrics


def fit(net, reference, examples, args, device):
    out, metrics_path = _output_paths(args.out)
    train, holdout = split_games(examples, args.holdout, args.seed)
    params = configure_heads(net, args.train_gate)
    reference.eval().requires_grad_(False)
    with autocast(device, True):
        net.refresh_rollout_static_memory()
    optimizer = torch.optim.Adam(params, lr=args.lr, eps=ADAM_EPS)
    rng = random.Random(args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"best_epoch": None, "weights": str(args.weights.resolve()), "mark": args.mark,
              "train_gate": args.train_gate, "kl_coefficient": args.kl, "epochs": []}
    best = -math.inf
    cuda = device.type == "cuda"
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        rng.shuffle(train)
        for batch in _batches(train, args.batch):
            optimizer.zero_grad(set_to_none=True)
            for chunk in _batches(batch, REPLAY_CHUNK):
                result = evaluate_batch(net, reference, chunk, device=device, train_gate=args.train_gate)
                loss = (args.kl * result.kl - result.objective).sum() / len(batch)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite distillation objective")
                loss.backward()
                del result, loss
            torch.nn.utils.clip_grad_norm_(params, max_norm=.5, error_if_nonfinite=True)
            optimizer.step()

        metric = {"epoch": epoch}
        for label, split in (("train", train), ("holdout", holdout)):
            metric[label] = _metrics(net, reference, split, device=device, train_gate=args.train_gate)
        held = metric["holdout"]["improvement_mean"]
        if held > best:
            export_policy(net, out)
            best = held
            report["best_epoch"] = epoch
        metric.update(
            elapsed_seconds=perf_counter() - started,
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
        )
        report["epochs"].append(metric)
        tmp = metrics_path.with_name(metrics_path.name + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(metrics_path)
        print("[distill] " + json.dumps(metric, allow_nan=False), flush=True)
    return report


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True, help="starting policy and frozen KL reference")
    p.add_argument("--data", type=Path, nargs="+", required=True, help="lookahead shard directories")
    p.add_argument("--value", type=Path, required=True)
    p.add_argument("--mark", type=int, help="branch decision at which to score (default: last mark)")
    p.add_argument("--out", type=Path, default=Path("policy.pt"))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=128, help="states per optimizer update")
    p.add_argument("--kl", type=float, default=.05)
    p.add_argument("--holdout", type=float, default=.1, help="fraction of game IDs reserved for validation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="policy device (default: CUDA if available, otherwise CPU)")
    p.add_argument("--train-gate", action="store_true", help="train gate and include WAIT in the objective")
    return p


def main(argv=None):
    p = _parser()
    args = p.parse_args(argv)
    try:
        out, metrics = _output_paths(args.out)
    except ValueError as exc:
        p.error(str(exc))
    if {out.resolve(), metrics.resolve()} & {args.weights.resolve(), args.value.resolve()}:
        p.error("output would overwrite input weights")
    if not (args.epochs > 0 and args.batch > 0 and 0 < args.lr < math.inf
            and 0 <= args.kl < math.inf and 0 < args.holdout < 1):
        p.error("require positive epochs/batch/lr, finite nonnegative kl, and 0 < holdout < 1")
    if not args.weights.is_file() or not args.value.is_file():
        p.error("--weights and --value must be local files")

    from .value import iter_shards, load_value

    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device is not None else preferred_device()
    cpu = torch.device("cpu")
    try:
        value = load_value(args.value, device=cpu)
        examples = make_examples(iter_shards(args.data), value, mark=args.mark, device=cpu,
                                 train_gate=args.train_gate)
        bundle = load_catalog_bundle()
        net = load_firstlight_model(args.weights, bundle=bundle, device=device)
        reference = load_firstlight_model(args.weights, bundle=bundle, device=device)
        fit(net, reference, examples, args, device)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
