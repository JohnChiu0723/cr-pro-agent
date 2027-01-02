"""Fit a frozen-feature FirstLight play adapter from scored lookahead shards."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cached_property
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch

from cr_agent.policy.firstlight_v4.build import load_firstlight_model, preferred_device
from cr_agent.policy.firstlight_v4.decoding import ShadowCandidateLegality, elixir_multiplier_from_match_scalars
from cr_agent.policy.firstlight_v4.model import _distribution
from cr_agent.policy.firstlight_v4.play_adapter import DEFAULT_PLAY_SUPPORT, support_logp
from cr_agent.policy.firstlight_v4.tensors import (
    TARGET_GRID, concatenate_padded_tensor_records, concatenate_tensor_records,
)
from .distill import REPLAY_CHUNK, _output_paths, make_examples
from .duel import ROOT
from .ppo_core import export_policy
from .rollout import autocast
from .value import iter_shards, load_value


def _heartbeat(last, message):
    now = perf_counter()
    if now - last >= 60:
        print(f"[adapter] {message}", flush=True)
        return now
    return last


@dataclass
class Features:
    """CPU cache: one decoder row per state, one candidate row per pair."""

    games: list[tuple[Path, int]]
    counts: torch.Tensor
    pair: torch.Tensor
    dec: torch.Tensor
    candidate: torch.Tensor
    spatial: torch.Tensor
    cell: torch.Tensor
    grid: torch.Tensor
    candidate_logp: torch.Tensor
    location_logp: torch.Tensor
    q: torch.Tensor
    height: int = 32
    width: int = 18
    # Log probabilities compared with the support threshold.
    candidate_support: torch.Tensor | None = None
    location_support: torch.Tensor | None = None

    def __post_init__(self):
        if self.candidate_support is None:
            self.candidate_support = self.candidate_logp
        if self.location_support is None:
            self.location_support = self.location_logp

    @cached_property
    def offsets(self):
        return self.counts.cumsum(0) - self.counts

    def option_rows(self, ids):
        counts = self.counts[ids]
        n = int(counts.sum())
        state = torch.arange(len(ids)).repeat_interleave(counts, output_size=n)
        shifts = counts.cumsum(0) - counts
        return torch.arange(n) + (self.offsets[ids] - shifts)[state], state


def game_folds(games, *, seed):
    """Seeded, nonempty five-fold assignment; never split a game's states."""
    keys = sorted(set(games))
    if len(keys) < 5:
        raise ValueError("need eligible examples from at least five games for adapter CV")
    random.Random(seed).shuffle(keys)
    mapping = {game: i % 5 for i, game in enumerate(keys)}
    return torch.tensor([mapping[game] for game in games])


@torch.no_grad()
def _extract_chunk(net, examples, device, support_power=1.):
    obs = concatenate_padded_tensor_records(tuple(ex.obs for ex in examples)).to(device)
    initial = concatenate_tensor_records(tuple(ex.initial for ex in examples)).to(device)
    counts = torch.tensor([len(ex.q) for ex in examples])
    action = torch.cat([ex.actions for ex in examples])
    parent = torch.arange(len(examples)).repeat_interleave(counts, output_size=len(action))
    pairs, pair = torch.stack((parent, action[:, 1]), 1).unique(dim=0, return_inverse=True)
    owner, chosen = pairs.to(device).unbind(1)
    parent, pair_device, cell = parent.to(device), pair.to(device), action[:, 2].to(device)
    height, width = net.config.board_height, net.config.board_width
    safe = cell.clamp(0, height * width - 1)

    # Same forced ACT logits/legality as first_distribution, factoring the
    # candidate categorical by state and the location categorical by pair.
    # Gate logp is a state constant and cancels in the play-only softmax.
    with autocast(device, True):
        enc_ctx = net(obs, initial, validate=False)
        enc = enc_ctx.encoded
        dec = net._decoder_context(net.decoder_initial(enc_ctx.policy_context), enc)
        shadow = ShadowCandidateLegality(
            obs.candidates, net.config, allowed_delay_bins=net._inference_delay_offset_mask,
            elixir_multiplier=elixir_multiplier_from_match_scalars(obs.match_scalars),
        )
        candidates = _distribution(net.candidate_logits(dec, enc.candidate_memory),
                                   mask=shadow.candidate_mask(), temperature=1., validate=False)
        candidate = enc.candidate_memory[owner, chosen]
        ll, _ = net._location_logits(dec[owner], candidate, enc.spatial_memory[owner])
        # selected_placement is a gather on this same placement tensor;
        # _distribution supplies the same fallback for empty mask rows.
        locations = _distribution(ll.flatten(1), mask=shadow.placement()[owner, chosen].flatten(1),
                                  temperature=1., validate=False)
        grid = (obs.candidates.target_mode[owner, chosen] == TARGET_GRID)[pair_device]
        candidate_logp = candidates.logits[owner, chosen][pair_device]
        location_logp = torch.where(grid, locations.logits[pair_device, safe], 0.)
        candidate_support = support_logp(candidates.logits, support_power)[owner, chosen][pair_device]
        location_support = torch.where(grid, support_logp(locations.logits, support_power)[pair_device, safe], 0.)
        spatial_map = enc.spatial_memory
        if net.constant_spatial_memory is not None:
            spatial_map = net.constant_spatial_memory.unsqueeze(0).expand(len(examples), -1, -1, -1)
        spatial = spatial_map[parent, :, safe // width, safe % width]
    return {
        "counts": counts, "pair": pair, "cell": action[:, 2].clone(), "grid": grid.cpu(),
        "dec": dec.cpu().half(), "candidate": candidate.cpu().half(), "spatial": spatial.cpu().half(),
        "candidate_logp": candidate_logp.cpu(), "location_logp": location_logp.cpu(),
        "candidate_support": candidate_support.cpu(), "location_support": location_support.cpu(),
        "q": torch.cat([ex.q for ex in examples]),
    }


def extract_features(net, shards, value, *, mark, device, support_power=1.):
    columns, games, next_pair = {}, [], 0
    last = perf_counter()
    for shard_number, (source, shard) in enumerate(shards, 1):
        examples = make_examples(((source, shard),), value, mark=mark, device="cpu", train_gate=False)
        for start in range(0, len(examples), REPLAY_CHUNK):
            chunk = examples[start:start + REPLAY_CHUNK]
            rows = _extract_chunk(net, chunk, device, support_power)
            rows["pair"] += next_pair
            next_pair += len(rows["candidate"])
            for name, tensor in rows.items():
                columns.setdefault(name, []).append(tensor)
            games.extend(ex.game for ex in chunk)
            last = _heartbeat(last, f"extracting shard {shard_number}: states={len(games)}")
        del examples
        last = _heartbeat(last, f"extracted {shard_number} shards: states={len(games)}")
    if not games:
        raise ValueError("no eligible play examples in the input shards")
    data = Features(games, **{name: torch.cat(parts) for name, parts in columns.items()},
                    height=net.config.board_height, width=net.config.board_width)
    if not all(x.isfinite().all() for x in (data.dec, data.candidate, data.spatial,
                                           data.candidate_logp, data.location_logp, data.q)):
        raise ValueError("non-finite frozen features or targets")
    return data


def _center(x, groups, counts):
    means = x.new_zeros(len(counts)).index_add_(0, groups, x) / counts
    return x - means[groups]


def _to(x, device):
    return x.to(device, non_blocking=True)


@torch.no_grad()
def _standardize(adapter, data, ids, device):
    # Prototype moments are per option, including repeated dec/candidate rows.
    # Only aggregate moments stay on the accelerator between batches.
    names = ("dec", "candidate", "spatial")
    moments = [torch.zeros((2, getattr(data, name).shape[1]), device=device) for name in names]
    total = 0
    for batch in ids.split(1024):
        rows, state = data.option_rows(batch)
        total += len(rows)
        for moment, x in zip(moments, (data.dec[batch[state]], data.candidate[data.pair[rows]], data.spatial[rows])):
            x = _to(x, device).float()
            moment[0] += x.sum(0)
            moment[1] += x.square().sum(0)
    for name, (s, ss) in zip(names, moments):
        mean = s / total
        variance = ((ss - s * mean) / max(1, total - 1)).clamp_min(0)
        getattr(adapter, f"{name}_mean").copy_(mean)
        getattr(adapter, f"{name}_scale").copy_(variance.sqrt() + 1e-3)


def _batch(data, ids, adapter, device):
    from cr_agent.policy.firstlight_v4.play_adapter import position_features

    rows, state = data.option_rows(ids)
    pair_ids, pair, pair_counts = data.pair[rows].unique(return_inverse=True, return_counts=True)
    state_counts = _to(data.counts[ids], device)
    state, pair, pair_counts = (_to(x, device) for x in (state, pair, pair_counts))
    dec = (_to(data.dec[ids], device).float() - adapter.dec_mean) / adapter.dec_scale
    candidate = (_to(data.candidate[pair_ids], device).float() - adapter.candidate_mean) / adapter.candidate_scale
    spatial = (_to(data.spatial[rows], device).float() - adapter.spatial_mean) / adapter.spatial_scale
    pos = position_features(_to(data.cell[rows], device), _to(data.grid[rows], device), data.height, data.width)
    return rows, state, state_counts, pair, pair_counts, candidate[pair], dec[state], spatial, pos


def fit_members(data, ids, *, device, epochs, members, seed, label="final fit"):
    """Train independent heads with state/candidate-centered option MSE."""
    from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter

    torch.manual_seed(seed)
    adapter = PlayAdapter(data.dec.shape[1], data.candidate.shape[1], data.spatial.shape[1],
                          height=data.height, width=data.width, members=members).to(device)
    _standardize(adapter, data, ids, device)
    last = perf_counter()
    for i, member in enumerate(adapter.members):
        torch.manual_seed(seed + i)
        optimizer = torch.optim.AdamW(member.parameters(), lr=1e-3, weight_decay=.01)
        for epoch in range(1, epochs + 1):
            for b in ids[torch.randperm(len(ids))].split(256):
                rows, state, ns, pair, nc, cand, dec, spatial, pos = _batch(data, b, adapter, device)
                q = _center(_to(data.q[rows], device), state, ns)
                loc_q = _center(q, pair, nc)
                p_card = _center(member.card(cand, dec), state, ns)
                p_loc = _center(member.location(torch.cat((cand, spatial, pos), -1), dec), pair, nc)
                loss = (p_card - (q - loc_q)).square().mean() + (p_loc - loc_q).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                last = _heartbeat(last, f"{label}: member {i + 1}/{members}, epoch {epoch}/{epochs}")
    return adapter.eval()


@torch.no_grad()
def _predict(adapter, data, ids, predictions, device):
    for b in ids.split(256):
        rows, state, ns, pair, nc, cand, dec, spatial, pos = _batch(data, b, adapter, device)
        loc = torch.cat((cand, spatial, pos), -1)
        card, location = zip(*[(member.card(cand, dec), member.location(loc, dec))
                               for member in adapter.members])
        location_delta = _center(torch.stack(location).mean(0), pair, nc)
        combined = torch.stack(card).mean(0) + torch.where(_to(data.grid[rows], device), location_delta, 0.)
        predictions[rows] = _center(combined, state, ns).cpu()


def _report(data, predictions, scales, *, support):
    n = len(data.games)
    state = torch.arange(n).repeat_interleave(data.counts, output_size=len(predictions))
    game_map = {game: i for i, game in enumerate(sorted(set(data.games)))}
    game = torch.tensor([game_map[g] for g in data.games])

    # Match the sampled-option proxy in rep2, not the full-board decoder:
    # renormalize both policies over just the supported sampled options.
    eligible = (data.candidate_support.exp() >= support) & (
        ~data.grid | (data.location_support.exp() >= support)
    )
    eligible &= torch.bincount(state[eligible], minlength=n)[state] >= 2
    q = data.q[eligible].double()
    state = state[eligible]
    lp = data.candidate_logp[eligible].double() + torch.where(
        data.grid[eligible], data.location_logp[eligible].double(), 0.
    )
    predictions = predictions[eligible].double()
    index = torch.arange(len(state))

    def measure(logits):
        peak = logits.new_full((n,), -torch.inf).scatter_reduce_(0, state, logits, reduce="amax")
        shifted = logits - peak[state]
        logp = shifted - logits.new_zeros(n).index_add_(0, state, shifted.exp())[state].log()
        best = index.new_full((n,), len(index)).scatter_reduce_(
            0, state, torch.where(shifted == 0, index, len(index)), reduce="amin"
        )
        return logp, best

    base_logp, base_best = measure(lp)
    base = base_logp.exp()
    compared = int((base_best != len(index)).sum())
    results = []
    for scale in scales:
        logp, best = measure(lp + scale * predictions)
        prob = logp.exp()
        delta = q.new_zeros(n).index_add_(0, state, (prob - base) * q)
        mean = delta.mean()
        residuals = delta.new_zeros(len(game_map)).index_add_(0, game, delta - mean)
        results.append({"scale": scale, "states": n, "compared_states": compared, "games": len(game_map),
                        "improvement_mean": mean.item(), "improvement_se": residuals.norm().item() / n,
                        "mean_kl": (prob * (logp - base_logp)).sum().item() / n,
                        "argmax_changed_fraction": (best != base_best).sum().item() / n})
    return results


def _select_scale(results):
    def lower(row):
        return row["improvement_mean"] - row["improvement_se"]

    best = max(results, key=lambda row: (lower(row), -row["scale"]))
    if lower(best) <= 0.:
        return min(row["scale"] for row in results), True
    return best["scale"], False


def cross_validate(data, *, device, epochs, members, seed, scales, support=DEFAULT_PLAY_SUPPORT):
    folds = game_folds(data.games, seed=seed)
    predictions = torch.empty_like(data.q)
    ids = torch.arange(len(folds))
    for fold in range(5):
        train, held = ids[folds != fold], ids[folds == fold]
        adapter = fit_members(data, train, device=device, epochs=epochs, members=members, seed=seed,
                              label=f"fold {fold + 1}/5")
        _predict(adapter, data, held, predictions, device)
        del adapter
        print(f"[adapter] fold {fold + 1}/5: train={len(train)}, held={len(held)}", flush=True)
    if not predictions.isfinite().all():
        raise ValueError("non-finite adapter predictions")
    results = _report(data, predictions, scales, support=support)
    scale, fallback = _select_scale(results)
    return scale, results, fallback


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--data", required=True, nargs="+", type=Path)
    p.add_argument("--value", required=True, type=Path)
    p.add_argument("--mark", type=int, help="lookahead decision at which to score (default: last mark)")
    p.add_argument("--out", type=Path, default=Path("policy.pt"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="default: CUDA if available, otherwise CPU")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--members", type=int, default=3)
    p.add_argument("--scales", type=float, nargs="+", default=[50., 100., 200.])
    p.add_argument("--support", type=float, default=DEFAULT_PLAY_SUPPORT)
    p.add_argument("--support-power", type=float, default=1.,
                   help="judge support by p ** power; the sharpening temperature recovers the original policy")
    p.add_argument("--cuda-memory-limit-gib", type=float, help="optional CUDA allocator cap in GiB")
    args = p.parse_args(argv)
    if min(args.epochs, args.members) < 1 or any(not 0 < v < math.inf for v in args.scales):
        p.error("epochs, members and scales must be positive; scales must be finite")
    if not 0 < args.support_power <= 1:
        p.error("--support-power must be in (0, 1]")
    if not 0 < args.support <= 1:
        p.error("--support must be in (0, 1]")
    if not args.weights.is_file() or not args.value.is_file():
        p.error("--weights and --value must be local files")
    device = torch.device(args.device) if args.device is not None else preferred_device()
    cuda = device.type == "cuda"
    started = perf_counter()
    try:
        out, metrics = _output_paths(args.out)
        tmp = metrics.with_name(metrics.name + ".tmp")
        dirs = [d.resolve() for d in args.data]
        inputs = {args.weights.resolve(), args.value.resolve()}
        for path in (out, metrics, tmp, out.with_name(out.name + ".tmp")):
            target = path.resolve()
            if target in inputs or any(target.is_relative_to(d) for d in dirs):
                raise ValueError(f"refusing to write output over or inside input data: {target}")
            if target.is_relative_to((ROOT / "models").resolve()):
                raise ValueError(f"refusing to write adapter output under models/: {target}")
        cap = args.cuda_memory_limit_gib
        if cap is not None:
            if not cuda or not 0 < cap < math.inf:
                raise ValueError("--cuda-memory-limit-gib requires CUDA and a finite positive cap")
            fraction = cap * (1 << 30) / torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(fraction, 1.), device)
        if cuda:
            torch.cuda.init()  # Peak stats are unavailable before lazy initialization.
            torch.cuda.reset_peak_memory_stats(device)
            # CPU option gathering uses many small ops; avoid oversubscribing them.
            torch.set_num_threads(min(4, torch.get_num_threads()))
        net = load_firstlight_model(args.weights, device=device).eval().requires_grad_(False)
        net.play_adapter = None
        with autocast(device, True):
            net.refresh_rollout_static_memory()
        value = load_value(args.value, device="cpu")
        data = extract_features(net, iter_shards(args.data), value, mark=args.mark, device=device,
                                support_power=args.support_power)
        print(f"[adapter] states={len(data.games)}, games={len(set(data.games))}, options={len(data.q)}",
              flush=True)
        fit = dict(device=device, epochs=args.epochs, members=args.members, seed=args.seed)
        scale, rows, fallback = cross_validate(data, **fit, scales=args.scales, support=args.support)
        for row in rows:
            print(f"[adapter] scale={row['scale']:g}: {row['improvement_mean']:+.6f}"
                  f" ± {row['improvement_se']:.6f}; KL={row['mean_kl']:.6f},"
                  f" argmax changed={row['argmax_changed_fraction']:.2%}", flush=True)
        reason = "all CV mean - SE scores were nonpositive; using minimum scale" if fallback else None
        print(f"[adapter] selected scale={scale:g}" + (f" ({reason})" if reason else ""), flush=True)
        net.play_adapter = fit_members(data, torch.arange(len(data.games)), **fit)
        net.play_adapter.scale.fill_(scale)
        net.play_adapter.support.fill_(args.support)
        net.play_adapter.support_power.fill_(args.support_power)
        if not all(x.isfinite().all() for x in net.play_adapter.state_dict().values()):
            raise ValueError("non-finite final adapter weights")
        out.parent.mkdir(parents=True, exist_ok=True)
        export_policy(net, out)
        report = {
            "weights": str(args.weights.resolve()), "mark": args.mark, "seed": args.seed, "members": args.members,
            "best_epoch": args.epochs, "selected_scale": scale, "support": args.support,
            "support_power": args.support_power,
            "cv": {"method": "support_only_sampled_option_proxy", "folds": 5, "scales": rows,
                   "selected_scale": scale, "fallback_reason": reason},
            "epochs": [{"epoch": args.epochs, "holdout": next(row for row in rows if row["scale"] == scale)}],
            "elapsed_seconds": perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
        }
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(metrics)
        print("[adapter] " + json.dumps(report, allow_nan=False), flush=True)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
