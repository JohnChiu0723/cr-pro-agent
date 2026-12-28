"""Supervised recurrent FirstLight replay and paired human-demo scoring."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
from cr_agent.policy.firstlight_v4.decoding import (
    ShadowCandidateLegality, elixir_multiplier_from_match_scalars,
)
from cr_agent.policy.firstlight_v4.tensors import (
    CANDIDATE_DEPLOY, GATE_ACT, concatenate_padded_tensor_records as concat_padded,
    concatenate_tensor_records,
)

from .human_demo_streams import GameStreams, ShuffledGames, TBPTT
from .ppo_core import atomic_save, cpu_state, export_policy, replay_packed
from .rollout import autocast
from .train_ppo import ADAM_EPS

SEED = 0
GRAD_CLIP = .5
PATIENCE = 3
STREAMS = 32
REPLAY_CHUNK = 8
INFERENCE_CHUNK = 32
METRICS = ("nll", "card_accuracy", "near_mass", "hog_auc")
LATE_COHORTS = ("late_lead", "late_tied")
LATE_METRICS = ("actual_play_rate", "model_play_probability", "model_to_actual_ratio")
MODELS = Path(__file__).resolve().parents[2] / "models"
VOLATILE_SUMMARY_FIELDS = frozenset({
    "elapsed_seconds", "scan_seconds", "replay_seconds", "replay_worker_seconds",
    "seats_per_worker_second", "steps_per_worker_second",
})


def _dataset_summary(path, allowed):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if summary.get("split") not in allowed:
        raise ValueError(f"{path}: expected split {' or '.join(allowed)}, got {summary.get('split')!r}")
    return summary


def _file_signature(path):
    """Detect normal rewrites and replacements without reading large shards or weights."""
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino)


def _dataset_identity(path, summary):
    manifest = {key: value for key, value in summary.items() if key not in VOLATILE_SUMMARY_FIELDS}
    names = _shard_names(path, manifest)
    return dict(manifest=manifest, shards=[(name, _file_signature(path / name)) for name in names])


def _games(path, split):
    # Conversion needs the engine and Parquet; avoid importing it at CLI/module load.
    from .human_demo_convert import iter_games

    # iter_games(directory) requires a manifest list; legacy summaries omit it.
    paths = ((path / name for name in _shard_names(path, _dataset_summary(path, (split,))))
             if path.is_dir() else (path,))
    for game in (game for shard in paths for game in iter_games(shard)):
        if game["split"] != split:
            raise ValueError(f"{path}: match {game['match_id']} belongs to {game['split']}, not {split}")
        yield game


def _shard_names(path, summary):
    names = summary.get("shards")
    return names if names is not None else sorted(p.name for p in path.glob("*.pt") if p.is_file())


def _output_path(path):
    if path.resolve().is_relative_to(MODELS.resolve()):
        raise ValueError("human-demo output must not write to models/")
    return path


def _device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[human-demo] CUDA unavailable; using CPU", file=sys.stderr, flush=True)
        return torch.device("cpu")
    return device


@contextmanager
def _cpu_threads(device):
    previous = torch.get_num_threads()
    if device.type == "cpu" and previous > 4:
        torch.set_num_threads(4)
    try:
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


def _write_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    tmp.replace(path)


def _slice_segment(segment, first, last):
    keys = ("action", "start", "valid", "cards", *(key for key in LATE_COHORTS if key in segment))
    return dict(obs=segment["obs"].narrow_batch(first, last - first),
                **{key: segment[key][first:last] for key in keys})


def _compatible_obs(obs, config):
    """16-column legacy card features are the prefix of the 21-column schema."""
    def adapt(cards):
        original = cards.runtime_features
        source, target = original.shape[-1], config.card_runtime_feature_dim
        if source == target:
            return cards
        if {source, target} != {16, 21}:
            raise ValueError(f"incompatible card runtime widths: dataset {source}, policy {target}")
        runtime = (original[..., :target] if target < source
                   else torch.nn.functional.pad(original, (0, target - source)))
        return replace(cards, runtime_features=runtime)

    own, opponent = adapt(obs.own_cards), adapt(obs.opponent_cards)
    return obs if own is obs.own_cards and opponent is obs.opponent_cards else replace(
        obs, own_cards=own, opponent_cards=opponent)


def _replay(net, segment, state, device):
    obs, valid, step, (memory,) = _replay_batch(net, [segment], [state], device)
    return obs, valid, step, memory


def _replay_batch(net, segments, memories, device):
    lengths = [len(seg["action"]) for seg in segments]
    length, width = max(lengths), len(lengths)
    valid = torch.zeros((length, width), dtype=torch.bool)
    starts = torch.zeros_like(valid)
    actions = torch.zeros((length, width, 3), dtype=torch.long)
    # Feature-pad once across streams, then map the packed rows to time-major.
    # Repeating the last observation for temporal padding keeps distributions
    # well-formed; those rows contribute no loss, metrics or carried state.
    perm = torch.empty((length, width), dtype=torch.long)
    offset = 0
    for j, (seg, n) in enumerate(zip(segments, lengths, strict=True)):
        valid[:n, j], starts[:n, j], actions[:n, j] = seg["valid"], seg["start"], seg["action"]
        perm[:, j] = torch.arange(length).clamp_max(n - 1) + offset
        offset += n
    obs = concat_padded(tuple(_compatible_obs(seg["obs"], net.config) for seg in segments))
    obs = obs.index_select(perm.flatten()).to(device)
    # Real invalid steps still advance LSTM memory, but may have sentinel actions.
    actions.masked_fill_(~valid.unsqueeze(-1), 0)
    with autocast(device, True):
        (step,) = replay_packed(net, obs, concatenate_tensor_records(tuple(memories)),
                                starts.to(device), actions.to(device), encode_block=TBPTT)
    # Gather the final REAL time of each stream, even if that decision was invalid.
    final_rows = torch.tensor([(n - 1) * width + j for j, n in enumerate(lengths)], device=device)
    state = step.state.detach().index_select(final_rows)
    return obs, valid.flatten().to(device), step, [state.narrow_batch(j, 1) for j in range(width)]


def _possible(logp):
    return torch.isfinite(logp) & (logp > torch.finfo(logp.dtype).min / 2)


def _nll(step, valid):
    logp = step.log_prob[valid]
    if not _possible(logp).all():
        raise ValueError("a valid demonstration action is masked or non-finite under this policy")
    return -logp.double().sum(), logp.numel()


def _update(net, optimizer, segments, memories, device, replay_chunk):
    # Validation populates weight-dependent inference tables. Do not use them
    # for no-grad (zero-valid) training chunks after parameters have changed.
    net.__dict__.pop("_rollout_static_memory", None)
    optimizer.zero_grad(set_to_none=True)
    counts = [int(seg["valid"].sum()) for seg in segments]
    count = sum(counts)
    total, next_memory = 0., []
    for first in range(0, len(segments), replay_chunk):
        last = first + replay_chunk
        has_loss = any(counts[first:last])
        with torch.set_grad_enabled(has_loss):
            obs, valid, step, states = _replay_batch(net, segments[first:last], memories[first:last], device)
            next_memory.extend(states)
            if has_loss:
                loss_sum, _ = _nll(step, valid)
                (loss_sum / count).backward()
                total += float(loss_sum.detach())
                del loss_sum
        # Do not retain one chunk's graph or input while building the next.
        del obs, valid, step
    if count:
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP, error_if_nonfinite=True)
        optimizer.step()
    return total, count, next_memory


def _parts(batch):
    return [_slice_segment(part.segment, part.first, part.last) for part in batch]


def _memories(net, memories, batch):
    return [net.initial_state(1) if part.reset else memories[part.slot] for part in batch]


def _inference_batches(path, split, streams):
    games = GameStreams(enumerate(_games(path, split)), streams)
    while batch := games.take():
        for first in range(0, len(batch), INFERENCE_CHUNK):
            chunk = batch[first:first + INFERENCE_CHUNK]
            yield chunk, _parts(chunk)


def _late_totals(segments, valid, step):
    """Per stream/cohort: valid decisions, demonstration plays, sum of gate probabilities."""
    width = len(segments)
    masks = [(j, k, seg[key]) for j, seg in enumerate(segments)
             for k, key in enumerate(LATE_COHORTS) if key in seg]
    if not masks:  # Legacy replay shards have no cohort labels.
        return np.zeros((width, len(LATE_COHORTS), 3))
    mask = torch.zeros((valid.numel() // width, width, len(LATE_COHORTS)), dtype=torch.bool)
    for j, k, values in masks:
        mask[:len(values), j, k] = values
    # The converter's valid mask already excludes unavailable/locked decisions;
    # keep the same denominator across policies, including models with P(play)=0.
    eligible = mask.to(valid.device) & valid.reshape(-1, width, 1)
    plays = (step.action[:, 0] == GATE_ACT).reshape(-1, width, 1)
    probability = step.gate[:, GATE_ACT].exp().reshape(-1, width, 1)
    return torch.stack((eligible.sum(dim=0), (eligible & plays).sum(dim=0),
                        probability.masked_fill(~eligible, 0.).sum(dim=0, dtype=torch.float64)),
                       dim=-1).cpu().numpy()


@torch.no_grad()
def _valid_nll(net, path, device, streams=STREAMS, late_totals=None):
    with autocast(device, True):
        net.refresh_rollout_static_memory()
    total, count = 0., 0
    memories = [None] * streams
    for batch, segments in _inference_batches(path, "valid", streams):
        _, valid, step, states = _replay_batch(net, segments, _memories(net, memories, batch), device)
        for part, state in zip(batch, states, strict=True):
            memories[part.slot] = state
        value, n = _nll(step, valid)
        total += float(value)
        count += n
        if late_totals is not None:
            late_totals += _late_totals(segments, valid, step).sum(axis=0)
    if not count:
        raise ValueError(f"{path}: validation split has no valid decisions")
    return total / count, count


def _validation(net, path, device, streams):
    totals = np.zeros((len(LATE_COHORTS), 3))
    nll, count = _valid_nll(net, path, device, streams, totals)
    late = {f"valid_{key}_model_play_probability": float(probability / n) if n else None
            for key, (n, _, probability) in zip(LATE_COHORTS, totals, strict=True)}
    return nll, count, late


def _report_row(history, path):
    _write_text(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in history))
    print(json.dumps(history[-1], allow_nan=False), flush=True)


def train(args) -> int:
    """Train up to ``limit_steps`` decisions per epoch, if requested."""
    out = _output_path(Path(args.out))
    data, valid = Path(args.data), Path(args.valid)
    summary = _dataset_summary(data, ("train",))
    valid_summary = _dataset_summary(valid, ("valid",))
    steps = summary.get("steps")
    if steps is None:
        steps = sum(len(s["action"]) for game in _games(data, "train") for s in game["segments"])
    steps = min(int(steps), args.limit_steps) if args.limit_steps is not None else int(steps)
    if steps <= 0:
        raise ValueError("train split has no decisions")
    streams, chunk = _batch_sizes(args)
    with _cpu_threads(device := _device(args.device)):
        base = Path(args.base)
        settings = dict(data=str(data.resolve()), valid=str(valid.resolve()), base=str(base.resolve()),
                        data_identity=_dataset_identity(data, summary),
                        valid_identity=_dataset_identity(valid, valid_summary),
                        base_identity=_file_signature(base),
                        lr=args.lr, steps=steps, device=str(device), seed=SEED,
                        streams=streams, replay_chunk=chunk)
        return _train(args, out, data, valid, steps, device, settings)


def _batch_sizes(args):
    streams = getattr(args, "streams", STREAMS)
    chunk = getattr(args, "replay_chunk", REPLAY_CHUNK)
    if streams < 1 or chunk < 1:
        raise ValueError("streams and replay-chunk must be positive")
    return streams, chunk


@torch.no_grad()
def _weight_delta(net, base_weights):
    return sum(float((param.detach().cpu().double() - base).square().sum())
               for param, base in zip(net.parameters(), base_weights, strict=True)) ** .5


def _train(args, out, data, valid, steps, device, settings):
    out.mkdir(parents=True, exist_ok=True)
    latest, best, log = (out / name for name in ("latest.pt", "best.pt", "metrics.jsonl"))
    saved = None
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved.get("version") != 3:
            raise ValueError(f"{latest}: checkpoint predates parallel demo replay; use a new output directory")
        changed = [key for key, value in settings.items() if saved["settings"].get(key) != value]
        if changed:
            raise ValueError(f"{latest}: resume inputs or settings changed: {', '.join(changed)}")
    torch.manual_seed(SEED)
    net = load_firstlight_model(args.base, device=device).eval()
    base_weights = tuple(param.detach().cpu().double() for param in net.parameters())
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=ADAM_EPS)
    streams, chunk = settings["streams"], settings["replay_chunk"]
    names = [name for name, _ in settings["data_identity"]["shards"]]
    epoch = cursor = stale = updates = 0
    stream_state = None
    if saved is not None:
        net.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        epoch, cursor, stale = saved["epoch"], saved["cursor"], saved["stale"]
        best_nll, history = saved["best_nll"], saved["history"]
        stream_state, updates = saved["stream_state"], saved["updates"]
        # Recover if interrupted after committing latest.pt but before either sidecar.
        if history[-1]["improved"]:
            export_policy(net, best)
        elif not best.is_file():
            raise FileNotFoundError(f"missing best policy for {latest}: {best}")
        _report_row(history, log)

    def save(stream_state):
        payload = dict(version=3, settings=settings, model_state_dict=cpu_state(net),
                       optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                       epoch=epoch, cursor=cursor, stale=stale, best_nll=best_nll, history=history,
                       stream_state=stream_state, updates=updates)
        if device.type == "cuda":
            payload["cuda_rng"] = torch.cuda.get_rng_state(device)
        atomic_save(payload, latest)
        if history[-1]["improved"]:
            export_policy(net, best)
        _report_row(history, log)

    if saved is None:
        best_nll, n_valid, late = _validation(net, valid, device, streams)
        history = [dict(stage="base", epoch=0, step=0, valid_nll=best_nll, valid_steps=n_valid, improved=True,
                        updates=0, interval_updates=0, weight_delta_l2=0., steps_per_second=None,
                        cuda_peak_allocated_bytes=None, **late)]
        save(None)
    del saved
    stops = sorted({(steps * quarter + 3) // 4 for quarter in range(1, 5)})
    while epoch < args.epochs and stale < PATIENCE:
        order = ShuffledGames(names, lambda name: _games(data / name, "train"), SEED, epoch,
                              stream_state["order"] if stream_state else (0, 0))
        games = GameStreams(order, streams, stream_state["slots"] if stream_state else None)
        memories = [None] * streams
        if stream_state:
            for slot, state in enumerate(stream_state["memories"]):
                if state is not None:
                    memories[slot] = replace(net.initial_state(1), hidden=state[0].to(device),
                                             cell=state[1].to(device))
        stream_state = None
        for stop in stops:
            if cursor >= stop:
                continue
            started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            begin = cursor
            interval_loss, interval_count, interval_updates = 0., 0, 0
            while cursor < stop:
                batch = games.take(stop - cursor)
                if not batch:
                    raise ValueError(f"{data}: summary promises {steps} steps, only found {cursor}")
                segments = _parts(batch)
                value, count, states = _update(net, optimizer, segments, _memories(net, memories, batch),
                                               device, chunk)
                for part, state in zip(batch, states, strict=True):
                    memories[part.slot] = state
                interval_loss += value
                interval_count += count
                interval_updates += int(count > 0)
                cursor += sum(part.length for part in batch)
                del batch, segments, states
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            rate = (cursor - begin) / max(time.perf_counter() - started, 1e-12)
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            updates += interval_updates
            nll, n_valid, late = _validation(net, valid, device, streams)
            improved = nll < best_nll
            stale = 0 if improved else stale + 1
            best_nll = min(best_nll, nll)
            history.append(dict(stage="train", epoch=epoch + 1, step=cursor,
                                train_nll=interval_loss / interval_count if interval_count else None,
                                train_steps=interval_count, valid_nll=nll, valid_steps=n_valid,
                                improved=improved, stale=stale, updates=updates, interval_updates=interval_updates,
                                weight_delta_l2=_weight_delta(net, base_weights), steps_per_second=rate,
                                cuda_peak_allocated_bytes=peak, **late))
            if cursor == steps:
                epoch, cursor = epoch + 1, 0
                save(None)
            else:
                positions = games.positions()
                save(dict(order=order.position, slots=positions, memories=[
                    (memory.hidden.cpu().clone(), memory.cell.cpu().clone())
                    if pos is not None and pos[1:] != (0, 0) else None
                    for pos, memory in zip(positions, memories, strict=True)
                ]))
            if stale >= PATIENCE:
                return 0
        del games, order, memories
    return 0


def _near_mass(location, target, width):
    cells = torch.arange(location.shape[-1], device=location.device)
    dx = cells % width - (target % width)[:, None]
    dy = cells // width - (target // width)[:, None]
    return (location * ((dx.square() + dy.square()) <= 1.5 ** 2)).sum(dim=-1)


def _hog_probability(gate, candidate, vocab, legal, hog_vocab):
    hog = (vocab == hog_vocab) & legal
    return gate * candidate.masked_fill(~hog, 0.).sum(dim=-1), hog.any(dim=-1)


class _Match:
    def __init__(self, policies):
        self.sums = np.zeros((policies, 3), dtype=np.float64)
        self.counts = np.zeros((policies, 3), dtype=np.int64)
        self.impossible = np.zeros(policies, dtype=np.int64)
        self.timing = [[] for _ in range(policies)]
        self.late = np.zeros((policies, len(LATE_COHORTS), 3))

    def add(self, i, sums, counts, scores, labels, impossible):
        self.sums[i] += sums
        self.counts[i] += counts
        self.impossible[i] += impossible
        self.timing[i].append((scores, labels))


class _Auc:
    """Exact weighted rank AUC (half credit for ties); sort once per policy."""

    def __init__(self, scores, labels, groups):
        order = scores.argsort(kind="stable")
        self.groups, self.labels = groups[order], labels[order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1] if scores.size else None

    def __call__(self, weights):
        if self.starts is None:
            return np.nan
        row_weights = weights[self.groups]
        positives = np.add.reduceat(row_weights * self.labels, self.starts)
        negatives = np.add.reduceat(row_weights * ~self.labels, self.starts)
        pairs = int(positives.sum()) * int(negatives.sum())
        if not pairs:
            return np.nan
        return np.dot(positives, negatives.cumsum() - .5 * negatives) / pairs


def _bootstrap(matches, replicas=1000):
    if not matches:
        raise ValueError("score split contains no matches")
    sums = np.stack([match.sums for match in matches])
    counts = np.stack([match.counts for match in matches])
    impossible = np.stack([match.impossible for match in matches])
    late = np.stack([match.late for match in matches])
    aucs = []
    for i in range(sums.shape[1]):
        data = [(x, y, j) for j, match in enumerate(matches) for x, y in match.timing[i] if len(x)]
        if data:
            x, y, j = zip(*data)
            aucs.append(_Auc(np.concatenate(x), np.concatenate(y),
                             np.repeat(j, [len(part) for part in x])))
        else:
            aucs.append(_Auc(np.array([]), np.array([], dtype=bool), np.array([], dtype=np.int64)))

    def measure(weights):
        w = weights[:, None, None]
        n = (w * counts).sum(axis=0)
        means = np.divide((w * sums).sum(axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)
        means[(weights[:, None] * impossible).sum(axis=0) > 0, 0] = np.nan
        late_steps, late_plays, late_prob = (w[..., None] * late).sum(axis=0).transpose(2, 0, 1)
        numerators = np.stack((late_plays, late_prob, late_prob), axis=-1)
        denominators = np.stack((late_steps, late_steps, late_plays), axis=-1)
        late_means = np.divide(numerators, denominators, out=np.full_like(numerators, np.nan),
                               where=denominators > 0)
        return np.column_stack((means, [auc(weights) for auc in aucs])), late_means

    size = len(matches)
    point, late_point = measure(np.ones(size, dtype=np.int64))
    rng = np.random.default_rng(SEED)
    samples, late_samples = map(np.stack, zip(*(
        measure(np.bincount(rng.integers(size, size=size), minlength=size)) for _ in range(replicas)
    )))
    late_totals = late.sum(axis=0)

    def interval(values):
        defined = values[np.isfinite(values)]
        return np.quantile(defined, [.025, .975]).tolist() if defined.size else None

    def finite(x):
        return float(x) if np.isfinite(x) else None

    def estimate(value, base, draws, base_draws):
        delta = value - base
        return dict(value=finite(value), ci95=interval(draws) if np.isfinite(value) else None,
                    delta=finite(delta),
                    delta_ci95=interval(draws - base_draws) if np.isfinite(delta) else None)

    reports = []
    for i in range(sums.shape[1]):
        report = {name: estimate(point[i, j], point[0, j], samples[:, i, j], samples[:, 0, j])
                  for j, name in enumerate(METRICS)}
        for k, cohort in enumerate(LATE_COHORTS):
            steps, plays, _ = late_totals[i, k]
            report[cohort] = dict(valid_steps=int(steps), plays=int(plays), **{
                name: estimate(late_point[i, k, j], late_point[0, k, j],
                               late_samples[:, i, k, j], late_samples[:, 0, k, j])
                for j, name in enumerate(LATE_METRICS)
            })
        reports.append(report)
    return reports


@torch.no_grad()
def _score(data, split, nets, device, hog_vocab, streams=STREAMS):
    matches = {}
    seats = hog_decisions = hog_plays = 0
    memories = [[None] * streams for net in nets]
    for batch, segments in _inference_batches(data, split, streams):
        per_policy = []
        for net, memory in zip(nets, memories, strict=True):
            obs, valid, step, states = _replay_batch(net, segments, _memories(net, memory, batch), device)
            for part, state in zip(batch, states, strict=True):
                memory[part.slot] = state
            rows = _score_rows(net, obs, valid, step, hog_vocab)
            late = _late_totals(segments, valid, step)
            per_policy.append((rows.reshape(-1, len(batch), rows.shape[-1]).cpu().numpy(), late))
            del obs, valid, step, rows
        for j, (part, segment) in enumerate(zip(batch, segments, strict=True)):
            # New games are assigned in source order to ascending slot indices.
            # Register matches in that order, not in completion order, so the
            # bootstrap's seeded weights map to the same matches at any width.
            match = matches.get(part.match_id)
            if match is None:
                matches[part.match_id] = match = _Match(len(nets))
            seats += int(part.reset)
            hog_labels = np.array([name == "hog_rider" for name in segment["cards"]], dtype=bool)
            columns = [rows[:part.length, j] for rows, _ in per_policy]
            common_hog = np.logical_and.reduce([col[:, 7].astype(bool) for col in columns])
            labels = hog_labels[common_hog]
            hog_decisions += labels.size
            hog_plays += int(labels.sum())
            for i, col in enumerate(columns):
                totals = col[:, :7].sum(axis=0)
                match.add(i, totals[:3], totals[3:6].astype(np.int64),
                          col[common_hog, 8], labels, int(totals[6]))
                match.late[i] += per_policy[i][1][j]
    return list(matches.values()), (seats, hog_decisions, hog_plays)


def _score_rows(net, obs, valid, step, hog_vocab):
    # Return sums, counts, impossible, eligible, hog score per time-major row.
    plays = valid & (step.action[:, 0] == GATE_ACT)
    grid = plays & step.grid
    near = step.log_prob.new_zeros(step.log_prob.shape)
    near[grid] = _near_mass(step.location[grid].exp(), step.action[grid, 2], net.config.board_width)
    c = obs.candidates
    legal = ShadowCandidateLegality(
        c, net.config, elixir_multiplier=elixir_multiplier_from_match_scalars(obs.match_scalars),
        allowed_delay_bins=net._inference_delay_offset_mask,
    ).candidate_mask()
    actual = step.action[:, 1]
    correct = plays & (step.candidate.argmax(dim=-1) == actual) & legal.gather(1, actual[:, None]).squeeze(1)
    hog, available = _hog_probability(step.gate[:, GATE_ACT].exp(), step.candidate.exp(),
                                      c.visible_card_vocab_id, legal & (c.variant == CANDIDATE_DEPLOY), hog_vocab)
    possible = _possible(step.log_prob)
    loss = -step.log_prob.masked_fill(~(possible & valid), 0.).double()
    return torch.stack((loss, correct, near, valid, plays, grid, valid & ~possible, available & valid, hog), dim=1)


def score(args) -> int:
    data, out = Path(args.data), _output_path(Path(args.out))
    split = _dataset_summary(data, ("held", "valid"))["split"]
    paths = [Path(path) for path in args.policies]
    streams, _ = _batch_sizes(args)
    replicas = 1000
    with _cpu_threads(device := _device(args.device)):
        bundle = load_catalog_bundle()
        hog_vocab = int(bundle["name_to_vocab"]["hog_rider"])
        nets = [load_firstlight_model(path, bundle=bundle, device=device).eval() for path in paths]
        for net in nets:
            with autocast(device, True):
                net.refresh_rollout_static_memory()
        matches, (seats, hog_decisions, hog_plays) = _score(data, split, nets, device, hog_vocab, streams)
    summaries = _bootstrap(matches, replicas)
    rows = []
    for i, (path, metrics) in enumerate(zip(paths, summaries, strict=True)):
        steps, plays, placements = sum((m.counts[i] for m in matches), start=np.zeros(3, dtype=np.int64))
        rows.append(dict(path=str(path), valid_steps=int(steps), plays=int(plays), placements=int(placements),
                         impossible_actions=int(sum(m.impossible[i] for m in matches)), **metrics))
    report = dict(split=split, held_out=split == "held", device=str(device),
                  bootstrap_unit="match_id", bootstrap_replicas=replicas, bootstrap_seed=SEED,
                  matches=len(matches), seats=seats, hog_eligible_steps=hog_decisions, hog_plays=hog_plays,
                  hog_eligibility="valid decision with a legal hog candidate under all scored policies",
                  late_lead_ratio_minimum=.5,
                  delta_direction="policy minus first policy", policies=rows)
    if split != "held":
        report["warning"] = "Validation smoke only; not held-out evidence."
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_text(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0
