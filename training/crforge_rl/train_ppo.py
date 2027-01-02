"""Offline self-play PPO trainer over the local crforge simulator.

Spawns one actor process per ``--actors`` slot; each actor runs ``--envs``
independent 1-wide crforge vectors, samples the current policy, and returns
decision streams. The trainer owns the critic and the policy update:

* collect ``current.pt`` -> actors -> per-stream value + GAE -> advantage
* critic warmup iterations collect critic-only features (``record_policy=False``)
* policy iterations also store observations/reference logits, then run PPO
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from multiprocessing import get_context

import numpy as np
import torch

from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
from cr_agent.policy.firstlight_v4.tensors import (
    concatenate_padded_tensor_records,
    concatenate_tensor_records,
)

from .decks import FOCUS_DECKS
from .duel import ROOT, engine_unavailable_reason
from . import live_check
from .inference_server import PolicyServer
from .live_conditions import Conditions
from .pool import Recorder, round_record
from .ppo_core import (
    CRITICS,
    Critic,
    atomic_save,
    cpu_state,
    export_policy,
    gae,
    load_training,
    policy_objective,
    reference_kl,
    replay_packed,
    save_critic,
    save_training,
)
from .rollout import EVERLIGHT, actor_main, autocast, full_speed, needs_reference, process_rss, training_seed  # noqa: F401
from .styles import PAST, SCRIPTED, parse_mix

DEFAULTS = {
    "base": EVERLIGHT,
    "trainable": "all",
    "replay_chunk": 8,
    "adam_beta1": 0.9,
    "seed": 0,
    "start_iteration": 0,
    "actors": 8,
    "envs": 2,
    "actor_threads": 1,
    "actor_device": "cuda",
    "bf16": True,
    "league": [0.4, 0.3, 0.15, 0.15],
    "deck_mix": [0.2, 0.3, 0.5],
    "vision_noise": True,
    "opponent_noise": False,
    "kl_initial": 0.05,
    "kl_min": 0.0,
    "kl_anneal": 1000,
    "kl_target": 0.0,
    "decisions_per_actor": 4000,
    "sequence_length": 32,
    "gamma": 0.999,
    "lam": 0.97,
    "draw_reward": -0.2,
    "crown_shaping": 0.3,
    "hp_shaping": 0.3,
    "clip": 0.1,
    "policy_lr": 1e-5,
    "critic_lr": 3e-4,
    "target_kl": 0.02,
    "epochs": 4,
    "minibatch_sequences": 8,
    "entropy_coef": 0.01,
    "critic_warmup": 2,
    "iterations": 1,
    "snapshot_every": 0,
    "out": None,
}

READY_TIMEOUT = 900.0  # seconds for actor JVM + model startup
COLLECT_TIMEOUT = 4 * 3600.0  # generous per-iteration safety net
MAX_SNAPSHOTS = 8
PAST_SELF_CARRYOVER = 5  # Battles ending just after a switch likely started against the previous self.
PAST_SELF_MEMORY = 200  # Older battles fade: over days the learner outgrows its first results.
ADAM_EPS = 1e-5
POLICY_LR_WARMUP_STEPS = 20
KL_STOP_MULTIPLIER = 1.5
CRITIC_BATCH = 1024
POST_KL_SEQUENCES = 32
TRAINER_VRAM_FRACTION = 0.5  # actors need the rest; above it Windows silently spills to slow shared memory
SERVER_VRAM_FRACTION = 0.7  # with --actor-device server the actors use none
CRITIC_EPOCHS = 4
KL_COEF_MAX = 10.0
CRITIC_ROWS = 8192
ADVANTAGE_CLIP = 5.0
# Only parameters read by first_distribution after encoding and advance_core.
DECISION_HEADS = {
    "gate_head", "decoder_initial", "cross_attention", "decoder_norm",
    "candidate_query", "candidate_key", "constant_spatial_memory",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULTS["base"])
    parser.add_argument("--anchor", type=Path,
                        help="policy the KL weight holds the learner to, if not --base (server mode only)")
    parser.add_argument("--anchor-lead-tower-up", action="store_true",
                        help="show the anchor or frozen target the fallen enemy tower at full health while it is one tower "
                             "ahead in the last 35 s of regular time (needs --anchor or --exploit)")
    parser.add_argument("--pool", type=Path, metavar="POLICY",
                        help="do not train a policy: play this one, record every iteration in out/pool for "
                             "advise.py and train only the critic (server mode, account deck and --resume only)")
    parser.add_argument("--guest", nargs=2, metavar=("POLICY", "SHARE"),
                        help="play a fixed policy on the account deck for this share of new battles")
    parser.add_argument("--exploit", type=Path, metavar="POLICY",
                        help="train on sampled opponent decks against this frozen policy on the focus deck "
                             "(requires --account-deck and --actor-device server; ignores --league)")
    parser.add_argument("--explore", nargs=2, type=float, metavar=("CARD", "TILE"),
                        help="flatten the learner's choice of card and tile while training; "
                             "the saved policy is not flattened (server mode only)")
    # These abbreviations selected --explore before --exploit existed.
    parser.add_argument("--ex", "--exp", "--expl", "--explo", dest="explore", nargs=2, type=float,
                        help=argparse.SUPPRESS)
    parser.add_argument("--opponent-styles", nargs="*", default=[], metavar="STYLE=WEIGHT",
                        help="how opponents play, e.g. self=7 rush=1 turtle=1 saver=1 (server mode only)")
    parser.add_argument("--trainable", choices=("all", "heads"), default=DEFAULTS["trainable"])
    parser.add_argument("--replay-chunk", type=int, default=DEFAULTS["replay_chunk"],
                        help="sequences per backward pass")
    parser.add_argument("--adam-beta1", type=float, default=DEFAULTS["adam_beta1"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--start-iteration", type=int, default=DEFAULTS["start_iteration"])
    parser.add_argument("--actors", type=int, default=DEFAULTS["actors"])
    parser.add_argument("--envs", type=int, default=DEFAULTS["envs"])
    parser.add_argument("--actor-threads", type=int, default=DEFAULTS["actor_threads"])
    parser.add_argument("--actor-device", default=DEFAULTS["actor_device"],
                        help="cuda or cpu: every actor runs its own networks; server: the trainer runs them all")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=DEFAULTS["bf16"])
    parser.add_argument("--league", type=float, nargs=4, default=DEFAULTS["league"],
                        help="opponent mix weights: current / everlight / snapshot / scripted (ignored with --exploit)")
    parser.add_argument("--deck-mix", type=float, nargs=3, default=DEFAULTS["deck_mix"],
                        metavar=("USER", "TRAIN", "RANDOM"),
                        help="deck mix weights: USER_DECK / TRAIN_DECKS / random formal pool")
    parser.add_argument("--account-deck", action="store_true",
                        help="the learner always plays the account's deck (deck-mix then picks the opponent's: "
                             "mirror / TRAIN_DECKS / random), half the time at the account's levels")
    parser.add_argument("--focus-deck", choices=tuple(FOCUS_DECKS), default="account",
                        help="which deck --account-deck stands for")
    Conditions.add_arguments(parser)
    parser.add_argument("--vision-noise", action=argparse.BooleanOptionalAction,
                        default=DEFAULTS["vision_noise"])
    parser.add_argument("--live-noise", nargs="?", const=True, default=False, choices=("measured",),
                        help="use the recognition errors seen in live matches; 'measured' takes the rates counted on "
                             "2026-12-26 (see vision_noise.py)")
    parser.add_argument("--see-levels", action="store_true",
                        help="give each side the towers' health at their levels, relative to its own cards")
    parser.add_argument("--full-view", action="store_true",
                        help="show the learner spells in flight and on the ground, and units left out until 2026-12-26")
    live_check.add_argument(parser)
    parser.add_argument("--late-lead", nargs=2, type=float, metavar=("SHARE", "RUSH"),
                        help="start this share of the battles where the learner led by one tower with at most 35 s of regular "
                             "time left; in the share RUSH of those the opponent goes all in")
    parser.add_argument("--late-hold", nargs=3, type=float, metavar=("SHARE", "SHORTEST", "LONGEST"),
                        help="in this share of the late one-tower leads the learner cannot play for that many seconds, so that "
                             "it also learns to start again after a long wait; those decisions teach through the KL weight only")
    parser.add_argument("--anchor-forward", action="store_true",
                        help="measure the divergence from the KL reference's side, as kickstarting does; it also pulls where "
                             "the learner has given up a choice the reference would make")
    parser.add_argument("--late-reference", action="store_true",
                        help="ask the KL reference after collection, in large batches, instead of at every tick")
    parser.add_argument("--opponent-noise", action="store_true", default=DEFAULTS["opponent_noise"])
    parser.add_argument("--kl-initial", type=float, default=DEFAULTS["kl_initial"])
    parser.add_argument("--kl-min", type=float, default=DEFAULTS["kl_min"])
    parser.add_argument("--kl-anneal", type=int, default=DEFAULTS["kl_anneal"])
    parser.add_argument("--kl-target", type=float, default=DEFAULTS["kl_target"],
                        help="hold the divergence from --base near this value by adjusting the KL weight every "
                             "iteration, from --kl-initial and never under --kl-min (0: follow the schedule)")
    parser.add_argument("--drift-stop", nargs=4, type=float, metavar=("GATE_LOW", "GATE_HIGH", "ELIXIR_DROP", "KL_MAX"),
                        help="stop on five-round metric drift from round 20 onward (default: off)")
    parser.add_argument("--decisions-per-actor", type=int, default=DEFAULTS["decisions_per_actor"])
    parser.add_argument("--sequence-length", type=int, default=DEFAULTS["sequence_length"])
    parser.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    parser.add_argument("--lam", type=float, default=DEFAULTS["lam"])
    parser.add_argument("--draw-reward", type=float, default=DEFAULTS["draw_reward"])
    parser.add_argument("--crown-shaping", type=float, default=DEFAULTS["crown_shaping"])
    parser.add_argument("--hp-shaping", type=float, default=DEFAULTS["hp_shaping"])
    parser.add_argument("--clip", type=float, default=DEFAULTS["clip"])
    parser.add_argument("--policy-lr", type=float, default=DEFAULTS["policy_lr"])
    parser.add_argument("--critic-lr", type=float, default=DEFAULTS["critic_lr"])
    parser.add_argument("--critic", choices=tuple(CRITICS), default="plain",
                        help="units: the critic also sees every unit, both hands and pending plays")
    parser.add_argument("--target-kl", type=float, default=DEFAULTS["target_kl"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--minibatch-sequences", type=int, default=DEFAULTS["minibatch_sequences"])
    parser.add_argument("--entropy-coef", type=float, default=DEFAULTS["entropy_coef"])
    parser.add_argument("--critic-warmup", type=int, default=DEFAULTS["critic_warmup"])
    parser.add_argument("--iterations", type=int, default=DEFAULTS["iterations"])
    parser.add_argument("--snapshot-every", type=int, default=DEFAULTS["snapshot_every"])
    parser.add_argument("--past-selves", type=int, default=0, metavar="ROUNDS",
                        help="keep all snapshots and resample the opponent every ROUNDS (server only)")
    parser.add_argument("--out", type=Path, default=DEFAULTS["out"])
    parser.add_argument("--resume", action="store_true", help="continue from out/latest.pt")
    return parser


def _build_settings(args: argparse.Namespace) -> dict:
    settings = {
        "base": str(args.base.resolve()),
        "anchor": str(args.anchor.resolve()) if args.anchor else None,
        "anchor_lead_tower_up": args.anchor_lead_tower_up,
        "pool": str(args.pool.resolve()) if args.pool else None,
        "guest": (str(Path(args.guest[0]).resolve()), float(args.guest[1])) if args.guest else None,
        "explore": args.explore,
        "opponent_styles": parse_mix(args.opponent_styles),
        "trainable": args.trainable,
        "replay_chunk": args.replay_chunk,
        "adam_beta1": args.adam_beta1,
        "seed": args.seed,
        "start_iteration": args.start_iteration,
        "actors": args.actors,
        "envs": args.envs,
        "actor_threads": args.actor_threads,
        "actor_device": args.actor_device,
        "bf16": args.bf16,
        "league": list(args.league),
        "deck_mix": list(args.deck_mix),
        "account_deck": args.account_deck,
        "focus_deck": args.focus_deck,
        "live_delay": args.live_delay,
        "live_levels": args.live_levels,
        "delay_mix": args.delay_mix,
        "live_decks": args.live_decks,
        "see_levels": args.see_levels,
        "full_view": args.full_view,
        "late_lead": args.late_lead,
        "late_hold": args.late_hold,
        "anchor_forward": args.anchor_forward,
        "late_reference": args.late_reference,
        "live_noise": args.live_noise,
        "vision_noise": args.vision_noise,
        "opponent_noise": args.opponent_noise,
        "kl_initial": args.kl_initial,
        "kl_min": args.kl_min,
        "kl_target": args.kl_target,
        "kl_anneal": args.kl_anneal,
        "decisions_per_actor": args.decisions_per_actor,
        "sequence_length": args.sequence_length,
        "gamma": args.gamma,
        "lam": args.lam,
        "draw_reward": args.draw_reward,
        "crown_shaping": args.crown_shaping,
        "hp_shaping": args.hp_shaping,
        "clip": args.clip,
        "policy_lr": args.policy_lr,
        "critic_lr": args.critic_lr,
        "critic": args.critic,
        "target_kl": args.target_kl,
        "epochs": args.epochs,
        "minibatch_sequences": args.minibatch_sequences,
        "entropy_coef": args.entropy_coef,
        "critic_warmup": args.critic_warmup,
        "iterations": args.iterations,
        "snapshot_every": args.snapshot_every,
        "resume": args.resume,
        "out": str(args.out.resolve()) if args.out is not None else None,
    }
    if args.drift_stop is not None:
        settings["drift_stop"] = args.drift_stop
    if args.past_selves:
        settings["past_selves"] = args.past_selves
    if args.exploit:
        settings["exploit"] = str(args.exploit.resolve())
    return settings


def _make_policy_optimizer(net, settings):
    for name, param in net.named_parameters():
        module = name.split(".", 1)[0]
        param.requires_grad_(settings["trainable"] == "all" or module in DECISION_HEADS
                             or module.startswith("location_"))
    return torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()),
                            lr=settings["policy_lr"], eps=ADAM_EPS,
                            betas=(settings["adam_beta1"], 0.999))


def kl_coef_at(iteration: int, settings: dict) -> float:
    # Absolute iteration so resumed runs continue the same annealing schedule.
    progress = min(1.0, max(0, iteration) / max(1, settings["kl_anneal"]))
    return settings["kl_initial"] + (settings["kl_min"] - settings["kl_initial"]) * progress


def adapt_kl(coef: float, drift: float | None, settings: dict) -> float:
    """The KL weight for the next iteration: up by half past 1.5 times the target, down by a third under half of it."""
    if drift is not None:
        if drift > 1.5 * settings["kl_target"]:
            coef *= 1.5
        elif drift < 0.5 * settings["kl_target"]:
            coef /= 1.5
    return min(max(coef, settings["kl_min"]), KL_COEF_MAX)


def policy_lr_at(base_lr: float, step_index: int) -> float:
    """Linear warmup over the first POLICY_LR_WARMUP_STEPS optimizer steps."""
    return float(base_lr) * min(1.0, (step_index + 1) / POLICY_LR_WARMUP_STEPS)


def _set_policy_lr(policy_opt, base_lr: float, step_index: int) -> None:
    rate = policy_lr_at(base_lr, step_index)
    for group in policy_opt.param_groups:
        group["lr"] = rate


def explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float | None:
    if returns.numel() == 0:
        return None
    variance = returns.var(unbiased=False).item()
    residual = (returns - values).var(unbiased=False).item()
    if variance < 1e-12:
        return 1.0 if (returns - values).abs().max().item() < 1e-6 else 0.0
    return 1.0 - residual / variance


@dataclass
class _Actor:
    idx: int
    conn: object
    proc: object


def _spawn_actors(settings: dict, scratch: Path) -> list[_Actor]:
    ctx = get_context("spawn")
    actors = []
    for idx in range(settings["actors"]):
        parent, child = ctx.Pipe(duplex=True)
        proc = ctx.Process(target=actor_main, args=(child, idx, settings, str(scratch)))
        proc.start()
        child.close()
        actors.append(_Actor(idx, parent, proc))
    return actors


def _policy_server(net, settings: dict, bundle, device: torch.device) -> PolicyServer:
    def load_snapshot(path, model):
        model = model or load_firstlight_model(settings["base"], bundle=bundle, device=device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"])
        return model

    def fixed(path):
        model = load_firstlight_model(path, bundle=bundle, device=device)
        with torch.no_grad(), autocast(device, settings["bf16"]):
            model.refresh_rollout_static_memory()
        return model

    anchor, guest = settings.get("anchor"), settings.get("guest")
    if target := settings.get("exploit"):
        keep_ref = needs_reference(settings, True)
        return PolicyServer(net, fixed(settings["base"]) if keep_ref and not anchor else None,
                            settings, device, autocast, load_snapshot,
                            anchor=fixed(anchor) if keep_ref and anchor else None, guest=fixed(target))
    recorder = None
    if settings["pool"]:
        anchor, names = None, bundle["name_to_vocab"]
        recorder = Recorder(settings["actors"] * settings["envs"], [int(names[card]) for card in FOCUS_DECKS[settings["focus_deck"]].cards], device)
    return PolicyServer(net, fixed(settings["base"]), settings, device, autocast, load_snapshot,
                        anchor=fixed(anchor) if anchor else None, recorder=recorder,
                        guest=fixed(guest[0]) if guest else None)


def _wait_ready(actors: list[_Actor], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    pending = {a.idx for a in actors}
    while pending and time.monotonic() < deadline:
        for a in actors:
            if a.idx not in pending:
                continue
            if a.conn.poll(0.05):
                msg = a.conn.recv()
                if msg[0] == "ready":
                    pending.remove(a.idx)
                elif msg[0] == "error":
                    raise RuntimeError(f"actor {a.idx} failed during startup:\n{msg[1]}")
                else:
                    raise RuntimeError(f"actor {a.idx} sent unexpected message {msg[0]!r} during startup")
            elif a.proc.exitcode is not None:
                raise RuntimeError(f"actor {a.idx} exited during startup with code {a.proc.exitcode}")
    if pending:
        raise TimeoutError(f"actors {sorted(pending)} did not become ready within {timeout:.0f}s")


def _recv_results(actors: list[_Actor], timeout: float) -> dict[int, tuple]:
    deadline = time.monotonic() + timeout
    received = {}
    while len(received) < len(actors):
        if time.monotonic() > deadline:
            raise TimeoutError("actor collection timed out")
        for a in actors:
            if a.idx in received:
                continue
            if a.conn.poll(0.05):
                msg = a.conn.recv()
                if msg[0] == "result":
                    received[a.idx] = msg[1]
                elif msg[0] == "error":
                    raise RuntimeError(f"actor {a.idx} failed during collection:\n{msg[1]}")
                else:
                    raise RuntimeError(f"actor {a.idx} sent unexpected message {msg[0]!r}")
            elif a.proc.exitcode is not None:
                raise RuntimeError(f"actor {a.idx} process exited with code {a.proc.exitcode}")
    return received


def _shutdown(actors: list[_Actor]) -> None:
    for a in actors:
        try:
            a.conn.send("stop")
        except (BrokenPipeError, EOFError, OSError):
            pass
    for a in actors:
        a.proc.join(timeout=30)
    for a in actors:
        if a.proc.is_alive():
            a.proc.terminate()
            a.proc.join(timeout=10)
    for a in actors:
        try:
            a.conn.close()
        except OSError:
            pass


def _interleave_minibatch(segments: list[dict], device: torch.device):
    """Stack equal-length segments into replay_packed's time-major (t*width+j) order."""
    length = int(segments[0]["action"].shape[0])
    width = len(segments)
    obs = concatenate_padded_tensor_records(tuple(seg["obs"] for seg in segments))
    perm = torch.tensor([j * length + t for t in range(length) for j in range(width)], dtype=torch.long)
    obs = obs.index_select(perm).to(device)
    initial = concatenate_padded_tensor_records(tuple(seg["initial"] for seg in segments)).to(device)
    starts = torch.stack([seg["start"] for seg in segments], dim=1).to(device)
    actions = torch.stack([seg["action"] for seg in segments], dim=1).to(device)
    return obs, initial, starts, actions


def _taken_up(segments: list[dict], device: torch.device) -> dict:
    """Step -> (columns, memories) of the battles in this minibatch that go on from a kept moment."""
    found = defaultdict(list)
    for column, seg in enumerate(segments):
        for step, memory in seg.get("taken_up", {}).items():
            found[step].append((column, memory))
    return {step: (torch.tensor([column for column, _ in rows], device=device),
                   concatenate_padded_tensor_records(tuple(memory for _, memory in rows)).to(device))
            for step, rows in found.items()}


def _compute_values_gae(streams: list[dict], critic: Critic, device: torch.device, settings: dict):
    """Value each decision, run GAE per stream, and normalize advantages over valid rows."""
    per_stream = []
    all_features = []
    for stream in streams:
        segs = stream["segments"]
        features = torch.cat([s["features"] for s in segs], dim=0)
        rewards = torch.cat([s["reward"] for s in segs], dim=0)
        dones = torch.cat([s["done"] for s in segs], dim=0)
        valid = torch.cat([s["valid"] for s in segs], dim=0)
        per_stream.append((segs, features, rewards, dones, valid, stream["bootstrap"]))
        all_features.append(features)
    with torch.no_grad():
        # In parts: the unit critic needs gigabytes for a whole rollout at once.
        values = torch.cat([critic(part.to(device)).cpu()
                            for part in torch.cat(all_features, dim=0).split(CRITIC_ROWS)])
    bootstrap_values = []
    for _, _, _, _, _, bootstrap in per_stream:
        if bootstrap is None:
            bootstrap_values.append(0.0)
        else:
            with torch.no_grad():
                bootstrap_values.append(critic(bootstrap.unsqueeze(0).to(device)).item())
    segments_out = []
    critic_x, critic_y = [], []
    valid_adv = []
    gate_probs, entropies = [], []
    offset = 0
    for (segs, features, rewards, dones, valid, _), boot_val in zip(per_stream, bootstrap_values, strict=True):
        length = features.shape[0]
        v = values[offset:offset + length]
        offset += length
        adv, returns = gae(rewards, v, dones, boot_val, gamma=settings["gamma"], lam=settings["lam"])
        pos = 0
        for seg in segs:
            n = int(seg["action"].shape[0])
            copy = dict(seg)
            copy["adv"] = adv[pos:pos + n]
            copy["returns"] = returns[pos:pos + n]
            segments_out.append(copy)
            pos += n
        critic_x.append(features)
        critic_y.append(returns)
        valid_adv.append(adv[valid])
        gate_probs.append(torch.cat([s["gate"] for s in segs]))
        entropies.append(torch.cat([s["entropy"] for s in segs]))
    adv_valid = torch.cat(valid_adv) if valid_adv else torch.zeros(0)
    if adv_valid.numel():
        adv_mean = adv_valid.mean().item()
        adv_std = adv_valid.std(unbiased=False).item()
    else:
        adv_mean = 0.0
        adv_std = 0.0
    denom = adv_std + 1e-8
    normalized_valid = []
    clipped_count = 0
    for seg in segments_out:
        normalized = (seg["adv"] - adv_mean) / denom
        valid_mask = seg["valid"]
        if valid_mask.any():
            valid_values = normalized[valid_mask]
            normalized_valid.append(valid_values)
            clipped_count += int((valid_values.abs() > ADVANTAGE_CLIP).sum().item())
        seg["adv"] = normalized.clamp(-ADVANTAGE_CLIP, ADVANTAGE_CLIP)
    n_valid = sum(int(v.numel()) for v in normalized_valid)
    clipped_fraction = clipped_count / n_valid if n_valid else 0.0
    normalized_std = (torch.cat(normalized_valid).std(unbiased=False).item()
                      if normalized_valid and n_valid else 0.0)
    critic_x = torch.cat(critic_x)
    critic_y = torch.cat(critic_y)
    gate_prob_mean = torch.cat(gate_probs).mean().item() if gate_probs else None
    entropy_mean = torch.cat(entropies).mean().item() if entropies else None
    return (segments_out, critic_x, critic_y, values, adv_mean, adv_std,
            clipped_fraction, normalized_std, gate_prob_mean, entropy_mean)


def _train_critic(critic: Critic, critic_opt, x: torch.Tensor, y: torch.Tensor,
                  settings: dict, device: torch.device) -> float:
    count = x.shape[0]
    batch = CRITIC_BATCH  # independent of the policy minibatch, which may be the whole rollout
    rng = random.Random(settings["seed"] + 1_000_000)
    final = 0.0
    for _ in range(CRITIC_EPOCHS):
        idx = list(range(count))
        rng.shuffle(idx)
        losses = []
        for start in range(0, count, batch):
            chunk = idx[start:start + batch]
            xb = x[chunk].to(device)
            yb = y[chunk].to(device)
            critic_opt.zero_grad()
            pred = critic(xb)
            loss = torch.nn.functional.mse_loss(pred, yb)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite critic loss")
            loss.backward()
            for p in critic.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError("non-finite critic gradient")
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            critic_opt.step()
            losses.append(loss.item())
        if losses:
            final = float(np.mean(losses))
    return final


def _replay_minibatch(net, mb: list[dict], settings: dict, device: torch.device) -> dict:
    obs, initial, starts, actions = _interleave_minibatch(mb, device)
    adv = torch.stack([s["adv"] for s in mb], dim=1).reshape(-1).to(device)
    valid = torch.stack([s["valid"] for s in mb], dim=1).reshape(-1).to(device)
    old_logp = torch.stack([s["logp"] for s in mb], dim=1).reshape(-1).to(device)
    with autocast(device, settings["bf16"]):
        blocks = replay_packed(net, obs, initial, starts, actions, freeze_core=settings["trainable"] == "heads",
                               heat=settings.get("explore"), taken_up=_taken_up(mb, device))
    logp = torch.cat([b.log_prob for b in blocks]).float()
    gate_logits = torch.cat([b.gate for b in blocks]).float()
    cand_logits = torch.cat([b.candidate for b in blocks]).float()
    loc_logits = torch.cat([b.location for b in blocks]).float()
    grid = torch.cat([b.grid for b in blocks]).bool()
    legal = torch.cat([b.legal for b in blocks]).bool()
    entropy = torch.cat([b.entropy for b in blocks]).float()
    return {
        "adv": adv,
        "valid": valid,
        "old_logp": old_logp,
        "logp": logp,
        "gate": gate_logits,
        "candidate": cand_logits,
        "location": loc_logits,
        "grid": grid,
        "legal": legal,
        "entropy": entropy,
        "actions_flat": actions.reshape(-1, 3),
    }


def _reference_kl_tensor(mb: list[dict], outs: dict, device: torch.device, forward: bool = False) -> torch.Tensor | None:
    if not all("reference" in seg for seg in mb):
        return None
    ref_dim = mb[0]["reference"].shape[1]
    ref = torch.stack([s["reference"] for s in mb], dim=1).reshape(-1, ref_dim).to(device)
    n_c = outs["candidate"].size(1)
    n_l = outs["location"].size(1)
    step = SimpleNamespace(candidate=outs["candidate"], action=outs["actions_flat"],
                           location=outs["location"], grid=outs["grid"], gate=outs["gate"])
    behavior = torch.stack([s["candidate_logp"] for s in mb], dim=1).reshape(-1).to(device)
    return reference_kl(step, ref[:, 0:2], ref[:, 2:2 + n_c], ref[:, 2 + n_c:2 + n_c + n_l], behavior,
                        forward=forward)


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    return value if math.isfinite(value) else None


def _post_update_kl(net, segments: list[dict], settings: dict, device: torch.device) -> dict:
    """Replay a fixed segment batch after the update: updated vs collection KL."""
    by_length = defaultdict(list)
    for seg in segments:
        if bool(seg["valid"].any()):
            by_length[int(seg["action"].shape[0])].append(seg)
    if not by_length:
        return {}
    length = (settings["sequence_length"] if settings["sequence_length"] in by_length
              else max(by_length, key=lambda key: len(by_length[key])))
    pool = by_length[length]
    # One forward pass: keep it small even when the policy minibatch is the whole rollout.
    count = min(len(pool), POST_KL_SEQUENCES)
    mb = [pool[i * len(pool) // count] for i in range(count)]
    net.eval()
    with torch.no_grad():
        outs = _replay_minibatch(net, mb, settings, device)
        valid = outs["valid"]
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return {}
        delta = torch.where(valid, outs["logp"] - outs["old_logp"], torch.zeros_like(outs["logp"]))
        approx_kl = ((torch.expm1(delta) - delta).sum() / n_valid).item()
        err = (delta[valid].exp() - 1.0).abs()
        ref_values = _reference_kl_tensor(mb, outs, device, bool(settings.get("anchor_forward")))
        ref_kl = None
        if ref_values is not None:
            legal = outs["legal"]
            ref_kl = (ref_values[legal].mean() if legal.any() else torch.zeros((), device=device)).item()
    return {
        "approx_kl": _finite_or_none(approx_kl),
        "reference_kl": _finite_or_none(ref_kl),
        "ratio_mean": _finite_or_none(err.mean().item()),
        "ratio_max": _finite_or_none(err.max().item()),
        "valid_decisions": n_valid,
        "segments": len(mb),
        "length": int(length),
    }


def _train_policy(net, policy_opt, segments: list[dict], settings: dict,
                  device: torch.device, iteration: int, *, policy_step: int = 0,
                  kl_coef: float | None = None) -> dict:
    groups = defaultdict(list)
    for seg in segments:
        groups[int(seg["action"].shape[0])].append(seg)
    if kl_coef is None:
        kl_coef = kl_coef_at(iteration, settings)
    rng = random.Random((settings["seed"] * 1_000_003 + iteration) % (2 ** 32))
    minibatches = []
    for length, segs in groups.items():
        rng.shuffle(segs)
        for i in range(0, len(segs), settings["minibatch_sequences"]):
            minibatches.append(segs[i:i + settings["minibatch_sequences"]])

    net.eval()
    first = True
    ratio_max = ratio_mean = None
    totals = defaultdict(float)
    valid_weight = 0
    ref_weight = 0
    minibatches_run = 0
    epochs_run = 0
    skipped_empty = 0
    stopped_early = False
    kl_trigger = None
    replay_chunk = settings["replay_chunk"]
    for _ in range(settings["epochs"]):
        rng.shuffle(minibatches)
        for mb in minibatches:
            valid_cpu = torch.stack([s["valid"] for s in mb], dim=1).reshape(-1)
            n_valid = int(valid_cpu.sum().item())
            if n_valid == 0:
                # No valid decisions: skip this minibatch (no divide by zero).
                skipped_empty += 1
                continue
            # Gradients accumulate over small chunks, weighted by their share of
            # valid decisions, while only one chunk's graph is in memory.
            policy_opt.zero_grad()
            kl_value = policy_value = entropy_value = 0.0
            ref_value = None
            for start in range(0, len(mb), replay_chunk):
                chunk = mb[start:start + replay_chunk]
                if not any(bool(s["valid"].any()) or "reference" in s for s in chunk):
                    continue
                outs = _replay_minibatch(net, chunk, settings, device)
                logp, old_logp, adv = outs["logp"], outs["old_logp"], outs["adv"]
                valid, legal = outs["valid"], outs["legal"]
                share = int(valid.sum().item()) / n_valid

                if first and share:
                    delta = torch.where(valid, logp - old_logp, torch.zeros_like(logp))
                    ratio_err = (delta[valid].exp() - 1.0).abs()
                    ratio_max = ratio_err.max().item()
                    ratio_mean = ratio_err.mean().item()
                    first = False

                policy_loss, approx_kl = policy_objective(logp, old_logp, adv, valid, settings["clip"])
                entropy_term = outs["entropy"][valid].sum() / valid.sum().clamp_min(1)
                loss = share * (policy_loss - settings["entropy_coef"] * entropy_term)
                ref_values = _reference_kl_tensor(chunk, outs, device, bool(settings.get("anchor_forward")))
                if ref_values is not None and legal.any():
                    # Decisions the learner was kept from still teach here, each with the weight of a valid one.
                    ref_kl = ref_values[legal].sum() / n_valid
                    ref_value = (ref_value or 0.0) + ref_kl.item()
                    if kl_coef > 0:
                        loss = loss + kl_coef * ref_kl
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite policy loss at iteration {iteration}")
                kl_value += share * float(approx_kl.item())
                policy_value += share * policy_loss.item()
                entropy_value += share * entropy_term.item()
                loss.backward()
                del outs, loss

            if kl_value > KL_STOP_MULTIPLIER * settings["target_kl"]:
                # Check before the optimizer step: do not apply this update.
                policy_opt.zero_grad()
                stopped_early = True
                kl_trigger = kl_value
                break

            for p in net.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError(f"non-finite policy gradient at iteration {iteration}")
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            _set_policy_lr(policy_opt, settings["policy_lr"], policy_step)
            policy_opt.step()
            policy_step += 1

            weight = float(n_valid)
            totals["policy_loss"] += policy_value * weight
            totals["approx_kl"] += kl_value * weight
            totals["entropy"] += entropy_value * weight
            if ref_value is not None:
                totals["reference_kl"] += ref_value * weight
                ref_weight += n_valid
            valid_weight += n_valid
            minibatches_run += 1
        epochs_run += 1
        if stopped_early:
            break

    def average(name: str) -> float | None:
        return totals[name] / valid_weight if valid_weight else None

    with autocast(device, settings["bf16"]):
        net.refresh_rollout_static_memory()
    post = _post_update_kl(net, segments, settings, device)
    return {
        "policy_loss": average("policy_loss"),
        "approx_kl": average("approx_kl"),
        "reference_kl": totals["reference_kl"] / ref_weight if ref_weight else None,
        "entropy": average("entropy"),
        "ratio_max": ratio_max,
        "ratio_mean": ratio_mean,
        "kl_coef": kl_coef,
        "epochs_run": epochs_run,
        "minibatches_run": minibatches_run,
        "skipped_empty_minibatches": skipped_empty,
        "stopped_early": stopped_early,
        "kl_trigger_approx_kl": kl_trigger,
        "policy_step": policy_step,
        "post_update": post,
    }


def _aggregate_payloads(payloads: list[dict]) -> dict:
    total_decisions = sum(p["decisions"] for p in payloads)
    elixir_sum = sum(p.get("elixir_at_play_sum", 0.0) for p in payloads)
    elixir_count = sum(p.get("elixir_at_play_count", 0) for p in payloads)
    timing = {}
    games = []
    full = full_wait = full_legal = full_legal_gate_sum = 0.0
    mask = {}
    fault_decks = []
    fault_cards = defaultdict(int)
    card_plays = defaultdict(int)
    rss = []
    allocated = []
    reserved = []
    actor_load = []
    actor_save = []
    for p in payloads:
        for k, v in p["timing"].items():
            timing[k] = timing.get(k, 0.0) + v
        games.extend(p["games"])
        counts = p["full_counts"]
        full += counts.get("full", 0)
        full_wait += counts.get("full_wait", 0)
        full_legal += counts.get("full_legal", 0)
        full_legal_gate_sum += counts.get("full_legal_gate_prob_sum", 0.0)
        for k, v in p["mask_stats"].items():
            mask[k] = mask.get(k, 0.0) + v
        rss.append(p["rss_bytes"])
        allocated.append(p["allocated"])
        reserved.append(p["reserved"])
        actor_load.append(p.get("_actor_load_seconds", 0.0))
        actor_save.append(p.get("_actor_save_seconds", 0.0))
        for k, v in counts.items():
            if k.startswith("play:"):
                card_plays[k[5:]] += int(v)
        for entry in p.get("fault_decks", ()):
            fault_decks.append(entry)
            for key in ("learner", "opponent"):
                for card in entry.get(key, ()):
                    fault_cards[card] += 1
    opponent = defaultdict(lambda: defaultdict(int))
    total_plays = 0
    waits = {}
    for name, rows in (("late_lead", [g for g in games if g[0] == "late_lead"]), ("whole", [g for g in games if g[0] != "late_lead"])):
        held = sum(g[3] for g in rows)
        waits[name] = sum(g[4] for g in rows) / held if held else None
    late = [g for g in games if g[0] == "late_lead"]
    late_steps = sum(g[6] for g in late)
    answers = sorted(g[5] for g in games if g[0] != "late_lead")
    for kind, result, plays, *_ in games:
        opponent[kind][result] += 1
        total_plays += plays
    wins = sum(opponent[k]["win"] for k in opponent)
    losses = sum(opponent[k]["loss"] for k in opponent)
    draws = sum(opponent[k]["draw"] for k in opponent)
    return {
        "decisions": total_decisions,
        "games": len(games),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "opponent_results": {k: dict(v) for k, v in sorted(opponent.items())},
        "plays_per_game": total_plays / len(games) if games else None,
        "elixir_at_play_mean": elixir_sum / elixir_count if elixir_count else None,
        # The opponent must play too, or the learner practises against nobody.
        "opponent_plays_per_game": sum(answers) / len(answers) if answers else None,
        "opponent_fewest_plays": answers[0] if answers else None,
        "full_elixir_wait_by_start": waits,
        # Battles taken up at a late lead: does the learner still try cards, and does it stop holding a full bar?
        "late_lead_play": {"battles": len(late), "decisions": late_steps, "plays_per_battle": sum(g[7] for g in late) / len(late),
                           "play_share": sum(g[7] for g in late) / late_steps, "full_wait_share": sum(g[4] for g in late) / late_steps,
                           "without_a_play": sum(g[7] == 0 for g in late) / len(late)} if late_steps else None,
        "late_leads_kept": int(sum(p["full_counts"].get("kept", 0) for p in payloads)),
        "late_leads_refused": int(sum(p["full_counts"].get("kept_refused", 0) for p in payloads)),
        "held_decisions": int(sum(p["full_counts"].get("held", 0) for p in payloads)),
        "full_elixir_wait_ratio": full_wait / full if full else None,
        "faults": int(sum(p["full_counts"].get("fault", 0) for p in payloads)),
        "fault_decks": fault_decks,
        "fault_cards": dict(sorted(fault_cards.items())),
        # How often the learner chose each card, so that a policy that forgets its cards shows before an exam.
        "card_plays": dict(sorted(card_plays.items())),
        "full_legal_decisions": int(full_legal),
        "gate_prob_full_legal_mean": full_legal_gate_sum / full_legal if full_legal else None,
        "mask_corrections": mask.get("projected", 0) + mask.get("closed_slot", 0),
        "mask_stats": mask,
        "timing": timing,
        "actor_load_seconds_max": max(actor_load) if actor_load else None,
        "actor_save_seconds_max": max(actor_save) if actor_save else None,
        "actor_rss_bytes_max": max(rss) if rss else None,
        "vram_allocated_max": max((v for v in allocated if v is not None), default=None),
        "vram_reserved_max": max((v for v in reserved if v is not None), default=None),
    }


def _drift_stop_reason(rounds: list[dict[str, float | None]], limits: list[float] | None) -> str | None:
    """Evaluate completed rounds of this run, including same-run resumed rounds."""
    if limits is None or len(rounds) < 20:
        return None

    def average(window, key):
        values = [row.get(key) for row in window]
        return None if any(value is None or not math.isfinite(value) for value in values) else mean(values)

    gate_low, gate_high, elixir_drop, kl_max = limits
    recent = rounds[-5:]
    gate = average(recent, "gate_prob_mean")
    if gate is not None and not gate_low <= gate <= gate_high:
        return f"gate_prob_mean five-round mean {gate:.6g} outside [{gate_low:.6g}, {gate_high:.6g}]"
    elixir = average(recent, "elixir_at_play_mean")
    baseline = average(rounds[15:20], "elixir_at_play_mean")
    if elixir is not None and baseline is not None and elixir < baseline - elixir_drop:
        return (f"elixir_at_play_mean five-round mean {elixir:.6g} fell more than {elixir_drop:.6g} "
                f"below baseline {baseline:.6g}")
    kl = average(recent, "reference_kl")
    if kl is not None and kl > kl_max:
        return f"reference_kl five-round mean {kl:.6g} exceeds {kl_max:.6g}"
    return None


def _snapshot_list(out: Path) -> list[Path]:
    return sorted(out.glob("snapshot-*.pt"), key=lambda p: int(p.stem.split("-")[1]))


def _prune_snapshots(out: Path) -> None:
    """Delete oldest snapshots beyond MAX_SNAPSHOTS; defer locked files."""
    removed_any = True
    while removed_any:
        removed_any = False
        snapshots = _snapshot_list(out)
        while len(snapshots) > MAX_SNAPSHOTS:
            victim = snapshots[0]
            try:
                victim.unlink()
            except FileNotFoundError:
                snapshots.pop(0)
                removed_any = True
                continue
            except OSError as exc:
                # Windows: an actor may still hold the file open. Leave it in
                # place and try again on the next iteration.
                print(f"[train] snapshot cleanup deferred ({victim.name}): {exc}",
                      file=sys.stderr, flush=True)
                return
            snapshots.pop(0)
            removed_any = True


class _PastSelves:
    """Rotate the served snapshot and track learner results by snapshot name."""

    def __init__(self, out: Path, rounds: int, seed: int, *, checkpoint_iteration: int | None = None):
        self.path = out / "past-selves.json"
        self.pending = self.path.with_suffix(".json.tmp")
        self.rounds, self.seed = rounds, seed
        state = {}
        if checkpoint_iteration is not None:
            try:
                state = json.loads(self.path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                pass
            try:
                staged = json.loads(self.pending.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                staged = {}
            # The checkpoint can land before the sidecar is published.
            if staged.get("iteration") == checkpoint_iteration:
                state = staged
                self.publish()
        self.current = state.get("current")
        self.previous = state.get("previous")
        self.rounds_elapsed = state.get("rounds_elapsed", 0)
        self.stats = state.get("stats", {})

    def summary(self, name: str | None = None) -> dict:
        name = self.current if name is None else name
        counts = self.stats.get(name, {})
        games = sum(counts.values())
        rate = (counts.get("win", 0) + .5 * counts.get("draw", 0) + 1) / (games + 2)
        return {"name": name, "games": round(games, 1), "win_rate": rate if name is not None else None}

    def _pick(self, snapshots: list[Path], iteration: int) -> Path:
        rng = random.Random(f"{self.seed}:{iteration}")
        if rng.random() < .1:
            return rng.choice(snapshots)
        weights = [(1 - self.summary(path.name)["win_rate"]) ** 2 for path in snapshots]
        return rng.choices(snapshots, weights=weights, k=1)[0]

    def select(self, snapshots: list[Path], iteration: int) -> Path | None:
        current = next((path for path in snapshots if path.name == self.current), None)
        if current is None or self.rounds_elapsed >= self.rounds:
            if not snapshots and self.current is None:
                return None
            current = self._pick(snapshots, iteration) if snapshots else None
            self.previous, self.current = self.current, current.name if current else None
            self.rounds_elapsed = 0
        return current

    def finish_round(self, opponent_results: dict) -> None:
        name = (self.previous if self.previous is not None and self.rounds_elapsed < PAST_SELF_CARRYOVER
                else self.current)
        results = opponent_results.get("snapshot")
        if name is not None and results:
            counts = self.stats.setdefault(name, {})
            for outcome in ("win", "loss", "draw"):
                counts[outcome] = counts.get(outcome, 0) + results.get(outcome, 0)
            games = sum(counts.values())
            if games > PAST_SELF_MEMORY:
                self.stats[name] = {outcome: n * PAST_SELF_MEMORY / games for outcome, n in counts.items()}
        if self.current is not None or self.previous is not None:
            self.rounds_elapsed += 1

    def stage(self, iteration: int) -> None:
        state = {"iteration": iteration, "current": self.current, "previous": self.previous,
                 "rounds_elapsed": self.rounds_elapsed, "stats": self.stats}
        self.pending.write_text(json.dumps(state), encoding="utf-8")

    def publish(self) -> None:
        for _ in range(20):  # Windows refuses for a moment while another program reads the file.
            try:
                os.replace(self.pending, self.path)
                return
            except PermissionError:
                time.sleep(.1)
        print("[train] past-selves.json is in use; the next round writes it again", file=sys.stderr, flush=True)


def _iteration_snapshots(out: Path, past_selves: _PastSelves | None, iteration: int) -> list[Path]:
    if past_selves is None:
        _prune_snapshots(out)
        return _snapshot_list(out)
    # An interrupted round can leave its snapshot ahead of the checkpoint.
    eligible = [path for path in _snapshot_list(out) if int(path.stem.split("-")[1]) < iteration]
    picked = past_selves.select(eligible, iteration)
    return [picked] if picked is not None else []


def run(settings: dict) -> int:
    out = Path(settings["out"])
    exploit = settings.get("exploit")
    if exploit:
        target = Path(exploit).resolve()
        outputs = ("latest.pt", "policy.pt", "current.pt")
        # Snapshot writes can also prune older snapshots in this directory.
        snapshot_output = (settings["snapshot_every"] and target.parent == out.resolve()
                           and target.match("snapshot-*.pt"))
        if snapshot_output or any(target == (out / name).resolve() for name in outputs):
            raise ValueError(f"--exploit must not be an output checkpoint of this run: {target}")
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "scratch"
    scratch.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if settings["actor_device"] == "cuda" and device.type != "cuda":
        print("[train] CUDA unavailable; falling back to CPU for the trainer", file=sys.stderr, flush=True)

    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            SERVER_VRAM_FRACTION if settings["actor_device"] == "server" else TRAINER_VRAM_FRACTION)

    bundle = load_catalog_bundle()
    pool = settings["pool"]
    net = load_firstlight_model(pool or settings["base"], bundle=bundle, device=device)
    critic = CRITICS[settings["critic"]]().to(device)
    policy_opt = _make_policy_optimizer(net, settings)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=settings["critic_lr"], eps=ADAM_EPS)

    start_iteration = settings["start_iteration"]
    policy_step = 0
    kl_coef = settings["kl_initial"] if settings["kl_target"] > 0 else None
    if exploit and not needs_reference(settings, True):
        kl_coef = None
    drift_limits = settings.get("drift_stop")
    drift_rounds = []
    checkpoint_iteration = None
    if drift_limits is not None:
        drift_out = str(out.resolve())
    if settings["resume"] and (out / "latest.pt").is_file():
        payload = load_training(out / "latest.pt", None if pool else net, critic, None if pool else policy_opt, critic_opt,
                                expected_base=settings["base"], expected_trainable=settings["trainable"])
        if payload["settings"].get("exploit") != exploit:
            raise ValueError("--exploit must match the checkpoint's frozen target (or be absent in both)")
        checkpoint_iteration = payload["iteration"]
        start_iteration = checkpoint_iteration + 1
        policy_step = int(payload.get("policy_step", 0))
        if kl_coef is not None and payload.get("kl_coef") is not None:
            kl_coef = payload["kl_coef"]
        if drift_limits is not None:
            drift_state = payload.get("drift_stop", {})
            if (drift_state.get("started") and drift_state.get("out") == drift_out
                    and drift_state.get("iteration") == payload["iteration"]):
                drift_rounds = drift_state["rounds"]
        for group in policy_opt.param_groups:
            group["eps"] = ADAM_EPS
            group["lr"] = policy_lr_at(settings["policy_lr"], policy_step)
            group["betas"] = (settings["adam_beta1"], group["betas"][1])
        for group in critic_opt.param_groups:
            group["eps"] = ADAM_EPS
            group["lr"] = settings["critic_lr"]
        torch.set_rng_state(payload["torch_rng"])
        print(f"[train] resumed from iteration {payload['iteration']} "
              f"(continuing at {start_iteration}, policy_step={policy_step})",
              file=sys.stderr, flush=True)
    past_rounds = settings.get("past_selves", 0)
    past_selves = (_PastSelves(out, past_rounds, settings["seed"], checkpoint_iteration=checkpoint_iteration)
                  if past_rounds else None)

    metrics_path = out / "metrics.jsonl"
    metrics_fh = metrics_path.open("a", encoding="utf-8")

    server = _policy_server(net, settings, bundle, device) if settings["actor_device"] == "server" else None
    actors = _spawn_actors(settings, scratch)
    current_path = out / "current.pt"
    interrupted = False
    iteration = start_iteration - 1

    def drift_checkpoint():
        if drift_limits is None:
            return {}
        return {"drift_stop": {"out": drift_out, "started": bool(drift_rounds),
                               "iteration": iteration, "rounds": drift_rounds}}

    try:
        _wait_ready(actors, READY_TIMEOUT)
        print(f"[train] {settings['actors']} actor(s) ready", file=sys.stderr, flush=True)
        for iteration in range(start_iteration, start_iteration + settings["iterations"]):
            iter_start = time.monotonic()
            stage = {}
            snapshots = [] if exploit else _iteration_snapshots(out, past_selves, iteration)
            record_policy = iteration >= settings["critic_warmup"] and not pool
            atomic_save(cpu_state(net), current_path)
            collect_start = time.monotonic()
            if server is not None:
                net.eval()
                server.start_iteration(settings["seed"] + 7_000_013 * iteration, [str(p) for p in snapshots])
            for a in actors:
                a.conn.send((iteration, str(current_path),
                             [str(p) for p in snapshots], record_policy))
            received = (_recv_results(actors, COLLECT_TIMEOUT) if server is None
                        else server.serve(actors, COLLECT_TIMEOUT))
            if server is not None and device.type == "cuda":
                torch.cuda.empty_cache()
            wall_seconds = time.monotonic() - collect_start
            stage["collect"] = wall_seconds

            started = time.monotonic()
            payloads = []
            for a in actors:
                artifact, load_s, save_s = received[a.idx]
                payload = torch.load(artifact, map_location="cpu", weights_only=False)
                payload["_actor_load_seconds"] = load_s
                payload["_actor_save_seconds"] = save_s
                payloads.append(payload)
            stage["load_payloads"] = time.monotonic() - started

            started = time.monotonic()
            agg = _aggregate_payloads(payloads)
            streams = []
            for p in payloads:
                streams.extend(p["streams"])
            if settings.get("late_reference") and needs_reference(settings, record_policy):
                reference_started = time.monotonic()
                server.add_reference(streams)
                stage["reference"] = time.monotonic() - reference_started
                started += stage["reference"]

            (segments, critic_x, critic_y, values, adv_mean, adv_std,
             adv_clip_fraction, adv_norm_std, gate_prob, entropy_mean) = (
                _compute_values_gae(streams, critic, device, settings))
            stage["gae"] = time.monotonic() - started
            if pool:
                started = time.monotonic()
                (out / "pool").mkdir(exist_ok=True)
                atomic_save(round_record(streams, server.recorder.take())
                            | {"policy": pool, "deck": server.recorder.deck.tolist(), "iteration": iteration},
                            out / "pool" / f"round-{iteration}.pt")
                stage["pool"] = time.monotonic() - started

            started = time.monotonic()
            critic_loss = _train_critic(critic, critic_opt, critic_x, critic_y, settings, device)
            stage["critic"] = time.monotonic() - started

            policy = {}
            ratio_warning = False
            if record_policy:
                started = time.monotonic()
                policy = _train_policy(net, policy_opt, segments, settings, device, iteration,
                                       policy_step=policy_step, kl_coef=kl_coef)
                policy_step = policy["policy_step"]
                if kl_coef is not None:
                    kl_coef = adapt_kl(kl_coef, policy["reference_kl"], settings)
                if device.type == "cuda":
                    # The update's cached memory is idle during collection; actors need it.
                    torch.cuda.empty_cache()
                stage["policy"] = time.monotonic() - started
                if policy["ratio_mean"] is not None and policy["ratio_mean"] > 0.02:
                    ratio_warning = True
                    print(f"[train] WARNING iteration {iteration}: mean |ratio-1| = "
                          f"{policy['ratio_mean']:.4f} exceeds 0.02 (bf16 batch-size error?)",
                          file=sys.stderr, flush=True)

            drift_reason = None
            if drift_limits is not None:
                drift_rounds.append({
                    "gate_prob_mean": gate_prob,
                    "elixir_at_play_mean": agg["elixir_at_play_mean"],
                    "reference_kl": policy.get("reference_kl"),
                })
                drift_reason = _drift_stop_reason(drift_rounds, drift_limits)

            snapshot_due = not pool and settings["snapshot_every"] and (iteration + 1) % settings["snapshot_every"] == 0
            if past_selves is not None:
                started = time.monotonic()
                if snapshot_due:
                    atomic_save({"model_state_dict": cpu_state(net)}, out / f"snapshot-{iteration}.pt")
                stage["snapshot"] = time.monotonic() - started

            started = time.monotonic()
            if past_selves is not None:
                past_selves.finish_round(agg["opponent_results"])
                past_selves.stage(iteration)
            if pool:
                save_critic(out / "latest.pt", critic, critic_opt, iteration, **drift_checkpoint())
                if drift_reason is not None:
                    # Export the fixed policy actually played; the resumable PPO
                    # policy and optimizer in latest.pt remain untouched.
                    export_policy(net, out / "policy.pt")
            else:
                save_training(out / "latest.pt", net, critic, policy_opt, critic_opt,
                              iteration, settings, export=out / "policy.pt", policy_step=policy_step,
                              kl_coef=kl_coef, **drift_checkpoint())
            if past_selves is not None:
                past_selves.publish()
            stage["save"] = time.monotonic() - started

            if past_selves is None:
                started = time.monotonic()
                if snapshot_due:
                    atomic_save({"model_state_dict": cpu_state(net)}, out / f"snapshot-{iteration}.pt")
                    _prune_snapshots(out)
                stage["snapshot"] = time.monotonic() - started
            stage["total"] = time.monotonic() - iter_start

            post = policy.get("post_update", {})
            metric = {
                "iteration": iteration,
                "record_policy": record_policy,
                "decisions": agg["decisions"],
                "wall_seconds": wall_seconds,
                "decisions_per_second": agg["decisions"] / wall_seconds if wall_seconds else None,
                "critic_loss": critic_loss,
                "policy_loss": policy.get("policy_loss"),
                "approx_kl": policy.get("approx_kl"),
                "post_update_kl": post.get("approx_kl"),
                "post_update_reference_kl": post.get("reference_kl"),
                "post_update_ratio_mean": post.get("ratio_mean"),
                "post_update_ratio_max": post.get("ratio_max"),
                "post_update_valid_decisions": post.get("valid_decisions"),
                "post_update_segments": post.get("segments"),
                "reference_kl": policy.get("reference_kl"),
                "kl_coef": policy.get("kl_coef"),
                "kl_stop_threshold": KL_STOP_MULTIPLIER * settings["target_kl"],
                "kl_trigger_approx_kl": policy.get("kl_trigger_approx_kl"),
                "entropy_loss": policy.get("entropy"),
                "epochs_run": policy.get("epochs_run"),
                "minibatches_run": policy.get("minibatches_run"),
                "skipped_empty_minibatches": policy.get("skipped_empty_minibatches"),
                "stopped_early": policy.get("stopped_early"),
                "policy_step": policy_step,
                "ratio_max": policy.get("ratio_max"),
                "ratio_mean": policy.get("ratio_mean"),
                "ratio_warning": ratio_warning,
                "gate_prob_mean": gate_prob,
                "gate_prob_full_legal_mean": agg["gate_prob_full_legal_mean"],
                "full_legal_decisions": agg["full_legal_decisions"],
                "entropy_mean": entropy_mean,
                "explained_variance": explained_variance(critic_y, values),
                "advantage_mean": adv_mean,
                "advantage_std": adv_std,
                "advantage_clipped_fraction": adv_clip_fraction,
                "advantage_normalized_std": adv_norm_std,
                "wins": agg["wins"],
                "losses": agg["losses"],
                "draws": agg["draws"],
                "games": agg["games"],
                "faults": agg["faults"],
                "fault_decks": agg["fault_decks"],
                "fault_cards": agg["fault_cards"],
                "card_plays": agg["card_plays"],
                "opponent_results": agg["opponent_results"],
                "plays_per_game": agg["plays_per_game"],
                "elixir_at_play_mean": agg["elixir_at_play_mean"],
                "drift_stop": drift_reason,
                "opponent_plays_per_game": agg["opponent_plays_per_game"],
                "opponent_fewest_plays": agg["opponent_fewest_plays"],
                "full_elixir_wait_by_start": agg["full_elixir_wait_by_start"],
                "late_lead_play": agg["late_lead_play"],
                "late_leads_kept": agg["late_leads_kept"],
                "late_leads_refused": agg["late_leads_refused"],
                "held_decisions": agg["held_decisions"],
                "full_elixir_wait_ratio": agg["full_elixir_wait_ratio"],
                "mask_corrections": agg["mask_corrections"],
                "mask_stats": agg["mask_stats"],
                "timing": agg["timing"],
                "server": None if server is None else
                {"rows": server.rows, "batches": server.batches, "busy_seconds": server.busy},
                "stage_seconds": stage,
                "actor_load_seconds_max": agg["actor_load_seconds_max"],
                "actor_save_seconds_max": agg["actor_save_seconds_max"],
                "main_rss_bytes": process_rss(),
                "actor_rss_bytes_max": agg["actor_rss_bytes_max"],
                "vram_allocated_max": agg["vram_allocated_max"],
                "vram_reserved_max": agg["vram_reserved_max"],
            }
            if past_selves is not None:
                metric["past_self"] = past_selves.summary()
            metrics_fh.write(json.dumps(metric, allow_nan=False) + "\n")
            metrics_fh.flush()

            print(f"[train] iteration {iteration}: {agg['decisions']} decisions, "
                  f"{agg['decisions'] / wall_seconds:.1f} dec/s, "
                  f"critic_loss={critic_loss:.4f}"
                   + (f", approx_kl={policy.get('approx_kl')}, post_update_kl="
                      f"{post.get('approx_kl')}" if record_policy else ""),
                  file=sys.stderr, flush=True)
            if drift_reason is not None:
                print(f"[train] drift stop: {drift_reason}", file=sys.stderr, flush=True)
                return 3
    except KeyboardInterrupt:
        interrupted = True
        message = ("keeping the latest round checkpoint" if past_selves is not None
                   else "saving checkpoint before exit")
        print(f"[train] interrupted; {message}", file=sys.stderr, flush=True)
        try:
            if not pool and past_selves is None:
                save_training(out / "latest.pt", net, critic, policy_opt, critic_opt,
                              iteration, settings, export=out / "policy.pt", policy_step=policy_step,
                              kl_coef=kl_coef, **drift_checkpoint())
        except Exception as exc:  # noqa: BLE001
            print(f"[train] checkpoint on interrupt failed: {exc}", file=sys.stderr, flush=True)
    finally:
        _shutdown(actors)
        metrics_fh.close()
    if interrupted:
        return 130
    return 0


def main(argv: list[str] | None = None) -> int:
    full_speed()
    parser = _parser()
    args = parser.parse_args(argv)
    if args.exploit:
        if not args.account_deck or args.actor_device != "server":
            parser.error("--exploit needs --account-deck and --actor-device server")
        if not args.exploit.is_file():
            parser.error("--exploit POLICY must be a local file")
        for option in ("pool", "guest", "past_selves", "late_lead", "late_hold", "late_reference", "opponent_styles"):
            if getattr(args, option):
                parser.error(f"--exploit is incompatible with --{option.replace('_', '-')}")
    if args.past_selves:
        if args.past_selves < 10:
            parser.error("--past-selves ROUNDS must be at least 10 (or 0 to disable)")
        if args.actor_device != "server":
            parser.error("--past-selves needs --actor-device server")
    if args.drift_stop is not None:
        low, high, drop, kl_max = args.drift_stop
        if not all(map(math.isfinite, args.drift_stop)) or not (low < high and drop > 0 and kl_max > 0):
            parser.error("--drift-stop needs four finite numbers with GATE_LOW < GATE_HIGH, ELIXIR_DROP > 0 and KL_MAX > 0")
    if not args.base.is_file():
        parser.error(f"--base must be a local file: {args.base}")
    if args.anchor_lead_tower_up and not (args.anchor or args.exploit):
        parser.error("--anchor-lead-tower-up needs --anchor")
    if args.anchor and (not args.anchor.is_file() or args.actor_device != "server"):
        parser.error("--anchor must be a local file and needs --actor-device server")
    if args.guest:
        policy, share = args.guest
        try:
            share = float(share)
        except ValueError:
            parser.error("--guest needs a numeric SHARE")
        if not 0 < share < 1:
            parser.error("--guest needs a SHARE strictly between 0 and 1")
        if not Path(policy).is_file():
            parser.error("--guest POLICY must be a local file")
        if not args.account_deck or args.focus_deck == "account" or args.actor_device != "server" or args.pool:
            parser.error("--guest needs --account-deck, a non-account --focus-deck and --actor-device server, without --pool")
    if args.pool and not (args.pool.is_file() and args.resume and args.account_deck and args.actor_device == "server"
                          and args.out and (args.out / "latest.pt").is_file()):
        parser.error("--pool needs a local file, --resume with a checkpoint, --account-deck and --actor-device server")
    if (args.explore or args.opponent_styles) and args.actor_device != "server":
        parser.error("--explore and --opponent-styles need --actor-device server")
    if args.late_lead:
        share, rush = args.late_lead
        if not (0 < share <= .5 and 0 <= rush <= 1):
            parser.error("--late-lead needs a SHARE above 0 and at most 0.5, and a RUSH between 0 and 1")
        if rush and args.actor_device != "server":
            parser.error("--late-lead with a RUSH share needs --actor-device server")
    if args.late_reference and (args.actor_device != "server" or args.late_lead or args.pool):
        parser.error("--late-reference needs --actor-device server, without --late-lead and --pool")
    if args.late_hold:
        share, shortest, longest = args.late_hold
        if not (0 < share <= 1 and 0 < shortest <= longest <= 35):
            parser.error("--late-hold needs a SHARE above 0 and at most 1, and 0 < SHORTEST <= LONGEST <= 35")
    if {SCRIPTED, PAST} & parse_mix(args.opponent_styles).keys():
        parser.error("scripted and past opponents have their own weights in --league")
    if args.explore and min(args.explore) < 1:
        parser.error("--explore values must be at least 1")
    if args.replay_chunk < 1:
        parser.error("--replay-chunk must be positive")
    if not 0 <= args.adam_beta1 < 1:
        parser.error("--adam-beta1 must be in [0, 1)")
    if args.actors < 1 or args.envs < 1 or args.iterations < 0:
        parser.error("--actors, --envs must be positive and --iterations nonnegative")
    if args.epochs < 1 or args.minibatch_sequences < 1 or args.sequence_length < 1:
        parser.error("--epochs, --minibatch-sequences, --sequence-length must be positive")
    if len(args.deck_mix) != 3 or any(value < 0 for value in args.deck_mix) or sum(args.deck_mix) <= 0:
        parser.error("--deck-mix must be three nonnegative weights with a positive sum")
    conditions = Conditions.from_args(parser, args)
    if args.focus_deck != "account" and not args.account_deck:
        parser.error("--focus-deck needs --account-deck")
    if conditions.live_decks and not args.exploit and not FOCUS_DECKS[args.focus_deck].low_arena:
        parser.error("--live-decks needs a deck of the low arenas")
    if args.account_deck and not conditions.live_levels:
        parser.error("--account-deck needs --live-levels")
    if args.actor_device not in ("cpu", "server") and not torch.cuda.is_available():
        print("[train] warning: --actor-device cuda but no CUDA device; actors will fail",
              file=sys.stderr, flush=True)
    if args.out is None:
        args.out = ROOT / "runs" / "crforge" / time.strftime("%Y-%m-%d_%H%M%S")
    missing = engine_unavailable_reason()
    if missing is not None:
        print(f"[train] engine unavailable: {missing}", file=sys.stderr, flush=True)
        return 2
    settings = _build_settings(args)
    if args.account_deck:
        kind, at_our_levels = "training", FOCUS_DECKS[args.focus_deck].share
        if args.exploit:
            kind = "training (deck and level comparison from the frozen target's side)"
            conditions, at_our_levels = replace(conditions, live_levels=1.), 1.
        live_check.require(kind, args.focus_deck, live_check.settings_of(
            noise=args.vision_noise and (args.live_noise or "default"), conditions=conditions, full_view=args.full_view,
            see_levels=args.see_levels, focus=args.focus_deck,
            at_our_levels=at_our_levels, guest=settings["guest"]), args.differs, args.out / "live-check.json")
    try:
        return run(settings)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
