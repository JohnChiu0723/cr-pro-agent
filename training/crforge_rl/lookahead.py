"""Collect full-information counterfactuals from local crforge self-play.

Shard axes are [option, repeat, mark, feature] where applicable. Decision 1
executes the fork-point commands; an end_step of -1 means no ending was seen.
Use option_mask before policy training and valid before comparing outcomes.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import copy, deepcopy
from dataclasses import asdict, fields
import math
import multiprocessing as mp
from pathlib import Path
import random
import signal
import sys
from time import perf_counter
import traceback
from types import SimpleNamespace
from typing import get_type_hints

import numpy as np
import torch

from cr_agent.policy.firstlight_v4.tensors import RecurrentPolicyStateV4, UniversalSemanticBatchV4
from cr_agent.state.tables import load_catalog
from .decks import sample_matchup
from .duel import DECISION_TICKS, INSTALL, ROOT, TABLES, DeckRowCache, _engine_module
from .live_conditions import Conditions, LevelSampler, busy, give
from .ppo_core import Critic, atomic_save, first_distribution
from .rollout import CleanFeatures, Match, _commands, _infer, autocast, training_seed
from .sim_policy import BatchedFirstLight, MaskStats, WAIT, encode_play, project_play
from .sim_state import convert_observation
from .styles import PAST, SCRIPTED, SELF, draw, parse_mix, restyle
from .versions import VersionRouter, load_versions


JVM_ARGS = ("-Xmx1500m", "-XX:ActiveProcessorCount=2")
NO_SHAPING = {"crown_shaping": 0., "hp_shaping": 0.}
NO_NOISE = {"vision_noise": False}
# Area spells worth aiming at a group, with their radius in tiles. The base policy
# picks an affordable Fireball about 1% of the time (even odds would be 26%), so
# sampling from it alone almost never shows what a well-aimed one is worth.
AIMED_SPELLS = {"fireball": 2.5, "arrows": 3.5, "zap": 2.5, "giant_snowball": 2.5, "poison": 3.5,
                "lightning": 3.5, "rocket": 2., "earthquake": 3.5, "freeze": 3., "tornado": 5.,
                "vines": 2.5, "void": 2.5}
MIN_SPELL_HITS = 2
STATES, ROWS, BRANCH_ROWS, ENCODE, INFER, SIM, VRAM, PEAK = range(8)


def _obs_dict(record):
    return record if torch.is_tensor(record) else {
        f.name: _obs_dict(getattr(record, f.name)) for f in fields(record)
    }


def restore_obs(data):
    """Restore a shard observation as a FirstLight tensor record."""
    def restore(cls, value):
        if not isinstance(value, dict):
            return value
        return cls(**{name: restore(t, value[name]) for name, t in get_type_hints(cls).items()})

    return restore(UniversalSemanticBatchV4, data)


def _clone_seat(memory, seat_state):
    adapter = copy(memory.adapter)
    for attr in ("previous", "_tower_hurt", "_tower_down", "_tower_ratios", "_own_row"):
        if hasattr(adapter, attr):
            setattr(adapter, attr, copy(getattr(adapter, attr)))
    # The templates themselves are read-only (encode clones every tensor).
    if hasattr(adapter, "_group_templates"):
        adapter._group_templates = adapter._group_templates.copy()
    cloned = copy(memory)
    cloned.adapter = adapter
    cloned.recurrent = RecurrentPolicyStateV4(memory.recurrent.hidden.clone(), memory.recurrent.cell.clone())
    return cloned, deepcopy(seat_state)


def _fork(vector, source, targets, seeds=None):
    arrays = (source.observations, source.masks, source.fields, source.actions)
    before = [a.copy() for a in arrays]
    vector.fork_from(source, 0, seat=-1, targets=targets, seeds=seeds)
    if any(not np.array_equal(a, b) for a, b in zip(arrays, before, strict=True)):
        raise RuntimeError("crforge fork mutated its source")


def _features(resolver, vector, index, seat, info):
    view = SimpleNamespace(
        schema=vector.schema, max_elixir=vector.max_elixir,
        fields=vector.fields[index:index + 1], observations=vector.observations[index:index + 1],
    )
    return resolver(view, seat, info, NO_SHAPING)[0]


def _terminal(vector, index, info):
    done = bool(vector.dones[index])
    # If reporting a fault itself failed, crforge still sets done and records
    # the fault separately, but the exported info may be stale.
    broken = bool(info["fault"] or info["truncated"] or (done and vector.fault(index) is not None))
    return broken or done, not broken


def _result(schema, info, seat):
    winner = info["winner"]
    if winner == schema.winner_draw:
        return 0.
    if winner not in (0, 1):
        raise RuntimeError(f"unrecognized terminal result {info}")
    return 1. if winner == seat else -1.


def _proposal_weights(logp, temperature):
    return (logp / temperature).masked_fill(logp <= torch.finfo(logp.dtype).min / 2, -torch.inf).softmax(-1)


def _aimed_spells(obs, vocab_of, limit):
    """Up to limit (candidate, cell) pairs that cover the most visible enemies.

    A random cell among the best ones keeps the aim from being a fixed offset.
    """
    height, width = obs.explicit_spatial_planes.shape[-2:]
    enemies = obs.explicit_spatial_planes[0, 7:10].float().sum(0)  # ground, air, building counts
    where = enemies.nonzero()
    if limit < 1 or not len(where):
        return []
    counts = enemies[where[:, 0], where[:, 1]]
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    distance = (y[..., None] - where[:, 0]) ** 2 + (x[..., None] - where[:, 1]) ** 2
    radii = {vocab_of(name): radius for name, radius in AIMED_SPELLS.items()}
    found = []
    candidates = obs.candidates
    for c in candidates.mask[0].nonzero(as_tuple=True)[0].tolist():
        radius = radii.get(int(candidates.effective_card_vocab_id[0, c]))
        if radius is None or int(candidates.effective_card_vocab_id[0, c]) < 2:
            continue
        hits = ((distance <= radius ** 2) * counts).sum(-1)
        hits = hits.masked_fill(~candidates.placement[0, c].bool(), -1.).flatten()
        top = hits.max()
        if top >= MIN_SPELL_HITS:
            cells = (hits == top).nonzero(as_tuple=True)[0]
            found.append((float(top), c, int(cells[torch.randint(len(cells), ())])))
    found.sort(reverse=True)
    return [(c, cell) for _, c, cell in found[:limit]]


def _options(net, device, args, match, obs, initial, strategy, strategy_logp, wait_logp):
    seat, size = match.seat, args.options
    executed = [int(match.vector.actions[0, seat]), WAIT]
    actions = [strategy.tolist(), [0, 0, 0]]
    scores = [float(strategy_logp), float(wait_logp)]
    if size > 2:
        batch, state = obs.to(device), initial.to(device)
        forced = strategy[None].to(device)
        temp = args.proposal_temperature
        with autocast(device, True):
            context = net(batch, state, validate=False)
            policy = first_distribution(net, batch, context, action=forced)
            candidates = torch.multinomial(_proposal_weights(policy.candidate[0], temp),
                                           8 * size, replacement=True)
            aimed = _aimed_spells(obs, match.memory[seat].adapter.vocab_of, min(args.aimed_spells, size - 2))
            if aimed:
                aimed = torch.tensor(aimed, device=device)
                candidates = torch.cat((aimed[:, 0], candidates))
            chosen, inverse = candidates.unique(return_inverse=True)
            rows = torch.zeros_like(chosen)
            commands = torch.stack((torch.ones_like(chosen), chosen, rows), 1)
            cond = first_distribution(net, batch.index_select(rows), context.index_select(rows), action=commands)
            location = cond.location.index_select(0, inverse)
            cells = torch.multinomial(_proposal_weights(location, temp), 1).squeeze(1)
            cells[:len(aimed)] = aimed[:, 1] if len(aimed) else cells[:0]
            grid = cond.grid[inverse]
            logp = policy.gate[0, 1] + policy.candidate[0, candidates] + torch.where(
                grid, location.gather(1, cells[:, None]).squeeze(1), 0.,
            )
        stats = MaskStats()
        proposals = torch.stack((candidates, cells, grid), 1).cpu().tolist()
        for (c, cell, is_grid), score in zip(proposals, logp.cpu().tolist(), strict=True):
            slot = int(obs.candidates.native_hand_slot[0, c])
            x, y = (cell % 18, cell // 18) if is_grid else (9, 12)
            command = project_play(encode_play(slot, x, y), match.vector.masks[0, seat], stats)
            if command not in executed:
                actions.append([1, c, cell])
                executed.append(command)
                scores.append(score)
                if len(actions) == size:
                    break
    missing = size - len(actions)
    return {
        "action": torch.tensor(actions + [[-1, -1, -1]] * missing),
        "executed": torch.tensor(executed + [-1] * missing),
        "option_mask": torch.arange(size) < len(actions),
        "log_prob": torch.tensor(scores + [math.nan] * missing),
    }


def _remember(adapter, candidates, candidate, action):
    if action == WAIT:
        adapter.remember_wait()
    else:
        adapter.remember_action(int(candidates.visible_card_vocab_id[0, candidate]),
                                int(candidates.effective_form[0, candidate]), (action - 1) % (18 * 32))


class Collector:
    def __init__(self, args, wrapper, names, resolver, stats, stop, deadline, bot=None):
        self.bot = bot
        self.args, self.net, self.device = args, wrapper.net, wrapper.device
        self.names, self.resolver, self.stats = names, resolver, stats
        self.stop, self.deadline = stop, deadline
        self.mask_stats = MaskStats()

    def stopping(self):
        return self.stop.is_set() or perf_counter() >= self.deadline

    def infer(self, rows, *, branch=False):
        start = perf_counter()
        router = self.net.play_adapter if isinstance(self.net.play_adapter, VersionRouter) else None
        if router is not None:
            router.route([0 if side == match.seat else match.version for match, side, _ in rows])
        step = _infer(self.net, self.device, rows, bf16=True)
        if router is not None:
            router.route()  # Other callers only ever ask for the current version.
        styles = [SELF if side == match.seat else match.style for match, side, _ in rows]
        if any(style != SELF for style in styles):
            step = restyle(step, torch.cat([obs.match_scalars for _, _, obs in rows]), styles)
        valid, _ = _commands(rows, step, self.mask_stats)
        self.stats[INFER] += perf_counter() - start
        self.stats[ROWS] += len(rows)
        if branch:
            self.stats[BRANCH_ROWS] += len(rows)
        if self.device.type == "cuda":
            self.stats[VRAM] = torch.cuda.memory_reserved(self.device)
            self.stats[PEAK] = torch.cuda.max_memory_reserved(self.device)
        return step, valid

    def play_script(self, match, side):
        view = match.vector
        action = int(self.bot(view.observations[0, side], view.masks[0, side], match.rng))
        view.actions[0, side] = action if view.masks[0, side, action] else WAIT

    def run_branches(self, vector, pending):
        args, active = self.args, []
        vector.actions.fill(WAIT)
        for match, obs, record in pending:
            shape = (args.options, args.repeats)
            record.update(
                result=torch.full(shape, math.nan), end_step=torch.full(shape, -1),
                valid=record["option_mask"][:, None].expand(shape).clone(),
                mark_features=torch.full((*shape, len(args.marks), Critic.input_dim), math.nan),
            )
            options = record["option_mask"].nonzero(as_tuple=True)[0].tolist()
            targets = list(range(len(active), len(active) + len(options) * args.repeats))
            _fork(vector, match.vector, targets, record["seeds"].tolist() * len(options))
            for option in options:
                command = int(record["executed"][option])
                candidate = int(record["action"][option, 1])
                for repeat in range(args.repeats):
                    index = len(active)
                    view = SimpleNamespace(
                        schema=vector.schema, observations=vector.observations[index:index + 1],
                        masks=vector.masks[index:index + 1], actions=vector.actions[index:index + 1],
                    )
                    copies = [_clone_seat(m, s) for m, s in zip(match.memory, match.seat_state, strict=True)]
                    memory, states = map(list, zip(*copies, strict=True))
                    _remember(memory[match.seat].adapter, obs.candidates, candidate, command)
                    vector.actions[index] = match.vector.actions[0]
                    vector.actions[index, match.seat] = command
                    # The same hands for every option, so options differ only in what they play.
                    hands = match.reactions and [hand.fork(f"{int(record['seeds'][repeat])}-{side}")
                                                 for side, hand in enumerate(match.reactions)]
                    give(view, hands)
                    active.append((index, match.seat, record, option, repeat,
                                   SimpleNamespace(
                                       vector=view, memory=memory, seat_state=states,
                                       seat=match.seat, style=match.style, version=match.version,
                                       reactions=hands,
                                       # Same continuation luck for every option.
                                       rng=np.random.default_rng(int(record["seeds"][repeat])))))

        mark_indices = {t: i for i, t in enumerate(args.marks)}
        for decision in range(1, args.horizon + 1):
            if self.stopping():
                return False
            if decision > 1:
                start = perf_counter()
                rows = []
                for _, _, _, _, _, branch in active:
                    for side, memory in enumerate(branch.memory):
                        if busy(branch.reactions, side):
                            continue
                        if side != branch.seat and branch.style == SCRIPTED:
                            self.play_script(branch, side)
                            continue
                        state = convert_observation(branch.vector.observations[0, side], vector.schema,
                                                    self.names, branch.seat_state[side])
                        memory.adapter.note_time(state)
                        rows.append((branch, side, memory.adapter.encode(state)[0]))
                self.stats[ENCODE] += perf_counter() - start
                if rows:
                    self.infer(rows, branch=True)
                for _, _, _, _, _, branch in active:
                    give(branch.vector, branch.reactions)
            start = perf_counter()
            vector.step()
            vector.actions.fill(WAIT)  # includes terminated/unallocated slots
            remaining = []
            mark = mark_indices.get(decision)
            for entry in active:
                index, seat, record, option, repeat, _ = entry
                # Ladder sets dones for all faults and truncations.
                if mark is None and not vector.dones[index]:
                    remaining.append(entry)
                    continue
                info = vector.info(index)
                ended, valid = _terminal(vector, index, info)
                if mark is not None and valid:
                    record["mark_features"][option, repeat, mark] = _features(
                        self.resolver, vector, index, seat, info,
                    )
                if ended:
                    record["end_step"][option, repeat] = decision
                    record["valid"][option, repeat] = valid
                    if valid:
                        record["result"][option, repeat] = _result(vector.schema, info, seat)
                else:
                    remaining.append(entry)
            self.stats[SIM] += perf_counter() - start
            active = remaining
            if not active:
                break
        return True


def _decks(match):
    decks = [list(match.own_deck), list(match.other_deck)]
    return decks if match.seat == 0 else decks[::-1]


def _base_game(match, info=None):
    ended, valid = _terminal(match.vector, 0, info) if info is not None else (False, True)
    result = [_result(match.vector.schema, info, s) if ended and valid else math.nan for s in (0, 1)]
    return {
        "game_id": match.game_id, "seed": match.game_seed, "decks": _decks(match),
        "features": torch.stack(match.history, dim=1), "result": torch.tensor(result),
        "end_step": match.decisions if ended else -1, "valid": ended and valid,
        "opponent_style": match.style, "seat": match.seat, "levels": match.levels,
    }


def _advance_base(match, collector, games):
    vector = match.vector
    start = perf_counter()
    if match.decisions % 8 == 0:
        info = vector.info(0)
        match.history.append(torch.stack([collector.resolver(vector, side, info, NO_SHAPING)[0]
                                          for side in (0, 1)]))
    give(vector, match.reactions)
    vector.step()
    match.decisions += 1
    info = vector.info(0)
    match.done, _ = _terminal(vector, 0, info)
    if match.done:
        games.append(_base_game(match, info))
    collector.stats[SIM] += perf_counter() - start


def _collect_worker(args, worker, quota, stop, deadline, stats, stack):
    engine = _engine_module()
    config = engine.LadderConfig(decision_ticks=DECISION_TICKS, level=11, tower_level=11)
    catalog = load_catalog(str(ROOT / "configs/cards.yaml"))
    past = args.past_weights if args.opponent_mix.get(PAST) else []
    wrapper = (load_versions([args.weights, *past], catalog, args.device) if past
               else BatchedFirstLight.load(args.weights, catalog, args.device, temperature=1.))
    with autocast(wrapper.device, True):
        wrapper.net.refresh_rollout_static_memory()

    def vector(count, threads):
        return stack.enter_context(engine.VectorBattle(
            count, threads, install=INSTALL, tables=TABLES, config=config, fields=True, jvm_args=JVM_ARGS,
        ))

    base = [vector(1, 1) for _ in range(args.envs)]
    deck_cache = DeckRowCache(base[0])
    matches = [Match(v, None, wrapper, deck_cache) for v in base]
    branches = vector(args.branch_batch * args.options * args.repeats, 2) if args.branch_prob else None
    bot = engine.ScriptedBot().bind(base[0]) if args.opponent_mix.get(SCRIPTED) else None
    collector = Collector(args, wrapper, deck_cache.names, CleanFeatures(base[0]), stats, stop, deadline, bot)
    sampler = LevelSampler(TABLES) if args.conditions.live_levels else None
    rng = random.Random(args.seed + 1_000_003 * worker)
    style_rng = random.Random(f"style-{args.seed}-{worker}")
    cards, states, games, pending = Counter(), [], [], []
    paused = set()
    game_number = shard = 0
    branch_ready = False

    def flush(count, *, final=False):
        nonlocal shard
        if count or (games and (final or branches is None)):
            atomic_save({"version": 1, "marks": args.marks, "horizon": args.horizon,
                         "conditions": asdict(args.conditions), "states": states[:count], "base_games": games},
                        args.out / f"worker-{worker}-{shard:05d}.pt")
            del states[:count]
            games.clear()
            shard += 1

    while stats[STATES] < quota and not collector.stopping():
        start = perf_counter()
        rows, ready = [], []
        for match in matches:
            if match in paused:
                continue
            if match.done:
                decks = sample_matchup(rng, args.deck_mix, cards)
                cards.update(decks[0])
                cards.update(decks[1])
                game_id = worker + args.workers * game_number
                game_number += 1
                seat, seed = rng.randrange(2), training_seed(args.seed, game_id)
                rows_by_seat = [deck_cache(deck) for deck in (decks if seat == 0 else decks[::-1])]
                match.reset("current", None, seat, seed, *decks, NO_NOISE,
                            levels=args.conditions.levels(sampler, seed, *rows_by_seat),
                            reactions=args.conditions.reactions(seed))
                match.game_id, match.decisions, match.history = game_id, 0, []
                match.style = draw(style_rng, args.opponent_mix)
                match.version = style_rng.randint(1, len(past)) if match.style == PAST else 0
                match.warmup = rng.randrange(601) if match.game_index == 1 else 0
            ready.append(match)
            for side in (0, 1):
                if busy(match.reactions, side):
                    match.vector.actions[0, side] = WAIT
                else:
                    rows.append((match, side, match.encode(side, collector.names)))
        initial = [m.memory[m.seat].recurrent for m in ready]
        stats[ENCODE] += perf_counter() - start
        row_of = {(id(match), side): i for i, (match, side, _) in enumerate(rows)}
        if rows:
            step, valid = collector.infer(rows)
        for match in ready:
            if match.style == SCRIPTED and not busy(match.reactions, 1 - match.seat):
                collector.play_script(match, 1 - match.seat)
        for j, match in enumerate(ready):
            side = match.seat
            row = row_of.get((id(match), side))
            can_branch = (branches is not None and len(pending) < args.branch_batch
                          and stats[STATES] + len(pending) < quota
                          and match.decisions >= match.warmup and row is not None and valid[row]
                          and match.vector.actions[0, side] != WAIT and rng.random() < args.branch_prob)
            if not can_branch:
                _advance_base(match, collector, games)
                continue
            obs = rows[row][2]
            strategy = step.action[row].cpu()
            record = _options(collector.net, wrapper.device, args, match, obs, initial[j], strategy,
                              step.log_prob[row], step.gate[row, 0])
            v = match.vector
            record.update(
                obs=_obs_dict(obs), initial={"hidden": initial[j].hidden.cpu().clone(),
                                            "cell": initial[j].cell.cpu().clone()},
                strategy_action=strategy.clone(), source_actions=torch.tensor(v.actions[0].tolist()),
                features=collector.resolver(v, side, v.info(0), NO_SHAPING)[0],
                time_ms=int(v.schema.field(v.observations[0, side], "time_ms")),
                game_id=match.game_id, decision=match.decisions, seat=side, decks=_decks(match),
                opponent_style=match.style, levels=match.levels,
                seeds=torch.tensor(rng.sample(range(2**31), args.repeats)),
            )
            pending.append((match, obs, record))
            paused.add(match)
        if branches is None and len(games) >= args.shard_states:
            flush(0)
        if pending and (len(pending) >= min(args.branch_batch, len(matches))
                        or stats[STATES] + len(pending) == quota):
            if not branch_ready:
                # The engine steps all slots, even padding. Give any slot that
                # won't receive a fork a valid initial battle.
                used = sum(int(record["option_mask"].sum()) for _, _, record in pending) * args.repeats
                if used < branches.count:
                    deck = deck_cache(pending[0][0].own_deck)
                    branches.reset(list(range(branches.count)), deck, deck)
                branch_ready = True
            finished = collector.run_branches(branches, pending)
            count = 0
            for match, _, record in pending:
                # A deadline can interrupt one state without invalidating
                # another state whose continuations already all ended.
                if finished or (record["end_step"][record["option_mask"]] >= 0).all():
                    _advance_base(match, collector, games)
                    states.append(record)
                    count += 1
            stats[STATES] += count
            pending.clear()
            paused.clear()
            # Flush full shards immediately, except the final one (which can
            # carry the still-unfinished base trajectories).
            while len(states) > args.shard_states or (
                len(states) == args.shard_states and finished and stats[STATES] < quota
            ):
                flush(args.shard_states)
            if not finished:
                break

    # Unfinished base trajectories are still auditable, but cannot train a
    # terminal-value target. Paused sources have not executed their commands.
    games.extend(_base_game(m) for m in matches if not m.done and m.history)
    flush(len(states), final=True)


def _worker(args, worker, quota, stop, deadline, stats):
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        torch.set_num_threads(1)
        torch.manual_seed(args.seed + 1_000_003 * worker)
        with ExitStack() as stack, torch.inference_mode():
            _collect_worker(args, worker, quota, stop, deadline, stats, stack)
    except BaseException:
        print(f"lookahead worker {worker} failed", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1) from None
    finally:
        stats[VRAM] = 0


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/crforge/lookahead"))
    p.add_argument("--states", type=int, help="branch-state quota (required unless --branch-prob 0)")
    for name, default in (("workers", 8), ("envs", 24), ("options", 6), ("repeats", 4),
                          ("horizon", 120), ("branch-batch", 4), ("seed", 0), ("shard-states", 64)):
        p.add_argument(f"--{name}", type=int, default=default)
    p.add_argument("--marks", nargs="+", type=int)
    p.add_argument("--branch-prob", type=float, default=.3)
    p.add_argument("--deck-mix", nargs=3, type=float, default=(.1, .2, .7))
    p.add_argument("--opponent-mix", nargs="*", default=[], metavar="STYLE=WEIGHT",
                   help="opponents, e.g. self=5 past=2 rush=1 turtle=1 saver=1 scripted=1 "
                        "(default: self-play only)")
    p.add_argument("--past-weights", nargs="*", type=Path, default=[],
                   help="earlier versions of --weights for the 'past' opponent; all share one base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--minutes", type=float)
    p.add_argument("--proposal-temperature", type=float, default=3.)
    p.add_argument("--aimed-spells", type=int, default=2,
                   help="options per state reserved for area spells aimed at a group of enemies (default: 2)")
    Conditions.add_arguments(p)
    return p


def _default_marks(horizon):
    return [m for m in (20, 40, 80, 120) if m <= horizon] or [horizon]


def main(argv=None):
    p = _parser()
    args = p.parse_args(argv)
    if min(args.workers, args.envs, args.repeats, args.horizon,
           args.branch_batch, args.shard_states) < 1 or args.options < 2 or args.aimed_spells < 0:
        p.error("counts must be positive, --options at least 2 and --aimed-spells nonnegative")
    args.conditions = Conditions.from_args(p, args)
    try:
        args.opponent_mix = parse_mix(args.opponent_mix)
    except ValueError as exc:
        p.error(str(exc))
    if args.opponent_mix.get(PAST) and not args.past_weights:
        p.error("the 'past' opponent needs --past-weights")
    if args.marks is None:
        args.marks = _default_marks(args.horizon)
    if len(set(args.marks)) != len(args.marks) or any(not 1 <= m <= args.horizon for m in args.marks):
        p.error("--marks must be distinct decisions in [1, horizon]")
    if not 0 <= args.branch_prob <= 1 or not (math.isfinite(args.proposal_temperature)
                                             and args.proposal_temperature > 0):
        p.error("require 0 <= --branch-prob <= 1 and a positive finite --proposal-temperature")
    if (args.states is not None and args.states < 1) or (args.branch_prob and args.states is None):
        p.error("--states must be positive and is required when collecting branches")
    if args.branch_prob == 0 and args.minutes is None:
        p.error("--minutes is required with --branch-prob 0")
    if any(not math.isfinite(x) or x < 0 for x in args.deck_mix) or not any(args.deck_mix):
        p.error("--deck-mix must be finite nonnegative weights with a positive sum")
    if args.minutes is not None and not (math.isfinite(args.minutes) and args.minutes > 0):
        p.error("--minutes must be positive and finite")
    for path in (args.weights, *args.past_weights):
        if not path.is_file():
            p.error(f"weights not found: {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("worker-*.pt")) or any(args.out.glob("worker-*.pt.tmp")):
        p.error(f"output already contains lookahead shards or temporary files: {args.out}")

    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    start = perf_counter()
    deadline = math.inf if args.minutes is None else start + args.minutes * 60
    processes, counters = [], []
    quota, extra = divmod(args.states, args.workers) if args.branch_prob else (math.inf, 0)
    workers = min(args.workers, args.states) if args.branch_prob else args.workers

    def progress(last=None):
        totals = [sum(column) for column in zip(*counters, strict=True)]
        now, rows = perf_counter(), totals[ROWS]
        elapsed = now - start
        prev, previous_rows = last if last else (start, 0)
        label = f"{int(totals[STATES])}/{args.states} states" if args.branch_prob else "base only"
        print(f"{label} | {int(rows)} seat inferences "
              f"({int(totals[BRANCH_ROWS])} branch) | {(rows - previous_rows) / (now - prev):.1f}/s "
              f"interval, {rows / elapsed:.1f}/s overall | {elapsed:.1f}s | "
              f"GPU reserved {totals[VRAM] / 2**20:.0f} MiB (sum of peaks {totals[PEAK] / 2**20:.0f} MiB) | "
              f"worker seconds: encode {totals[ENCODE]:.1f}, infer/commands {totals[INFER]:.1f}, "
              f"step/features {totals[SIM]:.1f}", flush=True)
        return now, rows

    try:
        for worker in range(workers):
            stats = ctx.Array("d", 8, lock=False)
            child = ctx.Process(target=_worker, args=(args, worker, quota + (worker < extra), stop, deadline, stats))
            child.start()
            processes.append(child)
            counters.append(stats)
        last = start, 0
        while any(p.is_alive() for p in processes):
            for child in processes:
                child.join(timeout=.1 if child.is_alive() else 0)
                if child.exitcode not in (None, 0):
                    raise RuntimeError(f"lookahead worker PID {child.pid} exited {child.exitcode}")
            now = perf_counter()
            if now >= deadline:
                stop.set()
                if now >= deadline + 10 and any(p.is_alive() for p in processes):
                    raise RuntimeError("a lookahead worker did not stop within 10 seconds of --minutes")
            if now - last[0] >= 30:
                last = progress(last)
        if any(child.exitcode != 0 for child in processes):
            raise RuntimeError("lookahead worker failed")
        progress()
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        stop.set()
        grace = min(perf_counter(), deadline) + 10
        for child in processes:
            child.join(timeout=max(0., grace - perf_counter()))
        for child in processes:
            if child.is_alive():
                child.terminate()
            child.join()
            child.close()
        for tmp in args.out.glob("worker-*.pt.tmp"):
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
