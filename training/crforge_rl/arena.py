"""Play a candidate policy against other policies in local crforge battles.

``versus`` answers "is the candidate at least 2% better than this opponent" and
stops as soon as the answer is clear. ``gauntlet`` plays a fixed set of differently
behaving opponents on fixed seeds, so two versions can be compared on equal terms.
``account`` is for a policy that only plays the account's own deck: it and a rival
version each play that deck against the same opponents, and the results are compared.

Games come in pairs with the same seed: the two sides swap decks (or only seats,
when the opponent brings its own deck). In ``account`` both games of a pair are the
same battle, played once by each version. A finished battle is replaced at once, so
the processes stay busy until the last games.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import random
import signal
from time import perf_counter
import traceback

from . import duel, live_check
from .decks import DEFAULT_POOL, FOCUS_DECKS, LivePool, low_arena_pool, sample_deck
from .evaluate import _random_deck_pairs, evaluation_schedule
from .live_conditions import GAPS, LIVE_GAPS, Conditions, LevelSampler, busy, give
from .styles import PUSHES, SCRIPTED, SELF, STYLES

ERROR_RATE = .05
ENOUGH_PAIRS = 600  # Fewer than this when time runs out: not accepted.
MODELS = duel.ROOT / "models" / "firstlight"
LEVEL = TOWER_LEVEL = 11
TICKS_PER_MINUTE = 1200
GAUNTLET_VERSION = 2

# Opponent decks per style. They match the style and are not training decks.
STYLE_DECKS = {
    "rush": (
        ("battle_ram", "bandit", "dark_prince", "royal_ghost", "electro_wizard", "minions", "fireball", "zap"),
        ("hog_rider", "valkyrie", "musketeer", "goblins", "skeletons", "bats", "fireball", "zap"),
        ("ram_rider", "mega_knight", "inferno_dragon", "bandit", "bats", "wall_breakers", "giant_snowball", "zap"),
        ("goblin_drill", "wall_breakers", "musketeer", "knight", "skeletons", "archers", "fireball", "the_log"),
    ),
    "turtle": (
        ("x_bow", "inferno_tower", "archers", "valkyrie", "skeletons", "ice_spirit", "rocket", "the_log"),
        ("mortar", "hunter", "knight", "tesla", "skeletons", "archers", "fireball", "arrows"),
        ("graveyard", "bowler", "ice_wizard", "tombstone", "bomb_tower", "minions", "poison", "the_log"),
        ("miner", "inferno_tower", "knight", "musketeer", "ice_golem", "bats", "poison", "the_log"),
    ),
    "saver": (
        ("golem", "baby_dragon", "bomber", "lumberjack", "minions", "tombstone", "lightning", "zap"),
        ("lava_hound", "balloon", "minions", "inferno_dragon", "valkyrie", "skeletons", "fireball", "zap"),
        ("giant", "witch", "musketeer", "mini_pekka", "dark_prince", "bats", "fireball", "zap"),
        ("electro_giant", "bomber", "baby_dragon", "phoenix", "golden_knight", "cannon", "lightning", "tornado"),
    ),
}


@dataclass(frozen=True)
class Opponent:
    """``weights`` is None for the rule bot. ``decks`` is empty for swapped random decks."""

    name: str
    weights: Path | None
    style: str = SELF
    decks: tuple = ()


def gauntlet(base: Path) -> tuple[Opponent, ...]:
    """The fixed yardstick. Bump GAUNTLET_VERSION after any change here.

    Round 2 won 45 of 47 games against il.pt, general.pt, hog26.pt and the rule bot,
    so those tell versions apart too poorly to be worth their time.
    """
    return (
        Opponent("base", base),
        Opponent("everlight", MODELS / "everlight.pt"),
        *(Opponent(name, base, name, STYLE_DECKS[name]) for name in STYLES),
    )


@dataclass(frozen=True)
class Game:
    """One battle: ``a`` plays ``deck`` on ``seat``, ``b`` (None for the rule bot) plays ``other``."""

    pair: int  # From one.
    leg: int
    seat: int
    seed: int
    deck: tuple
    other: tuple  # Empty: a deck and levels that the account could meet now, drawn from the seed.
    a: Path
    b: Path | None
    style: str = SELF  # Of ``b``.
    group: str = ""
    live: bool = False  # ``other`` is drawn from the cards of live opponents.
    levels: tuple | None = None  # Fixed Levels of ``a`` and ``b``; None draws them from the seed.
    noise: tuple = (False, False)  # Whether ``a`` and ``b`` see the board with live recognition errors.
    focus: str = "account"  # The deck's name in FOCUS_DECKS.


def schedule(weights: Path, opponent: Opponent, pairs: int, seed: int) -> list[Game]:
    """Games in playing order; a longer schedule starts with the shorter one's games."""
    specs = evaluation_schedule(2 * pairs, seed)
    decks = _random_deck_pairs(pairs, seed)
    games = []
    for spec in specs:
        pair, leg = spec.index // 2, spec.a_seat
        first, second = decks[pair]
        if opponent.decks:
            own, other = first, opponent.decks[pair % len(opponent.decks)]
        else:
            # The seats keep their decks and the players swap seats.
            own, other = (first, second) if leg == 0 else (second, first)
        games.append(Game(pair + 1, leg, leg, spec.seed, tuple(own), tuple(other), weights, opponent.weights,
                          opponent.style))
    return games


def account_schedule(weights: Path, rival: Path, opponents, pairs: int, seed: int, live_decks: float = 0.,
                     also=(), focus="account") -> list[Game]:
    """Battles with the deck ``focus``, each played by ``weights``, by ``rival`` and by the versions in ``also``.

    In every block of 4 x len(opponents) battles, each opponent model plays both seats
    with a deck and levels like the account's and with the usual wide range. A share
    ``live_decks`` of the first kind is like the live matches: the opponent carries the
    cards seen there and in half of them opens with a push at one bridge.
    """
    games = []
    for index, spec in enumerate(evaluation_schedule(2 * pairs, seed)[::2]):
        rng = random.Random(f"account-{seed}-{index}")
        turn, which = divmod(index, len(opponents))
        seat, wide = turn // 2 % 2, turn % 2
        other = sample_deck(rng) if wide else ()
        opponent = opponents[which]
        live = not wide and rng.random() < live_decks
        style = rng.choice((SELF, SELF, *PUSHES)) if live else SELF
        group = f"{opponent.parent.name}/{opponent.stem} {'wide' if wide else 'live' if live else 'account'}"
        games.extend(Game(index + 1, leg, seat, spec.seed, FOCUS_DECKS[focus].cards, other, player, opponent, style, group,
                          live, focus=focus)
                     for leg, player in enumerate((weights, rival, *also)))
    return games


def score(row) -> float | None:
    return {"win": 1., "draw": .5, "loss": 0.}.get(row["result"])


def _pairs(rows) -> dict[int, tuple[float, float]]:
    """Scores of the first two games of each complete, valid pair, in pair order."""
    pairs: dict[int, dict] = {}
    for row in rows:
        pairs.setdefault(row["pair"], {})[row["leg"]] = score(row)
    return {pair: (legs[0], legs[1]) for pair, legs in sorted(pairs.items())
            if None not in (legs.get(0), legs.get(1))}


def pair_scores(rows) -> list[float]:
    """The candidate's mean score in each pair."""
    return [(first + second) / 2 for first, second in _pairs(rows).values()]


def pair_gains(rows) -> list[float]:
    """How much better the candidate did than the rival in the same battle."""
    return [mine - rival for mine, rival in _pairs(rows).values()]


@dataclass(frozen=True)
class Criterion:
    """A sequential test on one value per pair.

    ``least`` is the mean that acceptance needs in any case. ``range`` holds the
    lowest, middle and highest value; one imaginary pair of each keeps the variance
    away from zero early on.
    """

    baseline: float
    challenger: float
    least: float
    range: tuple[float, float, float]


HEAD_TO_HEAD = Criterion(.50, .52, .52, (0., .5, 1.))
# Two versions against the same opponents differ far more from game to game than a
# head-to-head does, so this can only tell a clear improvement from none.
SAME_BATTLES = Criterion(0., .05, .025, (-1., 0., 1.))


def log_likelihood_ratio(values, criterion=HEAD_TO_HEAD) -> float:
    """Evidence for the challenger over the baseline (normal approximation).

    Pairs, not games, are the unit because the two games share decks and seed.
    """
    n = len(values)
    if not n:
        return 0.
    padded = [*values, *criterion.range]
    mean = sum(padded) / len(padded)
    variance = sum((x - mean) ** 2 for x in padded) / len(padded)
    return n * (criterion.challenger - criterion.baseline) * (
        sum(values) / n - (criterion.challenger + criterion.baseline) / 2) / variance


def verdict(values, criterion=HEAD_TO_HEAD, *, final=False) -> bool | None:
    """True to accept, False to reject, None to keep playing."""
    if not values:
        return False if final else None
    ratio, bound = log_likelihood_ratio(values, criterion), math.log((1 - ERROR_RATE) / ERROR_RATE)
    enough = sum(values) / len(values) >= criterion.least
    if ratio >= bound and enough:
        return True
    if ratio <= -bound:
        return False
    return enough if final else None


STAGE, STAGES = 350, 7
STAGED_ERRORS, STAGED_GOAL = 2.5, .03


def staged_verdict(values, floor=0., *, final=False) -> bool | None:
    """The exam rule of 2026-12-27, looked at every ``STAGE`` battles and at most ``STAGES`` times.

    Passed once the mean gain is 2.5 standard errors above ``floor``, on the last look too; that keeps the chance
    that a version without any gain passes at 2.4%, as in one look at 1.96. Failed once the upper end of the 95%
    range is below ``floor`` + 3 points. A last look that proves neither is a fail.
    """
    if len(values) < 2:
        return False if final else None
    mean = sum(values) / len(values)
    error = math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1) / len(values))
    if error and mean - STAGED_ERRORS * error > floor:
        return True
    return False if final or mean + 1.96 * error < floor + STAGED_GOAL else None


def _load(paths, device) -> dict:
    """Map every checkpoint to (wrapper, version). Those on one base share a wrapper and its forward."""
    import torch
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_checkpoint
    from cr_agent.state.tables import load_catalog

    from .rollout import autocast
    from .versions import load_versions, same_base

    catalog, bundle = load_catalog(str(duel.ROOT / "configs" / "cards.yaml")), load_catalog_bundle()
    families = []
    for path in paths:
        payload = load_checkpoint(path)
        for first, members in families:
            if same_base(first, payload, bundle):
                members.append(path)
                break
        else:
            families.append((payload, [path]))
    loaded = {}
    for _, members in families:
        wrapper = load_versions(members, catalog, device)
        with torch.inference_mode(), autocast(wrapper.device, True):
            wrapper.net.refresh_rollout_static_memory()
        loaded.update((path, (wrapper, version)) for version, path in enumerate(members))
    return loaded


@dataclass(frozen=True)
class _Player:
    wrapper: object
    version: int
    style: str
    heat: float = 1.  # Below 1 it picks the likeliest card and tile more often; when to play is as before.


def _play(args, name, games, results, stop, stack):
    import numpy as np
    import torch

    from .exam import restyle as exam_restyle
    from .lookahead import JVM_ARGS, _terminal
    from .rollout import Match, _commands, _infer
    from .sim_policy import MaskStats, WAIT
    from .styles import restyle
    from .versions import VersionRouter

    loaded = _load(dict.fromkeys(path for game in games for path in (game.a, game.b) if path is not None), args.device)
    engine = duel._engine_module()
    config = engine.LadderConfig(decision_ticks=duel.DECISION_TICKS, level=LEVEL, tower_level=TOWER_LEVEL)
    vectors = [stack.enter_context(engine.VectorBattle(
        1, 1, install=duel.INSTALL, tables=duel.TABLES, config=config, jvm_args=JVM_ARGS,
    )) for _ in range(min(args.envs, len(games)))]
    cache = duel.DeckRowCache(vectors[0])
    bot = engine.ScriptedBot().bind(vectors[0]) if any(game.b is None for game in games) else None
    any_wrapper = next(iter(loaded.values()))[0]
    matches = [Match(v, bot, any_wrapper, cache) for v in vectors]
    todo, mask_stats = iter(games), MaskStats()
    sampler = LevelSampler(duel.TABLES)
    low_pool = low_arena_pool(sampler.lowest, cache.resolve)
    live_pool = LivePool(low_pool)
    decisions, began = 0, perf_counter()
    heats = getattr(args, "heat", None) or {}

    def begin(match, game):
        # Both games of a pair share the seed, so the seats keep their levels and delays.
        focus = FOCUS_DECKS[game.focus]
        order = (lambda a, b: (a, b)) if game.seat == 0 else (lambda a, b: (b, a))
        if game.levels:
            other, levels = game.other, order(*game.levels)
        elif game.other:
            other = game.other
            levels = args.conditions.levels(sampler, game.seed, *order(cache(game.deck), cache(other)))
        else:
            other = (DEFAULT_POOL if not focus.low_arena else live_pool if game.live else low_pool).sample(random.Random(f"deck-{game.seed}"))
            levels = order(*sampler.sample_account(random.Random(f"levels-{game.seed}"), focus.levels, cache(other),
                                                   tower=focus.tower, king=focus.king,
                                                   gaps=focus.gaps or (LIVE_GAPS if game.live else GAPS)))
        view = {"vision_noise": any(game.noise), "opponent_noise": game.noise[1], "live_noise": getattr(args, "noise_kind", None) or getattr(args, "live_noise", None) or True, "see_levels": True}
        match.reset("arena", None, game.seat, game.seed, game.deck, other, view,
                    levels=levels, reactions=args.conditions.reactions(game.seed), focus=focus)
        for side, path in enumerate(order(game.a, game.b)):
            if path not in args.see_levels:
                match.tower_scales[side] = (1., 1.)  # This version learned with every tower at level 11.
            match.full_view[side] = path in getattr(args, "full_view", ())
        match.game = game
        match.tally = [{"plays": 0, "elixir_at_play": 0., "full_waits": 0, "early_full_waits": 0} for _ in range(2)]
        match.players = order(_Player(*loaded[game.a], SELF, heats.get(game.a, 1.)),
                              None if game.b is None else _Player(*loaded[game.b], game.style, heats.get(game.b, 1.)))
        for side, player in enumerate(match.players):
            if player is not None:
                match.memory[side] = player.wrapper._new_seat()
        match.rng = np.random.default_rng(game.seed)

    def infer(wrapper, rows):
        nonlocal decisions
        decisions += len(rows)
        players = [match.players[side] for match, side, _ in rows]
        if isinstance(wrapper.net.play_adapter, VersionRouter):
            wrapper.net.play_adapter.route([player.version for player in players])
        heat = None
        if any(player.heat != 1 for player in players):
            heat = (torch.tensor([[player.heat] for player in players], device=wrapper.device),) * 2
        step = _infer(wrapper.net, wrapper.device, rows, bf16=True, heat=heat)
        styles = [player.style for player in players]
        if any(style != SELF for style in styles):
            scalars = torch.cat([obs.match_scalars for _, _, obs in rows])
            step = exam_restyle(restyle(step, scalars, styles), scalars, styles)
        _commands(rows, step, mask_stats)

    def finish(match, info, valid):
        if valid:
            winner = info["winner"]
            result = "draw" if winner == match.vector.schema.winner_draw else (
                "win" if winner == match.seat else "loss")
        else:
            result = "truncated" if info["truncated"] else "fault"
        game = match.game
        results.put({
            "opponent": name, "group": game.group, "pair": game.pair, "leg": game.leg, "seat": game.seat,
            "seed": game.seed, "result": result, "tick": info["tick"],
            "crowns": {"a": info[f"crowns_{match.seat}"], "b": info[f"crowns_{1 - match.seat}"]},
            "decks": {"a": match.own_deck, "b": match.other_deck}, "seat_levels": match.levels,
            "a": match.tally[match.seat], "b": match.tally[1 - match.seat],
        })

    while matches and not stop.is_set():
        for match in [m for m in matches if m.done]:
            if (game := next(todo, None)) is None:
                matches.remove(match)
            else:
                begin(match, game)

        batches = {}
        for match in matches:
            match.vector.actions.fill(WAIT)
            for side, player in enumerate(match.players):
                if busy(match.reactions, side):
                    continue
                if player is None:
                    view = match.vector
                    action = int(bot(view.observations[0, side], view.masks[0, side], match.rng))
                    view.actions[0, side] = action if view.masks[0, side, action] else WAIT
                else:
                    _, rows = batches.setdefault(id(player.wrapper), (player.wrapper, []))
                    rows.append((match, side, match.encode(side, cache.names)))
        for wrapper, rows in batches.values():
            infer(wrapper, rows)
        for match in matches:
            view, schema = match.vector, match.vector.schema
            for side in range(2):
                # Decisions that waited on a full bar with something to play, all and in the first two minutes.
                own = view.observations[0, side]
                if (view.actions[0, side] == WAIT and not busy(match.reactions, side) and
                        schema.field(own, "elixir") >= view.max_elixir * schema.scales["elixir_scale"] and
                        view.masks[0, side, 1:schema.first_ability].any()):
                    match.tally[side]["full_waits"] += 1
                    match.tally[side]["early_full_waits"] += int(schema.field(own, "tick") < 2 * TICKS_PER_MINUTE)
                if 0 < view.actions[0, side] < schema.first_ability:
                    match.tally[side]["plays"] += 1
                    match.tally[side]["elixir_at_play"] += (
                        float(schema.field(view.observations[0, side], "elixir")) / schema.scales["elixir_scale"])
            give(view, match.reactions)
            view.step()
            info = view.info(0)
            match.done, valid = _terminal(view, 0, info)
            if match.done:
                finish(match, info, valid)
    return decisions / (perf_counter() - began)


def sees_levels(paths, named=()) -> frozenset:
    """The checkpoints that learned with the towers' real levels in view.

    An adopted one has a view.json next to it, as in live play; ``named`` lists others.
    """
    return frozenset(path for path in paths if path in named or path.with_name("view.json").is_file())


def _worker(args, name, games, seed, results, stop):
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        with ExitStack() as stack, torch.inference_mode():
            results.put(_play(args, name, games, results, stop, stack))
        results.put(None)
    except BaseException:
        results.put(traceback.format_exc())
        raise SystemExit(1) from None


def _tasks(schedules, args):
    """Split the work: one schedule across all workers, or one schedule per worker."""
    share = max(1, args.workers // len(schedules))
    tasks = [(name, [g for g in games if (g.pair - 1) % share == worker])
             for name, games in schedules.items() for worker in range(share)]
    return [(name, games) for name, games in tasks if games]


def run(schedules, args, *, decide=None, legs=2):
    """Play every named schedule and return (rows by name, decision).

    ``decide`` sees the rows of the first n pairs, for n on a fixed grid, only once
    all of them have finished. Short games therefore cannot tip an early stop. When
    time runs out, the finished leading pairs decide, but fewer than ENOUGH_PAIRS of
    them cannot accept.
    """
    ctx = mp.get_context("spawn")
    results, stop = ctx.Queue(), ctx.Event()
    start = printed = perf_counter()
    deadline = math.inf if args.minutes is None else start + args.minutes * 60
    rows = {name: [] for name in schedules}
    tasks = _tasks(schedules, args)
    waiting, running, active, failure, decision = list(enumerate(tasks)), [], 0, None, None
    done, prefix, look, speed = Counter(), 0, args.first_look, 0.
    total = sum(len(games) for _, games in tasks)

    def launch():
        nonlocal active
        index, (name, games) = waiting.pop(0)
        child = ctx.Process(target=_worker, args=(args, name, games, args.seed * 1_000 + index, results, stop))
        child.start()
        running.append(child)
        active += 1

    try:
        while waiting and active < args.workers:
            launch()
        while active:
            try:
                item = results.get(timeout=1)
            except queue.Empty:
                item = ()
                if any(child.exitcode not in (None, 0) for child in running):
                    failure = failure or "an arena worker died without a report"
            if item is None:
                active -= 1
                if waiting and not stop.is_set():
                    launch()
            elif isinstance(item, str):
                active -= 1
                failure = failure or item
            elif isinstance(item, float):
                speed += item
            elif item and decision is None:
                rows[item["opponent"]].append(item)
                if decide is not None:
                    done[item["pair"]] += 1
                    while done[prefix + 1] == legs:
                        prefix += 1
                    while decision is None and look <= prefix and look < args.pairs:
                        leading = [r for r in rows[item["opponent"]] if r["pair"] <= look]
                        decision = decide(leading)
                        if decision is not None:
                            rows[item["opponent"]] = leading
                            break
                        look += args.look_every
            now = perf_counter()
            if failure or decision is not None or now >= deadline:
                stop.set()
                if failure and all(child.exitcode is not None for child in running):
                    break
            if now - printed >= 30:
                printed = now
                count = sum(map(len, rows.values()))
                print(f"[arena] {count}/{total} games, {count / (now - start) * 3600:.0f}/hour", flush=True)
        if failure:
            raise RuntimeError(failure)
        if len(tasks) <= args.workers:  # All ran side by side, so their speeds add up.
            print(f"[arena] {speed:.0f} model decisions/s after loading", flush=True)
        if decide is not None and decision is None:
            name, = schedules
            rows[name] = [r for r in rows[name] if r["pair"] <= prefix]
            decision = decide(rows[name], final=True) and prefix >= min(ENOUGH_PAIRS, args.pairs)
        return rows, decision
    finally:
        # Never kill a worker that can still leave by itself: ending a CUDA process
        # by force has broken other processes on the same card.
        stop.set()
        for child in running:
            child.join(60)
        for child in running:
            if child.is_alive():
                child.terminate()
            child.join()


def summarize(rows, seed) -> dict:
    counts = Counter(row["result"] for row in rows)
    valid = [row for row in rows if score(row) is not None]
    per_game = [dict(row, game=2 * (row["pair"] - 1) + row["leg"] + 1)
                for row in sorted(rows, key=lambda r: (r["pair"], r["leg"]))]
    minutes = sum(row["tick"] for row in valid) / TICKS_PER_MINUTE
    sides = {}
    for side in ("a", "b"):
        plays = sum(row[side]["plays"] for row in valid)
        sides[side] = {
            # Wins over an opponent that hardly plays prove nothing.
            "plays_per_minute": plays / minutes if minutes else None,
            "elixir_at_play": sum(row[side]["elixir_at_play"] for row in valid) / plays if plays else None,
            "fewest_plays": min((row[side]["plays"] for row in valid), default=None),
            "full_wait_share": sum(row[side].get("full_waits", 0) for row in valid) * duel.DECISION_TICKS
                               / (minutes * TICKS_PER_MINUTE) if minutes else None,
        }
    return {
        "games": len(rows), "valid_games": len(valid), "wins": counts["win"], "losses": counts["loss"],
        "draws": counts["draw"], "faults": counts["fault"], "truncated": counts["truncated"],
        "win_rate": counts["win"] / len(valid) if valid else None,
        "win_rate_paired_bootstrap_95": duel.paired_bootstrap95(rows, seed=seed),
        "stats_by_side": sides, "per_game": per_game,
    }


def gains(rows) -> dict:
    """The candidate's gain over the rival, overall and for each kind of opponent."""
    kinds = {"all": rows}
    for row in rows:
        kinds.setdefault(row["group"], []).append(row)
    result = {}
    for kind, members in kinds.items():
        values = pair_gains(members)
        mean = sum(values) / len(values) if values else 0.
        variance = sum((x - mean) ** 2 for x in values) / max(1, len(values) - 1)
        result[kind] = {"pairs": len(values), "mean": mean,
                        "margin_95": 1.96 * math.sqrt(variance / len(values)) if values else None}
    return result


def compare(new: dict, old: dict) -> dict:
    """Difference in mean score between two gauntlet reports, game by game."""
    if new["fingerprint"] != old["fingerprint"]:
        raise ValueError("gauntlet reports come from different opponents, seeds or rules")

    def pairs(report):
        return {(cell["opponent"], pair): sum(scores) / 2 for cell in report["results"]
                for pair, scores in _pairs(cell["per_game"]).items()}

    a, b = pairs(new), pairs(old)
    diffs: dict[str, list[float]] = {}
    for key in a.keys() & b.keys():
        diffs.setdefault(key[0], []).append(a[key] - b[key])
    if not diffs or any(len(values) < 2 for values in diffs.values()):
        raise ValueError("gauntlet reports have too few games in common")
    # Every opponent counts the same, whatever its number of valid pairs.
    each = {name: sum(values) / len(values) for name, values in diffs.items()}
    variance = sum(sum((x - each[name]) ** 2 for x in values) / (len(values) - 1) / len(values)
                   for name, values in diffs.items()) / len(diffs) ** 2
    return {"difference": sum(each.values()) / len(each), "margin_95": 1.96 * math.sqrt(variance), "by_opponent": each}


def _digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _fingerprint(opponents, args) -> str:
    """Identify everything about a gauntlet except the candidate."""
    engine = (duel.TABLES / "build.properties").read_text(encoding="utf-8", errors="replace")
    parts = [GAUNTLET_VERSION, args.pairs, args.seed, LEVEL, TOWER_LEVEL, duel.DECISION_TICKS, engine,
             asdict(args.conditions), args.live_noise,
             [(o.name, o.weights and _digest(o.weights), o.style, o.decks, o.style in STYLES and asdict(STYLES[o.style]))
              for o in opponents]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--versus", type=Path, help="opponent checkpoint for a head-to-head match")
    mode.add_argument("--gauntlet", type=Path, metavar="BASE",
                      help="play the fixed opponents; BASE is one and drives the styles")
    mode.add_argument("--account", type=Path, metavar="RIVAL",
                      help="the candidate and RIVAL each play the account's deck against the same --opponents")
    p.add_argument("--opponents", type=Path, nargs="+", default=[],
                   help="checkpoints that play the other side of --account in turn")
    p.add_argument("--focus-deck", choices=tuple(FOCUS_DECKS), default="account",
                   help="the deck that --account battles are played with")
    p.add_argument("--weights", type=Path, required=True, help="candidate checkpoint")
    p.add_argument("--also", type=Path, nargs="+", default=[],
                   help="more candidates that play the battles of --account; they do not decide an early stop")
    p.add_argument("--out", type=Path, required=True, help="JSON report")
    p.add_argument("--pairs", type=int, help="most pairs to play (default: 1200, account 1500, gauntlet 60 per opponent)")
    p.add_argument("--sequential", action="store_true", help="stop as soon as the result is clear (not for a gauntlet)")
    p.add_argument("--staged", type=float, nargs="?", const=0., metavar="FLOOR",
                   help="with --account: stop by staged_verdict, against FLOOR (default 0; -0.05 to rule out a loss)")
    p.add_argument("--first-look", type=int, default=80)
    p.add_argument("--look-every", type=int, default=40)
    p.add_argument("--seed", type=int, default=0, help="offset in the evaluation seed namespace")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--envs", type=int, default=48, help="battles per worker")
    p.add_argument("--minutes", type=float, help="stop playing after this long and judge what finished")
    p.add_argument("--device")
    p.add_argument("--live-noise", nargs="?", const=True, default=False, choices=("measured",),
                   help="our versions see the board with the recognition errors seen in live matches; 'measured' takes "
                        "the rates counted on 2026-12-26")
    p.add_argument("--see-levels", type=Path, nargs="+", default=[], metavar="CHECKPOINT",
                   help="which of the checkpoints learned to see tower levels, besides those next to a view.json")
    p.add_argument("--full-view", type=Path, nargs="+", default=[], metavar="CHECKPOINT",
                   help="which of the checkpoints learned with train_ppo --full-view")
    p.add_argument("--heat", nargs=2, action="append", default=[], metavar=("CHECKPOINT", "VALUE"),
                   help="temperature of this player's card and tile choice; when to play is not changed. To compare "
                        "values for one checkpoint, give copies of it")
    Conditions.add_arguments(p)
    live_check.add_argument(p)
    args = p.parse_args(argv)
    args.conditions = Conditions.from_args(p, args)
    if args.staged is not None:
        if not args.account or args.sequential or not -.5 < args.staged < .5:
            p.error("--staged needs --account, a floor between -0.5 and 0.5 and no --sequential")
        args.first_look = args.look_every = STAGE
        args.pairs = min(args.pairs or STAGE * STAGES, STAGE * STAGES)
    if args.pairs is None:
        args.pairs = 1200 if args.versus else 1500 if args.account else 60
    if min(args.pairs, args.workers, args.envs, args.first_look, args.look_every) < 1 or args.seed < 0:
        p.error("counts must be positive and --seed nonnegative")
    if args.minutes is not None and not (math.isfinite(args.minutes) and args.minutes > 0):
        p.error("--minutes must be positive and finite")
    if args.sequential and args.gauntlet:
        p.error("a gauntlet always plays its full schedule; drop --sequential")
    if bool(args.account) != bool(args.opponents):
        p.error("--account and --opponents go together")
    if args.also and not args.account:
        p.error("--also needs --account")
    args.weights, args.also = args.weights.resolve(), [path.resolve() for path in args.also]
    if args.account:
        opponents = ()
        needed = [args.account.resolve(), *(path.resolve() for path in args.opponents)]
    else:
        opponents = ((Opponent("versus", args.versus.resolve()),) if args.versus
                     else gauntlet(args.gauntlet.resolve()))
        needed = [o.weights for o in opponents if o.weights]
    for path in (args.weights, *args.also, *needed):
        if not path.is_file():
            p.error(f"weights not found: {path}")
    named = {path.resolve() for path in args.see_levels}
    if not named <= {args.weights, *args.also, *needed}:
        p.error("--see-levels names a checkpoint that does not play")
    args.see_levels = sees_levels((args.weights, *args.also, *needed), named)
    args.full_view = frozenset(path.resolve() for path in args.full_view)
    if not args.full_view <= {args.weights, *args.also, *needed}:
        p.error("--full-view names a checkpoint that does not play")
    args.heat = {Path(path).resolve(): float(value) for path, value in args.heat}
    if not args.heat.keys() <= {args.weights, *args.also, *needed} or not all(0 < v < 10 for v in args.heat.values()):
        p.error("--heat needs a checkpoint that plays and a value between 0 and 10")
    if not args.out.parent.is_dir() or args.out.suffix != ".json":
        p.error("--out must be a .json file in an existing directory")
    if reason := duel.engine_unavailable_reason():
        p.error(reason)

    if args.account:
        live_check.require("exam", args.focus_deck, live_check.settings_of(
            noise=args.live_noise, conditions=args.conditions, full_view=args.weights in args.full_view,
            see_levels=args.weights in args.see_levels, focus=args.focus_deck,
            at_our_levels=.5), args.differs,
            args.out.with_name(f"{args.out.stem}-live-check.json"))

    start, legs = perf_counter(), 2 + len(args.also)
    if args.account:
        schedules = {"account": account_schedule(args.weights, needed[0], needed[1:], args.pairs, args.seed,
                                                 args.conditions.live_decks, args.also, args.focus_deck)}
        values, criterion = pair_gains, SAME_BATTLES
    else:
        schedules = {o.name: schedule(args.weights, o, args.pairs, args.seed) for o in opponents}
        values, criterion = pair_scores, HEAD_TO_HEAD

    if args.live_noise:
        noise = (True, bool(args.versus))  # The other opponents stand for people, who recognize every card.
        schedules = {name: [replace(game, noise=noise) for game in games] for name, games in schedules.items()}

    def decide(rows, *, final=False):
        if args.staged is not None:
            return staged_verdict(values(rows), args.staged, final=final)
        return verdict(values(rows), criterion, final=final)

    rows, accepted = run(schedules, args, decide=decide if args.sequential or args.staged is not None else None, legs=legs)
    results = []
    for opponent in opponents:
        results.append({"opponent": opponent.name, "opponent_weights": opponent.weights and str(opponent.weights),
                        "opponent_style": opponent.style} | summarize(rows[opponent.name], args.seed))
    if args.account:
        results = [{"player": str(path)} | summarize([r for r in rows["account"] if r["leg"] == leg], args.seed)
                   for leg, path in enumerate((args.weights, needed[0], *args.also))]
        results[0]["gain"] = gains(rows["account"])
        for leg, result in enumerate(results[2:], 2):
            result["gain"] = gains([dict(r, leg=0) if r["leg"] == leg else r for r in rows["account"] if r["leg"] in (1, leg)])
    if args.sequential:
        found = values(*rows.values())
        results[0] |= {"accepted": accepted, "log_likelihood_ratio": log_likelihood_ratio(found, criterion),
                       "unfinished": decide(*rows.values()) is None and len(*rows.values()) < legs * args.pairs,
                       "test": asdict(criterion) | {"error_rate": ERROR_RATE, "first_look": args.first_look,
                                                    "look_every": args.look_every}}
    if args.staged is not None:
        unfinished = decide(rows["account"]) is None and len(rows["account"]) < legs * args.pairs
        results[0] |= {"accepted": accepted, "unfinished": unfinished, "test": {
            "rule": "staged", "floor": args.staged, "look_every": STAGE, "most_pairs": args.pairs,
            "standard_errors": STAGED_ERRORS, "goal": STAGED_GOAL}}
    report = {
        "weights": str(args.weights), "weights_sha256": _digest(args.weights), "pairs_per_cell": args.pairs,
        "seed_offset": args.seed, "workers": args.workers, "envs_per_worker": args.envs, "level": LEVEL,
        "tower_level": TOWER_LEVEL, "conditions": asdict(args.conditions) | {"live_noise": args.live_noise},
        "sees_levels": sorted(map(str, args.see_levels)), "full_view": sorted(map(str, args.full_view)),
        "heat": {str(path): value for path, value in args.heat.items()},
        "decision_ticks": duel.DECISION_TICKS,
        "focus_deck": args.focus_deck if args.account else None,
        "seconds": perf_counter() - start,
        "results": results,
    }
    complete = True
    if args.gauntlet:
        # Long games are the ones missing, so a partial mean is for reading only.
        complete = report["complete"] = all(len(rows[o.name]) == 2 * args.pairs for o in opponents)
        report["fingerprint"] = _fingerprint(opponents, args)
        means = [sum(s) / len(s) for s in (pair_scores(rows[o.name]) for o in opponents) if s]
        report["mean_score"] = sum(means) / len(means) if means else None
    args.out.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    for cell in results:
        rate = "no valid games" if cell["win_rate"] is None else f"{cell['win_rate']:.1%}"
        print(f"[arena] {cell.get('opponent') or cell['player']}: {cell['wins']}/{cell['valid_games']} {rate}",
              flush=True)
    for cell in results:
        if (gain := cell.get("gain", {}).get("all")) and gain["pairs"]:
            print(f"[arena] gain of {Path(cell['player']).name} {gain['mean']:+.1%} +- {gain['margin_95']:.1%} "
                  f"in {gain['pairs']} battles", flush=True)
    if args.staged is not None:
        print(f"[arena] staged exam {'passed' if accepted else 'unfinished, not accepted' if unfinished else 'failed'}", flush=True)
    print(f"[arena] {report['seconds']:.0f}s", flush=True)
    if not complete:
        print("[arena] the gauntlet ran out of time; the report is partial", flush=True)
    return 0 if complete and all(cell["valid_games"] for cell in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
