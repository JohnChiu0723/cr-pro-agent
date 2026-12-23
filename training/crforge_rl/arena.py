"""Play a candidate policy against other policies in local crforge battles.

``versus`` answers "is the candidate at least 2% better than this opponent" and
stops as soon as the answer is clear. ``gauntlet`` plays a fixed set of differently
behaving opponents on fixed seeds, so two versions can be compared on equal terms.

Games come in pairs with the same seed: the two sides swap decks (or only seats,
when the opponent brings its own deck). A finished battle is replaced at once, so
the processes stay busy until the last games.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass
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

from . import duel
from .decks import TRAIN_DECKS, USER_DECK, sample_deck
from .evaluate import _random_deck_pairs, evaluation_schedule
from .live_conditions import Conditions, LevelSampler, busy, give
from .styles import SCRIPTED, SELF, STYLES

BASELINE, CHALLENGER, ERROR_RATE = .50, .52, .05
ENOUGH_PAIRS = 600  # Fewer than this when time runs out: not accepted.
MODELS = duel.ROOT / "models" / "firstlight"
LEVEL = TOWER_LEVEL = 11
TICKS_PER_MINUTE = 1200
GAUNTLET_VERSION = 1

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
HOG_DECK = TRAIN_DECKS[0]


@dataclass(frozen=True)
class Opponent:
    """``weights`` is None for the rule bot. ``decks`` is empty for swapped random decks."""

    name: str
    weights: Path | None
    style: str = SELF
    decks: tuple = ()


def gauntlet(base: Path) -> tuple[Opponent, ...]:
    """The fixed yardstick. Bump GAUNTLET_VERSION after any change here."""
    return (
        Opponent("everlight", MODELS / "everlight.pt"),
        Opponent("human_like", MODELS / "il.pt"),
        Opponent("general", MODELS / "general.pt"),
        Opponent("hog_cycle", MODELS / "hog26.pt", decks=(HOG_DECK,)),
        *(Opponent(name, base, name, STYLE_DECKS[name]) for name in STYLES),
        Opponent("rule_bot", None, SCRIPTED),
    )


@dataclass(frozen=True)
class Game:
    pair: int  # From one.
    leg: int  # Also the candidate's seat.
    seed: int
    deck: tuple
    other: tuple


def schedule(opponent: Opponent, pairs: int, seed: int) -> list[Game]:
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
        games.append(Game(pair + 1, leg, spec.seed, tuple(own), tuple(other)))
    return games


def score(row) -> float | None:
    return {"win": 1., "draw": .5, "loss": 0.}.get(row["result"])


def pair_scores(rows, limit=None) -> list[float]:
    """Mean score of each complete, valid pair, in pair order."""
    pairs: dict[int, list] = {}
    for row in rows:
        if limit is None or row["pair"] <= limit:
            pairs.setdefault(row["pair"], []).append(score(row))
    return [sum(v) / 2 for _, v in sorted(pairs.items()) if len(v) == 2 and None not in v]


def log_likelihood_ratio(scores) -> float:
    """Evidence for CHALLENGER over BASELINE from mirrored pairs (normal approximation).

    Pairs, not games, are the unit because the two legs share decks and seed. One
    imaginary pair of each kind keeps the variance away from zero early on.
    """
    n = len(scores)
    if not n:
        return 0.
    padded = [*scores, 0., .5, 1.]
    mean = sum(padded) / len(padded)
    variance = sum((x - mean) ** 2 for x in padded) / len(padded)
    return n * (CHALLENGER - BASELINE) * (sum(scores) / n - (CHALLENGER + BASELINE) / 2) / variance


def verdict(scores, *, final=False) -> bool | None:
    """True to accept, False to reject, None to keep playing.

    Acceptance always needs an observed score of CHALLENGER or more.
    """
    if not scores:
        return False if final else None
    ratio, bound = log_likelihood_ratio(scores), math.log((1 - ERROR_RATE) / ERROR_RATE)
    enough = sum(scores) / len(scores) >= CHALLENGER
    if ratio >= bound and enough:
        return True
    if ratio <= -bound:
        return False
    return enough if final else None


def _load(opponent, args, device):
    """Return (candidate wrapper, opponent wrapper or None). Equal wrappers share a forward."""
    import torch
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_checkpoint
    from cr_agent.state.tables import load_catalog

    from .rollout import autocast
    from .versions import load_versions, same_base

    catalog = load_catalog(str(duel.ROOT / "configs" / "cards.yaml"))
    if opponent.weights is None:
        ours, theirs = load_versions([args.weights], catalog, device), None
    elif same_base(load_checkpoint(args.weights), load_checkpoint(opponent.weights), load_catalog_bundle()):
        ours = theirs = load_versions([args.weights, opponent.weights], catalog, device)
    else:
        ours, theirs = (load_versions([path], catalog, device) for path in (args.weights, opponent.weights))
    for wrapper in {id(w): w for w in (ours, theirs) if w is not None}.values():
        with torch.inference_mode(), autocast(wrapper.device, True):
            wrapper.net.refresh_rollout_static_memory()
    return ours, theirs


def _play(args, opponent, games, results, stop, stack):
    import torch

    from .lookahead import JVM_ARGS, NO_NOISE, _terminal
    from .rollout import Match, _commands, _infer
    from .sim_policy import MaskStats, WAIT
    from .styles import restyle
    from .versions import VersionRouter

    ours, theirs = _load(opponent, args, args.device)
    engine = duel._engine_module()
    config = engine.LadderConfig(decision_ticks=duel.DECISION_TICKS, level=LEVEL, tower_level=TOWER_LEVEL)
    vectors = [stack.enter_context(engine.VectorBattle(
        1, 1, install=duel.INSTALL, tables=duel.TABLES, config=config, jvm_args=JVM_ARGS,
    )) for _ in range(min(args.envs, len(games)))]
    cache = duel.DeckRowCache(vectors[0])
    bot = engine.ScriptedBot().bind(vectors[0]) if opponent.weights is None else None
    matches = [Match(v, bot, ours, cache) for v in vectors]
    todo, mask_stats = iter(games), MaskStats()
    sampler = LevelSampler(duel.TABLES) if args.conditions.live_levels else None
    shared = theirs is ours
    decisions, began = 0, perf_counter()

    def infer(wrapper, rows, *, versions=None, styles=None):
        nonlocal decisions
        if not rows:
            return
        decisions += len(rows)
        if isinstance(wrapper.net.play_adapter, VersionRouter):
            wrapper.net.play_adapter.route(versions)
        step = _infer(wrapper.net, wrapper.device, rows, bf16=True)
        if styles is not None:
            scalars = torch.cat([obs.match_scalars for _, _, obs in rows])
            step = restyle(step, scalars, styles)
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
            "opponent": opponent.name, "pair": game.pair, "leg": game.leg, "seed": game.seed, "result": result,
            "tick": info["tick"], "crowns": {"a": info[f"crowns_{match.seat}"], "b": info[f"crowns_{1 - match.seat}"]},
            "decks": {"a": game.deck, "b": game.other}, "seat_levels": match.levels,
            "a": match.tally[match.seat], "b": match.tally[1 - match.seat],
        })

    while matches and not stop.is_set():
        for match in [m for m in matches if m.done]:
            game = next(todo, None)
            if game is None:
                matches.remove(match)
                continue
            seats = [cache(deck) for deck in ((game.deck, game.other) if game.leg == 0 else (game.other, game.deck))]
            # Both games of a pair share the seed, so the seats keep their levels and delays.
            match.reset("arena", None, game.leg, game.seed, game.deck, game.other, NO_NOISE,
                        levels=args.conditions.levels(sampler, game.seed, *seats),
                        reactions=args.conditions.reactions(game.seed))
            match.game = game
            match.tally = [{"plays": 0, "elixir_at_play": 0.} for _ in range(2)]
            if theirs is not None and not shared:
                match.memory[1 - match.seat] = theirs._new_seat()
            elif bot is not None:
                import numpy as np
                match.rng = np.random.default_rng(game.seed)
        if not matches:
            break

        def look(side_of):
            return [(m, side_of(m), m.encode(side_of(m), cache.names))
                    for m in matches if not busy(m.reactions, side_of(m))]

        for match in matches:
            match.vector.actions.fill(WAIT)
        mine = look(lambda m: m.seat)
        rest = [] if bot else look(lambda m: 1 - m.seat)
        style = None if opponent.style in (SELF, SCRIPTED) else opponent.style
        if shared:
            infer(ours, mine + rest, versions=[0] * len(mine) + [1] * len(rest),
                  styles=None if style is None else [SELF] * len(mine) + [style] * len(rest))
        else:
            infer(ours, mine)
            infer(theirs, rest, styles=None if style is None else [style] * len(rest))
        for match in matches:
            view, schema = match.vector, match.vector.schema
            side = 1 - match.seat
            if bot and not busy(match.reactions, side):
                action = int(bot(view.observations[0, side], view.masks[0, side], match.rng))
                view.actions[0, side] = action if view.masks[0, side, action] else WAIT
            for side in range(2):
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


def _worker(args, opponent, games, seed, results, stop):
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        with ExitStack() as stack, torch.inference_mode():
            results.put(_play(args, opponent, games, results, stop, stack))
        results.put(None)
    except BaseException:
        results.put(traceback.format_exc())
        raise SystemExit(1) from None


def _tasks(opponents, args):
    """Split the work: one opponent across all workers, or one opponent per worker."""
    tasks = []
    share = max(1, args.workers // len(opponents))
    for opponent in opponents:
        games = schedule(opponent, args.pairs, args.seed)
        for worker in range(min(share, args.pairs)):
            tasks.append((opponent, [g for g in games if (g.pair - 1) % share == worker]))
    return tasks


def run(opponents, args, *, decide=None):
    """Play every opponent's schedule and return (rows by opponent name, decision).

    ``decide`` sees the scores of the first n pairs, for n on a fixed grid, only once
    all of them have finished. Short games therefore cannot tip an early stop. When
    time runs out, the finished leading pairs decide, but fewer than ENOUGH_PAIRS of
    them cannot accept.
    """
    ctx = mp.get_context("spawn")
    results, stop = ctx.Queue(), ctx.Event()
    start = printed = perf_counter()
    deadline = math.inf if args.minutes is None else start + args.minutes * 60
    rows = {opponent.name: [] for opponent in opponents}
    tasks = _tasks(opponents, args)
    waiting, running, active, failure, decision = list(enumerate(tasks)), [], 0, None, None
    done, prefix, look, speed = Counter(), 0, args.first_look, 0.
    total = sum(len(games) for _, games in tasks)

    def launch():
        nonlocal active
        index, (opponent, games) = waiting.pop(0)
        child = ctx.Process(target=_worker, args=(args, opponent, games, args.seed * 1_000 + index, results, stop))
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
                    while done[prefix + 1] == 2:
                        prefix += 1
                    while decision is None and look <= prefix and look < args.pairs:
                        decision = decide(pair_scores(rows[item["opponent"]], look))
                        if decision is not None:
                            rows[item["opponent"]] = [r for r in rows[item["opponent"]] if r["pair"] <= look]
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
            name = opponents[0].name
            rows[name] = [r for r in rows[name] if r["pair"] <= prefix]
            decision = decide(pair_scores(rows[name]), final=True) and prefix >= min(ENOUGH_PAIRS, args.pairs)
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
        }
    return {
        "games": len(rows), "valid_games": len(valid), "wins": counts["win"], "losses": counts["loss"],
        "draws": counts["draw"], "faults": counts["fault"], "truncated": counts["truncated"],
        "win_rate": counts["win"] / len(valid) if valid else None,
        "win_rate_paired_bootstrap_95": duel.paired_bootstrap95(rows, seed=seed),
        "stats_by_side": sides, "per_game": per_game,
    }


def compare(new: dict, old: dict) -> dict:
    """Difference in mean score between two gauntlet reports, game by game."""
    if new["fingerprint"] != old["fingerprint"]:
        raise ValueError("gauntlet reports come from different opponents, seeds or rules")

    def pairs(report):
        return {(cell["opponent"], pair): value for cell in report["results"]
                for pair, value in _pair_map(cell["per_game"]).items()}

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


def _pair_map(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair"], []).append(score(row))
    return {pair: sum(v) / 2 for pair, v in pairs.items() if len(v) == 2 and None not in v}


def _digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _fingerprint(opponents, args) -> str:
    """Identify everything about a gauntlet except the candidate."""
    engine = (duel.TABLES / "build.properties").read_text(encoding="utf-8", errors="replace")
    parts = [GAUNTLET_VERSION, args.pairs, args.seed, LEVEL, TOWER_LEVEL, duel.DECISION_TICKS, engine,
             asdict(args.conditions),
             [(o.name, o.weights and _digest(o.weights), o.style, o.decks, o.style in STYLES and asdict(STYLES[o.style]))
              for o in opponents]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--versus", type=Path, help="opponent checkpoint for a head-to-head match")
    mode.add_argument("--gauntlet", type=Path, metavar="BASE", help="play the fixed opponents; BASE drives the styles")
    p.add_argument("--weights", type=Path, required=True, help="candidate checkpoint")
    p.add_argument("--out", type=Path, required=True, help="JSON report")
    p.add_argument("--pairs", type=int, help="most pairs to play (default: 1200, gauntlet 60 per opponent)")
    p.add_argument("--sequential", action="store_true", help="stop a head-to-head as soon as the result is clear")
    p.add_argument("--first-look", type=int, default=80)
    p.add_argument("--look-every", type=int, default=40)
    p.add_argument("--seed", type=int, default=0, help="offset in the evaluation seed namespace")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--envs", type=int, default=24, help="battles per worker")
    p.add_argument("--minutes", type=float, help="stop playing after this long and judge what finished")
    p.add_argument("--device")
    Conditions.add_arguments(p)
    args = p.parse_args(argv)
    args.conditions = Conditions.from_args(p, args)
    if args.pairs is None:
        args.pairs = 1200 if args.versus else 60
    if min(args.pairs, args.workers, args.envs, args.first_look, args.look_every) < 1 or args.seed < 0:
        p.error("counts must be positive and --seed nonnegative")
    if args.minutes is not None and not (math.isfinite(args.minutes) and args.minutes > 0):
        p.error("--minutes must be positive and finite")
    if args.sequential and args.gauntlet:
        p.error("a gauntlet always plays its full schedule; drop --sequential")
    opponents = ((Opponent("versus", args.versus.resolve()),) if args.versus else gauntlet(args.gauntlet.resolve()))
    args.weights = args.weights.resolve()
    for path in (args.weights, *(o.weights for o in opponents if o.weights)):
        if not path.is_file():
            p.error(f"weights not found: {path}")
    if not args.out.parent.is_dir() or args.out.suffix != ".json":
        p.error("--out must be a .json file in an existing directory")
    if reason := duel.engine_unavailable_reason():
        p.error(reason)

    start = perf_counter()
    decide = verdict if args.sequential else None
    rows, accepted = run(opponents, args, decide=decide)
    results = []
    for opponent in opponents:
        cell = {"opponent": opponent.name, "opponent_weights": opponent.weights and str(opponent.weights),
                "opponent_style": opponent.style} | summarize(rows[opponent.name], args.seed)
        if args.sequential:
            scores = pair_scores(rows[opponent.name])
            cell |= {"accepted": accepted, "log_likelihood_ratio": log_likelihood_ratio(scores),
                     "unfinished": verdict(scores) is None and cell["games"] < 2 * args.pairs,
                     "test": {"baseline": BASELINE, "challenger": CHALLENGER, "error_rate": ERROR_RATE,
                              "first_look": args.first_look, "look_every": args.look_every}}
        results.append(cell)
    report = {
        "weights": str(args.weights), "weights_sha256": _digest(args.weights), "pairs_per_cell": args.pairs,
        "seed_offset": args.seed, "workers": args.workers, "envs_per_worker": args.envs, "level": LEVEL,
        "tower_level": TOWER_LEVEL, "conditions": asdict(args.conditions), "decision_ticks": duel.DECISION_TICKS,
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
        print(f"[arena] {cell['opponent']}: {cell['wins']}/{cell['valid_games']} {rate}", flush=True)
    print(f"[arena] {report['seconds']:.0f}s", flush=True)
    if not complete:
        print("[arena] the gauntlet ran out of time; the report is partial", flush=True)
    return 0 if complete and all(cell["valid_games"] for cell in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
