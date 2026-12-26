"""Run a paired, offline crforge benchmark (``python -m training.crforge_rl.duel``)."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "external"
INSTALL = EXTERNAL / "crforge" / "env" / "build" / "install" / "env"
TABLES = EXTERNAL / "crforge-cache" / "tables" / "17.456.261213"
DEFAULT_DECK = ("giant", "minions", "musketeer", "knight", "mini_pekka", "archers", "arrows", "fireball")
DECISION_TICKS = 5
BASELINE_TARGET = 0.95
BOOTSTRAP_SAMPLES = 10_000


def _java_home() -> Path:
    java = shutil.which("java")
    candidates = [os.environ.get("CRFORGE_JAVA_HOME"), os.environ.get("JAVA_HOME")]
    if java:
        candidates.append(Path(java).resolve().parent.parent)
    if os.name == "nt":
        for parent in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432")):
            if parent:
                for vendor in ("Eclipse Adoptium", "Microsoft", "Java"):
                    candidates.extend(sorted((Path(parent) / vendor).glob("jdk-21*"), reverse=True))
    elif sys.platform == "darwin":
        candidates.extend(sorted(Path("/Library/Java/JavaVirtualMachines").glob("*/Contents/Home")))
    else:
        candidates.extend(sorted(Path("/usr/lib/jvm").glob("*")))
    for candidate in filter(None, candidates):
        home = Path(candidate).expanduser()
        try:
            release = (home / "release").read_text(encoding="utf-8")
        except OSError:
            continue
        version = re.search(r'^JAVA_VERSION="(\d+)', release, re.MULTILINE)
        if version and int(version[1]) >= 21 and (home / "bin" / ("java.exe" if os.name == "nt" else "java")).is_file():
            return home.resolve()
    raise RuntimeError("no local Java 21+ JDK found; set CRFORGE_JAVA_HOME or JAVA_HOME")


def _engine_module():
    for path in (EXTERNAL / "crforge-py", EXTERNAL / "crforge" / "python"):
        if not path.is_dir():
            raise FileNotFoundError(f"missing local Python dependency directory: {path}")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    if not any((INSTALL / "lib").glob("env-*.jar")):
        raise FileNotFoundError(f"missing installed crforge distribution: {INSTALL}")
    if not (TABLES / "build.properties").is_file():
        raise FileNotFoundError(f"missing built crforge tables: {TABLES}")
    os.environ["JAVA_HOME"] = str(_java_home())
    jpype = importlib.import_module("jpype")
    if not jpype.isJVMStarted():
        jpype.getDefaultJVMPath()
    return importlib.import_module("crforge_env")


def engine_unavailable_reason() -> str | None:
    """Return a skip reason for missing local prerequisites, without starting a JVM."""
    try:
        _engine_module()
    except (ImportError, OSError, RuntimeError) as exc:
        return str(exc)
    return None


def engine_available() -> bool:
    return engine_unavailable_reason() is None


def open_engine(envs: int = 1, *, level: int = 11, tower_level: int = 11):
    """Open the local Ladder vector; callers should use it as a context manager."""
    engine = _engine_module()
    config = engine.LadderConfig(decision_ticks=DECISION_TICKS, level=level, tower_level=tower_level)
    return engine.VectorBattle(
        envs, min(envs, os.cpu_count() or 1, 8), install=INSTALL, tables=TABLES, config=config
    )


def _deck(text: str) -> tuple[str, ...]:
    names = tuple(name.strip() for name in text.split(","))
    if len(names) != 8 or not all(names):
        raise argparse.ArgumentTypeError("expected eight comma-separated cards")
    return names


def _card_key(name: str) -> str:
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def _deck_rows(vector, deck: tuple[str, ...]) -> tuple[str, ...]:
    from .sim_state import NameMap

    # This resolver is only for CLI input; its lookups must not enter encounter stats.
    names = NameMap(vector.metadata)
    canonical = {}
    rows = {}
    for card in vector.card_types():
        row = vector.vocabulary[card]
        rows[_card_key(row)] = row
        name = names.resolve(card)
        if name is not None:
            canonical.setdefault(_card_key(name), []).append(row)

    result = []
    for name in deck:
        key = _card_key(name)
        if key in rows:
            result.append(rows[key])
            continue
        # Permit catalog aliases in addition to exact raw and canonical names.
        alias = names.aliases.get(name.casefold().replace("-", "_").replace(" ", "_"), name)
        choices = canonical.get(_card_key(alias), ())
        if len(choices) != 1:
            why = f"ambiguous deck card {name!r}: {', '.join(choices)}" if choices else f"unknown deck card: {name}"
            raise ValueError(why)
        result.append(choices[0])
    if len(set(result)) != 8:
        raise ValueError(f"duplicate deck card: {deck}")
    return tuple(result)


class DeckRowCache:
    """Cache catalog card names -> engine deck rows for one vector.

    The engine vocabulary and NameMap are built once; each card name and each
    sampled deck tuple is memoized so per-game random decks do not rebuild the
    full table.
    """

    def __init__(self, vector):
        from .sim_state import NameMap

        self.names = NameMap(vector.metadata)
        self._rows: dict[str, str] = {}
        self._canonical: dict[str, list[str]] = {}
        for card in vector.card_types():
            row = vector.vocabulary[card]
            self._rows[_card_key(row)] = row
            name = self.names.resolve(card)
            if name is not None:
                self._canonical.setdefault(_card_key(name), []).append(row)
        self._cards: dict[str, str] = {}
        self._decks: dict[tuple[str, ...], tuple[str, ...]] = {}

    def resolve(self, name: str) -> str:
        cached = self._cards.get(name)
        if cached is not None:
            return cached
        key = _card_key(name)
        if key in self._rows:
            row = self._rows[key]
        else:
            alias = self.names.aliases.get(name.casefold().replace("-", "_").replace(" ", "_"), name)
            choices = self._canonical.get(_card_key(alias), ())
            if not choices:
                raise ValueError(f"unknown deck card: {name}")
            if len(choices) == 1:
                row = choices[0]
            else:
                # A card with multiple engine rows (base row plus form rows)
                # has no unique alias. Prefer the shortest/base row name so
                # random decks stay deterministic; the full mapping is kept
                # in inventory.json for explicit inspection.
                row = min(choices, key=lambda choice: (len(_card_key(choice)), choice))
        self._cards[name] = row
        return row

    def __call__(self, deck: tuple[str, ...]) -> tuple[str, ...]:
        deck = tuple(deck)
        cached = self._decks.get(deck)
        if cached is not None:
            return cached
        result = tuple(self.resolve(name) for name in deck)
        if len(set(result)) != 8:
            raise ValueError(f"duplicate deck card: {deck}")
        self._decks[deck] = result
        return result

    # Convenience alias used by callers that prefer an explicit method name.
    rows = __call__


def wilson95(wins: int, games: int) -> list[float] | None:
    """Two-sided Wilson interval for wins / valid games (a draw is not a win)."""
    if not games:
        return None
    z = 1.959963984540054
    p = wins / games
    d = 1 + z * z / games
    center = (p + z * z / (2 * games)) / d
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * games)) / games) / d
    return [0.0 if wins == 0 else center - half, 1.0 if wins == games else center + half]


def paired_bootstrap95(rows, *, seed: int) -> list[float] | None:
    """Percentile interval for A wins / valid games, resampling whole seed pairs.

    A draw is a valid non-win. Keep a surviving leg if its mate faulted or was
    truncated; pairs without valid legs supply no observations. A single
    surviving pair gives a degenerate interval.
    """
    by_pair: dict[int, tuple[int, int]] = {}
    for row in rows:
        result = row["result"]
        if result in ("win", "loss", "draw"):
            wins, valid = by_pair.get(row["pair"], (0, 0))
            by_pair[row["pair"]] = (wins + (result == "win"), valid + 1)
    if not by_pair:
        return None
    clusters = [by_pair[pair] for pair in sorted(by_pair)]
    rng = random.Random(seed)
    samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        wins = valid = 0
        for pair_wins, pair_games in rng.choices(clusters, k=len(clusters)):
            wins += pair_wins
            valid += pair_games
        samples.append(wins / valid)
    samples.sort()

    def percentile(p: float) -> float:
        i = p * (len(samples) - 1)
        lo = int(i)
        return samples[lo] + (samples[math.ceil(i)] - samples[lo]) * (i - lo)

    return [percentile(0.025), percentile(0.975)]


@dataclass
class _SeatStats:
    decisions: int = 0
    play_requests: int = 0
    plays_given: int = 0
    plays: int = 0
    legal_play_waits: int = 0
    full_elixir_waits: int = 0
    mask_corrections: int = 0
    giving_refusals: Counter = field(default_factory=Counter)
    run_refusals: Counter = field(default_factory=Counter)
    card_frequencies: Counter = field(default_factory=Counter)
    last_play_tick: int = 0
    longest_no_play_ticks: int = 0
    pending: dict[int, int] = field(default_factory=dict)

    def after_step(self, vector, own, enemy, tick: int, requested_play: bool) -> None:
        s = vector.schema
        read = s.field
        giving = read(own, "last_refusal")
        if giving:
            self.giving_refusals[s.refusals.get(giving, str(giving))] += 1
        elif requested_play:
            self.plays_given += 1
        run = read(own, "last_run_refusal")
        if run:
            self.run_refusals[str(run)] += 1

        # The opposite observation's count advances only on successful placement, including
        # a tunnel whose card isn't shown yet. Attribute that case from our pending card.
        count = read(enemy, "enemy_play_count")
        delta = count - self.plays
        if not 0 <= delta <= s.enemy_play_rows:
            raise RuntimeError(f"invalid crforge play count delta: {delta}")
        if delta:
            ages = read(enemy, "enemy_play_ticks")[:delta]
            cards = read(enemy, "enemy_play_card")[:delta]
            for age, card in reversed(list(zip(ages, cards))):
                run_tick = tick - int(age)
                card_id = int(card) if card >= 0 else self.pending.get(run_tick, -1)
                name = vector.vocabulary[card_id] if 0 <= card_id < vector.vocabulary_size else "<unknown>"
                self.card_frequencies[name] += 1
                self.longest_no_play_ticks = max(self.longest_no_play_ticks, run_tick - self.last_play_tick)
                self.last_play_tick = run_tick
            self.plays = count
        pending_cards = read(own, "pending_card")[: read(own, "pending_count")]
        pending_ticks = read(own, "pending_ticks")[: len(pending_cards)]
        self.pending = {tick + int(dt): int(card) for card, dt in zip(pending_cards, pending_ticks)}

    def result(self, tick: int, ms_per_tick: int) -> dict:
        longest = max(self.longest_no_play_ticks, tick - self.last_play_tick)
        return {
            "decisions": self.decisions,
            "play_requests": self.play_requests,
            "plays_given": self.plays_given,
            "plays": self.plays,
            "legal_play_waits": self.legal_play_waits,
            "full_elixir_waits": self.full_elixir_waits,
            "mask_corrections": self.mask_corrections,
            "giving_refusals": dict(self.giving_refusals),
            "run_refusals": dict(self.run_refusals),
            "card_frequencies": dict(self.card_frequencies),
            "longest_no_play_ticks": longest,
            "longest_no_play_seconds": longest * ms_per_tick / 1000,
            "plays_pending_at_end": len(self.pending),
        }


@dataclass(frozen=True)
class _GameSpec:
    index: int
    seed: int
    opponent_seed: int

    @property
    def a_seat(self) -> int:
        return self.index % 2


def _schedule(games: int, seed: int) -> list[_GameSpec]:
    rng = random.Random(seed)
    seeds = rng.sample(range(-(2**31), 2**31), games // 2)
    specs = []
    for pair, battle_seed in enumerate(seeds):
        opponent_seed = rng.getrandbits(128)
        for leg in range(2):
            specs.append(_GameSpec(2 * pair + leg, battle_seed, opponent_seed))
    return specs


def _play_batch(vector, policies, bot, names, batch, decks, timings, total, start) -> list[dict]:
    import numpy as np

    from .sim_state import SeatState, convert_observation

    s = vector.schema
    started = perf_counter()
    vector.reset(
        [game.seed for game in batch],
        [decks[game.a_seat] for game in batch],
        [decks[1 - game.a_seat] for game in batch],
    )
    timings["sim"] += perf_counter() - started
    active = dict(enumerate(batch))
    stats = [[_SeatStats(), _SeatStats()] for _ in batch]
    states = {}
    # The two legs get separate RNG objects initialized from the same pair seed. No RNG
    # is shared by running games or depends on which environment finishes first.
    rngs = [np.random.default_rng(game.opponent_seed) for game in batch] if bot else []
    for env, game in active.items():
        for seat in range(2):
            policy = policies[int(seat != game.a_seat)]
            if policy is not None:
                key = 2 * env + seat
                states[key] = SeatState()
                states[key].reset()
                policy.reset(key)

    rows = []

    def finish(env: int) -> None:
        game = active.pop(env)
        a, b = game.a_seat, 1 - game.a_seat
        info = vector.info(env)
        fault = vector.fault(env)
        tick = max(info["tick"], fault.tick if fault else 0)
        winner = info["winner"]
        if fault:
            outcome = "fault"
        elif info["truncated"]:
            outcome = "truncated"
        elif winner == s.winner_draw:
            outcome = "draw"
        elif winner == a:
            outcome = "win"
        elif winner == b:
            outcome = "loss"
        else:
            raise RuntimeError(f"unrecognized winner code for completed game {game.index + 1}: {winner}")
        crowns = None if outcome in ("fault", "truncated") else {
            "a": info[f"crowns_{a}"], "b": info[f"crowns_{b}"]
        }
        rows.append({
            "game": game.index + 1,
            "pair": game.index // 2 + 1,
            "seed": game.seed,
            "opponent_seed": str(game.opponent_seed) if bot else None,
            "a_seat": a,
            "result": outcome,
            "tick": tick,
            "crowns": crowns,
            "a": stats[env][a].result(tick, s.scales["ms_per_tick"]),
            "b": stats[env][b].result(tick, s.scales["ms_per_tick"]),
            "fault": asdict(fault) if fault else None,
        })
        finished = batch[0].index + len(rows)
        print(
            f"[duel] {finished}/{total} complete; game {game.index + 1} "
            f"seed={game.seed} A={a}: {outcome} ({perf_counter() - start:.1f}s elapsed)",
            file=sys.stderr,
            flush=True,
        )

    for env in list(active):
        if vector.dones[env]:
            finish(env)

    progress_at = perf_counter() + 30
    while active:
        vector.actions.fill(s.wait)
        requests = ({}, {})
        ticks = ({}, {})
        started = perf_counter()
        for env, game in active.items():
            for seat in range(2):
                key = 2 * env + seat
                if key in states:
                    side = int(seat != game.a_seat)
                    obs, mask = vector.observations[env, seat], vector.masks[env, seat]
                    requests[side][key] = (convert_observation(obs, s, names, states[key]), mask)
                    ticks[side][key] = s.field(obs, "tick")
        timings["encode"] += perf_counter() - started
        actions = {}
        for policy, side_requests, side_ticks in zip(policies, requests, ticks):
            if policy is not None:
                actions.update(policy.act(side_requests, ticks=side_ticks))
        requested_plays = set()
        for env, game in active.items():
            for seat in range(2):
                key = 2 * env + seat
                obs, mask = vector.observations[env, seat], vector.masks[env, seat]
                record = stats[env][seat]
                record.decisions += 1
                action = int(actions[key] if key in states else bot(obs, mask, rngs[env]))
                if not 0 <= action < s.actions or not mask[action]:
                    record.mask_corrections += 1
                    action = s.wait
                if 0 < action < s.first_ability:
                    record.play_requests += 1
                    requested_plays.add((env, seat))
                elif action == s.wait and mask[1 : s.first_ability].any():
                    record.legal_play_waits += 1
                    if s.field(obs, "elixir") >= vector.max_elixir * s.scales["elixir_scale"]:
                        record.full_elixir_waits += 1
                vector.actions[env, seat] = action
        started = perf_counter()
        # Upstream rejects a vector step with autoreset off once *any* slot is done.
        # Finished slots may auto-reset and wait, but never see a policy or enter results.
        vector.step()
        timings["sim"] += perf_counter() - started
        for env in list(active):
            info = vector.infos[env]
            if not info[s.info["fault"]]:
                tick = int(info[s.info["tick"]])
                for seat in range(2):
                    stats[env][seat].after_step(
                        vector, vector.observations[env, seat], vector.observations[env, 1 - seat],
                        tick, (env, seat) in requested_plays,
                    )
            if vector.dones[env]:
                finish(env)
        if active and perf_counter() >= progress_at:
            print(
                f"[duel] {batch[0].index + len(rows)}/{total} complete; "
                f"{len(active)} active ({perf_counter() - start:.1f}s elapsed)",
                file=sys.stderr,
                flush=True,
            )
            progress_at = perf_counter() + 30
    return rows


def _summary(rows, deck_rows, args, timings, elapsed, policies, unknown_names) -> dict:
    counts = Counter(row["result"] for row in rows)
    valid = [row for row in rows if row["crowns"] is not None]
    n = len(valid)
    win_rate = counts["win"] / n if n else None
    totals = {}
    for side, deck in zip(("a", "b"), deck_rows):
        records = [row[side] for row in valid]
        freq = Counter(dict.fromkeys(deck, 0))
        giving, running = Counter(), Counter()
        for record in records:
            freq.update(record["card_frequencies"])
            giving.update(record["giving_refusals"])
            running.update(record["run_refusals"])
        totals[side] = {
            "plays_per_game": sum(r["plays"] for r in records) / n if n else None,
            "card_frequencies": dict(freq),
            "longest_no_play_seconds": max((r["longest_no_play_seconds"] for r in records), default=None),
            "play_requests": sum(r["play_requests"] for r in records),
            "plays_given": sum(r["plays_given"] for r in records),
            "giving_refusals": dict(giving),
            "run_refusals": dict(running),
            "legal_play_waits": sum(r["legal_play_waits"] for r in records),
            "full_elixir_waits": sum(r["full_elixir_waits"] for r in records),
            "plays_pending_at_end": sum(r["plays_pending_at_end"] for r in records),
        }
    seat_decisions = sum(row["a"]["decisions"] + row["b"]["decisions"] for row in rows)
    timings = dict(timings)
    policies = [policy for policy in policies if policy is not None]
    timings["inference"] = sum(policy.inference_s for policy in policies)
    timings["encode"] += sum(policy.encoding_s for policy in policies)
    timings["other"] = max(0.0, elapsed - sum(timings.values()))
    fault_kinds = Counter(row["fault"]["kind"] for row in rows if row["fault"])
    fault_signatures = Counter(row["fault"]["signature"] for row in rows if row["fault"])
    mask_stats = dict.fromkeys(asdict(policies[0].stats), 0)
    for policy in policies:
        for key, value in asdict(policy.stats).items():
            mask_stats[key] += value
    mask_stats["plays"] = sum(policy.stats.plays for policy in policies)
    projected = mask_stats["projected"]
    mask_stats["mean_displacement"] = mask_stats["displacement_sum"] / projected if projected else 0.0
    report = {
        "a": args.a,
        "b": args.b,
        "games": len(rows),
        "valid_games": n,
        "envs": args.envs,
        "seed": args.seed,
        "decision_ticks": DECISION_TICKS,
        "temperature": args.temperature,
        "deck_a": deck_rows[0],
        "deck_b": deck_rows[1],
        "level": args.level,
        "tower_level": args.tower_level,
        "wins": counts["win"],
        "losses": counts["loss"],
        "draws": counts["draw"],
        "faults": counts["fault"],
        "truncated": counts["truncated"],
        "fault_kinds": dict(fault_kinds),
        "fault_signatures": dict(fault_signatures),
        "win_rate": win_rate,
        "win_rate_wilson_95": wilson95(counts["win"], n),
        "win_rate_paired_bootstrap_95": paired_bootstrap95(rows, seed=args.seed),
        "crowns_average": {side: sum(row["crowns"][side] for row in valid) / n if n else None for side in ("a", "b")},
        "stats_by_side": totals,
        "mask_corrections": {
            "everlight": mask_stats,
            "final_invalid_to_wait": {
                side: sum(row[side]["mask_corrections"] for row in rows) for side in ("a", "b")
            },
        },
        "unknown_names": dict(unknown_names),
        "seat_decisions": seat_decisions,
        "everlight_policy_steps": sum(policy.policy_steps for policy in policies),
        "everlight_batch_calls": sum(policy.batch_calls for policy in policies),
        "decisions_per_second": seat_decisions / elapsed,
        "games_per_hour": n * 3600 / elapsed,
        "attempted_games_per_hour": len(rows) * 3600 / elapsed,
        "wall_seconds": elapsed,
        "timing_seconds": timings,
        "per_game": sorted(rows, key=lambda row: row["game"]),
    }
    if args.b == "random" and (win_rate is None or win_rate < BASELINE_TARGET):
        report["baseline_diagnostic"] = {
            "target_win_rate": BASELINE_TARGET,
            "non_winning_games": [row["game"] for row in rows if row["result"] != "win"],
            "valid_outcomes_by_a_seat": {
                seat: dict(Counter(row["result"] for row in valid if row["a_seat"] == seat))
                for seat in (0, 1)
            },
            "see": ["per_game", "stats_by_side", "mask_corrections", "unknown_names", "fault_signatures"],
        }
    return report


def _side_temperature(args: argparse.Namespace, side: str) -> float:
    override = getattr(args, f"{side}_temperature", None)
    return args.temperature if override is None else override


def _load_policies(args: argparse.Namespace, catalog):
    from .sim_policy import BatchedFirstLight

    weights = ROOT / "models" / "firstlight"
    bundle_path = str(weights / "catalog_bundle.pt")
    digests = {}
    by_digest = {}
    policies = []
    settings = {"shared_network": False}
    for side in ("a", "b"):
        path = digest = temperature = legacy_names = policy = None
        if side == "a" or args.b == "everlight":
            selection = getattr(args, f"{side}_weights", None)
            path = (
                weights / "everlight.pt" if selection in (None, "everlight") else Path(selection).expanduser()
            ).resolve()
            if path not in digests:
                try:
                    with path.open("rb") as f:
                        digests[path] = hashlib.file_digest(f, "sha256").hexdigest()
                except OSError as exc:
                    raise ValueError(f"cannot read --{side}-weights checkpoint {path}: {exc}") from exc
            digest = digests[path]
            temperature = _side_temperature(args, side)
            legacy_names = getattr(args, f"{side}_legacy_names", False)
            options = dict(temperature=temperature, decision_ticks=DECISION_TICKS, legacy_names=legacy_names)
            shared = by_digest.get(digest)
            if shared is None:
                policy = BatchedFirstLight.load(str(path), bundle_path=bundle_path, catalog=catalog, **options)
                by_digest[digest] = policy
            else:
                # A/B calls are sequential, and BatchedFirstLight restores the
                # network's sampling settings after inference. Adapters, clocks
                # and recurrent state belong to the independent wrapper.
                policy = BatchedFirstLight(shared.net, shared.bundle, catalog=catalog, **options)
                settings["shared_network"] = True
        policies.append(policy)
        settings.update({
            f"{side}_weights": str(path) if path is not None else None,
            f"{side}_weights_sha256": digest,
            f"{side}_temperature": temperature,
            f"{side}_legacy_names": legacy_names,
        })
    return tuple(policies), settings


def run_duel(args: argparse.Namespace) -> dict:
    """Evaluate the parsed CLI configuration and return the report without writing it."""
    from cr_agent.state.tables import load_catalog

    from .sim_state import NameMap

    engine = _engine_module()
    if _side_temperature(args, "a") or (args.b == "everlight" and _side_temperature(args, "b")):
        import torch

        torch.manual_seed(args.seed % (2**64))
    policies, settings = _load_policies(args, load_catalog(str(ROOT / "configs" / "cards.yaml")))
    start = perf_counter()
    rows = []
    specs = _schedule(args.games, args.seed)
    timings = {"sim": 0.0, "encode": 0.0}
    unknown = Counter()
    width = min(args.envs, args.games)
    remaining = len(specs)
    size = width
    decks = None
    while remaining:
        # Reuse one vector for the full waves, then allocate a narrower vector for
        # the final wave to avoid creating games outside the requested schedule.
        with open_engine(size, level=args.level, tower_level=args.tower_level) as vector:
            if decks is None:
                decks = (_deck_rows(vector, args.deck_a), _deck_rows(vector, args.deck_b))
            names = NameMap(vector.metadata)
            bot = (
                engine.ScriptedBot().bind(vector) if args.b == "scripted"
                else engine.random_opponent if args.b == "random" else None
            )
            while remaining >= size:
                offset = len(specs) - remaining
                print(f"[duel] starting games {offset + 1}–{offset + size}/{len(specs)}", file=sys.stderr, flush=True)
                rows.extend(_play_batch(
                    vector, policies, bot, names, specs[offset : offset + size], decks, timings, args.games, start
                ))
                remaining -= size
            unknown.update(names.unknown_counts)
            provenance = {
                "schema_version": vector.schema.version,
                "mask_version": vector.mask_version,
                "data_version": vector.data_version,
                "content_sha": vector.content_sha,
                "vocabulary_hash": vector.vocabulary_hash,
            }
        size = remaining
    elapsed = perf_counter() - start
    return _summary(rows, decks, args, timings, elapsed, policies, unknown) | settings | {"engine": provenance}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", choices=("everlight",), default="everlight")
    parser.add_argument("--b", choices=("everlight", "scripted", "random"), required=True)
    parser.add_argument("--games", type=int, required=True, help="even number of games (two per seed)")
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--deck-a", type=_deck, default=DEFAULT_DECK)
    parser.add_argument("--deck-b", type=_deck, default=DEFAULT_DECK)
    parser.add_argument("--level", type=int, default=11)
    parser.add_argument("--tower-level", type=int, default=11)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.0, help="fallback temperature for both Everlight sides")
    for side in ("a", "b"):
        parser.add_argument(f"--{side}-weights", help="local checkpoint path or 'everlight' (default)")
        parser.add_argument(f"--{side}-temperature", type=float, help="override --temperature on this side")
        parser.add_argument(f"--{side}-legacy-names", action="store_true", help="use legacy adapter names on this side")
    args = parser.parse_args(argv)
    if args.games < 2 or args.games % 2:
        parser.error("--games must be a positive even number")
    if args.envs < 1 or args.level < 1 or args.tower_level < 1:
        parser.error("--envs, --level and --tower-level must be positive")
    for dest in ("temperature", "a_temperature", "b_temperature"):
        temperature = getattr(args, dest)
        if temperature is not None and (not math.isfinite(temperature) or temperature < 0):
            parser.error(f"--{dest.replace('_', '-')} must be finite and nonnegative")
    if args.b != "everlight" and (args.b_weights is not None or args.b_temperature is not None or args.b_legacy_names):
        parser.error("B-side settings require --b everlight")
    missing = engine_unavailable_reason()
    if missing is not None:
        parser.error(missing)
    if not args.out.parent.is_dir():
        parser.error(f"output directory does not exist: {args.out.parent}")
    try:
        report = run_duel(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[duel] wrote {args.out}: {report['wins']}W/{report['losses']}L/{report['draws']}D, "
          f"{report['faults']} faults, {report['truncated']} truncated", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
