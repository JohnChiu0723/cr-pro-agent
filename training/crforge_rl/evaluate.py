"""Evaluate a local PPO policy in offline paired crforge duels."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter

from . import duel
from .decks import EVAL_DECKS, USER_DECK, sample_deck
from .live_conditions import Conditions, LevelSampler, busy
from .vision_noise import NoiseConfig, VisionNoise


EVAL_SEED_START = 2**30
EVAL_SEED_STOP = 2**31
# Evaluation-only random-deck RNG, outside both the training namespace
# [0, 2**30) and the evaluation battle-seed partition [2**30, 2**31).
EVAL_DECK_SEED_START = 3 * 2**30
OPPONENTS = ("everlight", "scripted", "heldout", "random")
DEFAULT_BASELINE = duel.ROOT / "models" / "firstlight" / "everlight.pt"


def evaluation_schedule(games: int, seed: int) -> list[duel._GameSpec]:
    """Use duel's paired seats and RNG pattern, restricted to the eval seed partition."""
    if games < 2 or games % 2 or games // 2 > EVAL_SEED_STOP - EVAL_SEED_START:
        raise ValueError("games must be a positive even number within the evaluation seed partition")
    if not 0 <= seed < EVAL_SEED_STOP - EVAL_SEED_START:
        raise ValueError("evaluation seed offset must be in [0, 2**30)")
    rng = Random(EVAL_SEED_START + seed)
    battle_seeds = rng.sample(range(EVAL_SEED_START, EVAL_SEED_STOP), games // 2)
    specs = []
    for pair, battle_seed in enumerate(battle_seeds):
        opponent_seed = rng.getrandbits(128)
        specs.extend(duel._GameSpec(2 * pair + leg, battle_seed, opponent_seed) for leg in range(2))
    return specs


class _ActorView:
    """Supply duel with a policy using one noise stream per seat.

    T=1 sampling runs as a single batched inference call; the global torch RNG
    is seeded once per cell (see ``_run_cell``) so the whole evaluation
    reproduces from ``--seed`` regardless of worker count or batch composition.
    """

    def __init__(self, policy, specs, side: int, noise: NoiseConfig | None, busy=lambda key: False):
        self._policy = policy
        self._specs = specs
        self._side = side
        self._config = noise
        self._busy = busy
        self._noise = {}

    def reset(self, key: int) -> None:
        self._policy.reset(key)
        if self._config is not None:
            game = self._specs[key // 2]
            seed = (game.opponent_seed << 1) | self._side
            self._noise[key] = VisionNoise(seed ^ (1 << 129), self._config)

    def act(self, requests, *, ticks):
        """Seats still playing their last card do not look at the board; they wait."""
        waits = {key: 0 for key in requests if self._busy(key)}
        requests = {key: request for key, request in requests.items() if key not in waits}
        if self._noise:
            requests = {key: (self._noise[key](state), mask) for key, (state, mask) in requests.items()}
        return self._policy.act(requests, ticks=ticks) | waits


class _DuelVector:
    """Add per-game decks, live conditions and full-elixir opportunity counts to the duel vector.

    A pair's two games share the seed, so they share the seats' levels and delays.
    """

    def __init__(self, vector, specs, seat_decks, conditions=Conditions(), sampler=None):
        self._vector = vector
        self._specs = specs
        # One (seat-0 rows, seat-1 rows) pair per environment/spec.
        self._seat_decks = seat_decks
        self.levels = [conditions.levels(sampler, spec.seed, *decks)
                       for spec, decks in zip(specs, seat_decks, strict=True)]
        self._reactions = [conditions.reactions(spec.seed) for spec in specs]
        self._live = set()
        # [full decisions, waits at full, full decisions with a legal card play]
        self.full = [[[0, 0, 0] for _ in range(2)] for _ in specs]

    def __getattr__(self, name):
        return getattr(self._vector, name)

    def reset(self, seeds, _deck0, _deck1):
        decks = ([pair[0] for pair in self._seat_decks],
                 [pair[1] for pair in self._seat_decks])
        setups = {}
        if any(self.levels):
            setups = {f"setup{seat}": [pair and pair[seat].setup() for pair in self.levels] for seat in range(2)}
        self._vector.reset(seeds, *decks, **setups)
        self._live = {env for env in range(len(seeds)) if not self.dones[env]}

    def busy(self, key):
        return busy(self._reactions[key // 2], key % 2)

    def step(self):
        s = self.schema
        maximum = self.max_elixir * s.scales["elixir_scale"]
        for env in self._live:
            hands = self._reactions[env]
            for seat in range(2):
                if not busy(hands, seat) and s.field(self.observations[env, seat], "elixir") >= maximum:
                    stats = self.full[env][seat]
                    stats[0] += 1
                    stats[1] += int(self.actions[env, seat] == s.wait)
                    stats[2] += int(self.masks[env, seat, 1:s.first_ability].any())
                if hands is not None:
                    self.actions[env, seat] = hands[seat](int(self.actions[env, seat]), self.masks[env, seat])
        self._vector.step()
        self._live = {env for env in self._live if not self.dones[env]}


@dataclass(frozen=True)
class _Cell:
    opponent: str
    temperature: float
    noisy: bool


@dataclass(frozen=True)
class _Options:
    weights: Path
    baseline: Path
    device: str | None
    pairs: int
    seed: int
    envs: int
    noise_opponent: bool
    needs_baseline: bool
    conditions: Conditions = Conditions()


_POLICIES = None


def _load_worker(options: _Options) -> None:
    import torch
    from cr_agent.state.tables import load_catalog

    from .sim_policy import BatchedFirstLight

    global _POLICIES
    if options.device == "cpu":
        torch.set_num_threads(1)
    catalog = load_catalog(str(duel.ROOT / "configs" / "cards.yaml"))
    models = duel.ROOT / "models" / "firstlight"
    kwargs = dict(catalog=catalog, device=options.device, bundle_path=models / "catalog_bundle.pt")
    a = BatchedFirstLight.load(options.weights, **kwargs)
    b = None
    if options.needs_baseline:
        b = (
            BatchedFirstLight(a.net, a.bundle, catalog=catalog)
            if options.weights == options.baseline else BatchedFirstLight.load(options.baseline, **kwargs)
        )
    _POLICIES = a, b


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _summarize(rows: list[dict], seed: int) -> dict:
    counts = Counter(row["result"] for row in rows)
    valid = [row for row in rows if row["result"] in ("win", "loss", "draw")]
    sides = {}
    for side in ("a", "b"):
        records = [row[side] for row in valid]
        sides[side] = {
            "plays_per_game": _ratio(sum(r["plays"] for r in records), len(valid)),
            "full_elixir_wait_ratio": _ratio(
                sum(r["waits_at_full_elixir"] for r in records), sum(r["full_elixir_decisions"] for r in records),
            ),
            "full_elixir_legal_wait_ratio": _ratio(
                sum(r["full_elixir_waits"] for r in records),
                sum(r["full_elixir_decisions_with_legal_play"] for r in records),
            ),
        }
    return {
        "games": len(rows),
        "valid_games": len(valid),
        "wins": counts["win"],
        "losses": counts["loss"],
        "draws": counts["draw"],
        "faults": counts["fault"],
        "truncated": counts["truncated"],
        "win_rate": _ratio(counts["win"], len(valid)),
        "win_rate_paired_bootstrap_95": duel.paired_bootstrap95(rows, seed=EVAL_SEED_START + seed),
        "stats_by_side": sides,
        "per_game": sorted(rows, key=lambda row: row["game"]),
    }


def _holdout_decks(pairs: int, seed: int):
    rng = Random(EVAL_SEED_START + seed)
    decks = []
    while len(decks) < pairs:
        decks.extend(rng.sample(EVAL_DECKS, k=len(EVAL_DECKS)))
    return decks[:pairs]


def _random_deck_pairs(pairs: int, seed: int):
    """Sample two invariant physical-seat decks per seed pair with an eval-only RNG."""
    rng = Random(EVAL_DECK_SEED_START + seed)
    counts: dict[str, int] = {}
    result = []
    for _ in range(pairs):
        first = sample_deck(rng, counts)
        for card in first:
            counts[card] = counts.get(card, 0) + 1
        second = sample_deck(rng, counts)
        for card in second:
            counts[card] = counts.get(card, 0) + 1
        result.append((first, second))
    return result


def _seat_decks_for(opponent: str, spec, pair_decks, random_pairs):
    """Return physical seat-0 and seat-1 catalog decks for one scheduled game."""
    pair = spec.index // 2
    if opponent == "random":
        # Both legs of a pair keep the same physical-seat decks; the swapped
        # a_seat therefore swaps which policy controls each deck.
        return random_pairs[pair]
    other = pair_decks[pair]
    if opponent == "heldout" and spec.a_seat == 1:
        return other, USER_DECK
    return USER_DECK, other


def _run_cell(options: _Options, cell: _Cell) -> dict:
    from .sim_state import NameMap

    # Deterministic per-cell torch seed: the whole evaluation reproduces from
    # --seed regardless of worker count, batch composition or schedule length.
    import torch

    seed = options.seed
    for value in (OPPONENTS.index(cell.opponent), int(cell.temperature), int(cell.noisy)):
        seed = (seed * 1_000_003 + value) % (2 ** 63)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    a, baseline = _POLICIES
    b = None if cell.opponent == "scripted" else baseline
    a.temperature = cell.temperature
    if b is not None:
        b.temperature = cell.temperature
    noise_a = NoiseConfig() if cell.noisy else None
    noise_b = noise_a if options.noise_opponent and b is not None else None
    specs = evaluation_schedule(2 * options.pairs, options.seed)
    random_pairs = (
        _random_deck_pairs(options.pairs, options.seed)
        if cell.opponent == "random" else None
    )
    pair_decks = (
        _holdout_decks(options.pairs, options.seed)
        if cell.opponent == "heldout" else [USER_DECK] * options.pairs
    )

    sampler = LevelSampler(duel.TABLES) if options.conditions.live_levels else None

    rows = []
    timings = {"sim": 0.0, "encode": 0.0}
    start = perf_counter()
    width = min(options.envs, len(specs))
    # As in duel, use a narrower final vector instead of scheduling extra games.
    offset = 0
    while offset < len(specs):
        size = min(width, len(specs) - offset)
        with duel.open_engine(size, level=11, tower_level=11) as vector:
            names = NameMap(vector.metadata)
            bot = duel._engine_module().ScriptedBot().bind(vector) if b is None else None
            deck_cache = duel.DeckRowCache(vector)
            own = deck_cache(USER_DECK)
            while offset + size <= len(specs):
                batch = specs[offset:offset + size]
                batch_decks = [
                    _seat_decks_for(cell.opponent, spec, pair_decks, random_pairs)
                    for spec in batch
                ]
                batch_rows = [(deck_cache(pair[0]), deck_cache(pair[1])) for pair in batch_decks]
                measured = _DuelVector(vector, batch, batch_rows, options.conditions, sampler)
                policies = (_ActorView(a, batch, 0, noise_a, measured.busy),
                            _ActorView(b, batch, 1, noise_b, measured.busy) if b else None)
                played = duel._play_batch(
                    measured, policies, bot, names, batch, (own, own), timings, len(specs), start,
                )
                for row in played:
                    env = row["game"] - 1 - offset
                    seat = row["a_seat"]
                    seat0, seat1 = batch_decks[env]
                    learner_deck = seat0 if seat == 0 else seat1
                    opponent_deck = seat1 if seat == 0 else seat0
                    row["learner_deck"] = tuple(learner_deck)
                    row["opponent_deck"] = tuple(opponent_deck)
                    row["decks"] = {"a": tuple(learner_deck), "b": tuple(opponent_deck)}
                    row["seat_decks"] = {"0": tuple(seat0), "1": tuple(seat1)}
                    if measured.levels[env]:
                        row["seat_levels"] = {str(i): side.plain for i, side in enumerate(measured.levels[env])}
                    for side, physical in (("a", seat), ("b", 1 - seat)):
                        full, waits, eligible = measured.full[env][physical]
                        row[side].update(
                            full_elixir_decisions=full,
                            waits_at_full_elixir=waits,
                            full_elixir_decisions_with_legal_play=eligible,
                            full_elixir_wait_ratio=_ratio(waits, full),
                        )
                rows.extend(played)
                offset += size
            engine = {
                "schema_version": vector.schema.version,
                "data_version": vector.data_version,
                "content_sha": vector.content_sha,
                "vocabulary_hash": vector.vocabulary_hash,
                "mask_version": vector.mask_version,
            }
    return _summarize(rows, options.seed) | {
        "opponent": cell.opponent,
        "learner_temperature": cell.temperature,
        "opponent_temperature": cell.temperature if b is not None else None,
        "learner_vision_noise": cell.noisy,
        "opponent_vision_noise": noise_b is not None,
        "device": str(a.device),
        "engine": engine,
    }


def _run_job(job):
    return _run_cell(*job)


def _raise_oom(exc: RuntimeError) -> None:
    message = str(exc).casefold()
    if "out of memory" in message or "cuda error" in message or "insufficient" in message:
        raise RuntimeError(
            "CUDA ran out of memory during evaluation; reduce --workers, --envs, "
            "or run fewer cells (see --opponent/--temperature/--condition). "
            f"original error: {exc}"
        ) from exc
    raise exc


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="local exported policy.pt")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help="B-side policy for non-scripted opponents (default: models/firstlight/everlight.pt)")
    parser.add_argument("--out", type=Path, required=True, help="JSON report path")
    parser.add_argument("--seed", type=int, default=0, help="offset in the evaluation seed namespace")
    parser.add_argument("--pairs", type=int, default=4, help="seed pairs per opponent/temperature/noise cell")
    parser.add_argument("--envs", type=int, default=2, help="concurrent battles per worker")
    parser.add_argument("--workers", type=int, default=3, help="processes evaluating separate matrix cells")
    parser.add_argument("--device", help="torch device (default: automatic, or CPU with multiple workers)")
    parser.add_argument("--opponent", choices=OPPONENTS, action="append", help="restrict to selected opponents")
    parser.add_argument("--temperature", choices=(0.0, 1.0), type=float, action="append", help="restrict temperatures")
    parser.add_argument("--condition", choices=("clean", "noisy"), action="append", help="restrict noise conditions")
    parser.add_argument("--noise-opponent", action="store_true", help="also perturb the baseline's view in noisy cells")
    Conditions.add_arguments(parser)
    args = parser.parse_args(argv)
    conditions = Conditions.from_args(parser, args)
    if min(args.pairs, args.envs, args.workers) < 1:
        parser.error("--pairs, --envs, and --workers must be positive")
    if not 0 <= args.seed < EVAL_SEED_STOP - EVAL_SEED_START or args.pairs > EVAL_SEED_STOP - EVAL_SEED_START:
        parser.error("evaluation seed offset or pair count is outside the seed partition")
    if not args.weights.is_file() or not args.out.parent.is_dir():
        parser.error("--weights must be a local file and --out's parent must exist")
    models = duel.ROOT / "models" / "firstlight"
    baseline = args.baseline.resolve()
    protected = {p.resolve() for p in (*models.glob("*.pt"), args.weights, baseline)}
    if (
        args.out.resolve() in protected
        or (args.out.is_file() and baseline.is_file() and args.out.samefile(baseline))
    ):
        parser.error("--out must not overwrite model weights or the catalog bundle")
    opponents = tuple(dict.fromkeys(args.opponent or OPPONENTS))
    needs_baseline = any(opponent != "scripted" for opponent in opponents)
    if needs_baseline and not baseline.is_file():
        parser.error(f"--baseline must be a local file: {baseline}")
    missing = duel.engine_unavailable_reason()
    if missing is not None:
        parser.error(missing)
    cells = [
        _Cell(opponent, temperature, condition == "noisy")
        for opponent in opponents
        for temperature in dict.fromkeys(args.temperature or (0.0, 1.0))
        for condition in dict.fromkeys(args.condition or ("clean", "noisy"))
    ]
    workers = min(args.workers, len(cells))
    options = _Options(
        args.weights.resolve(), baseline, args.device,
        args.pairs, args.seed, args.envs, args.noise_opponent, needs_baseline, conditions,
    )
    digest = _sha256(options.weights)
    baseline_digest = _sha256(options.baseline) if needs_baseline else None
    if workers == 1:
        _load_worker(options)
        try:
            results = [_run_cell(options, cell) for cell in cells]
        except RuntimeError as exc:
            _raise_oom(exc)
    else:
        from multiprocessing import get_context

        try:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("spawn"), initializer=_load_worker, initargs=(options,),
            ) as pool:
                results = list(pool.map(_run_job, ((options, cell) for cell in cells)))
        except RuntimeError as exc:
            _raise_oom(exc)
    report = {
        "weights": str(options.weights),
        "weights_sha256": digest,
        "baseline": str(options.baseline),
        "baseline_sha256": baseline_digest,
        "everlight_weights_sha256": baseline_digest if baseline == DEFAULT_BASELINE.resolve() else None,
        "user_deck": USER_DECK,
        "holdout_pool": EVAL_DECKS,
        "level": 11,
        "tower_level": 11,
        "conditions": asdict(conditions),
        "decision_ticks": duel.DECISION_TICKS,
        "pairs_per_cell": args.pairs,
        "workers": workers,
        "envs_per_worker": args.envs,
        "seed_offset": args.seed,
        "battle_seed_range": [EVAL_SEED_START, EVAL_SEED_STOP],
        "noise_config": asdict(NoiseConfig()),
        "metric_definitions": {
            "full_elixir_wait_ratio": "executed waits at full elixir / all full-elixir decision ticks",
            "full_elixir_legal_wait_ratio": "executed waits at full elixir with a legal play / full-elixir decision ticks with a legal play",
            "win_rate": "wins / (wins + losses + draws); bootstrap resamples whole seed pairs",
        },
        "results": results,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if all(cell["valid_games"] for cell in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
