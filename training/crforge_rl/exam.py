"""A fixed exam against opponents, playing styles and decks that training never uses.

The usual comparison plays the opponents that a version trained against, so it cannot
tell a stronger player from one that only learned those opponents. Here nothing on the
other side has been a training opponent. Every version plays the same battles once, its
results are kept, and any two versions are then compared battle by battle.

DO NOT TRAIN ON ANYTHING IN THIS FILE, and do not tune settings on its results: it is a
report card and a veto. Bump VERSION after any change; reports of different exams are
never compared.

The limits: the four networks come from one outside project, as does the network that our
training started from, so their habits may be related. The decks are lists that people
play, but a network plays them.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from . import duel, live_check
from .arena import MODELS, Game, _digest, gains, run, score, sees_levels, summarize
from .evaluate import evaluation_schedule
from .live_conditions import Conditions, Levels
from .styles import ELIXIR, GRID_WIDTH, MATCH_S, MATCH_SCALAR_NAMES, REMAINING, SELF, redraw
from .vision_noise import NoiseConfig

VERSION = 1
SEED = 9000  # Offset in the evaluation seeds; the comparisons use 7000 to 7999.
BATTLES = 864  # 288 hold every opponent x deck x seat x view once.
ENEMY_UPPER = MATCH_SCALAR_NAMES.index("enemy_elixir_upper_over_10")
ENEMY_UNSURE = MATCH_SCALAR_NAMES.index("enemy_elixir_uncertainty_over_10")

# The account's deck and levels on 2026-12-24, copied so that the exam stays the same.
DECK = ("minions", "skeletons", "goblin_cage", "arrows", "fireball", "giant", "musketeer", "valkyrie")
CARD_LEVELS, TOWER, KING = (3, 6, 5, 5, 5, 6, 5, 6), 2, 4
# From 326 live plays: a card comes down 1, 2 or 3 decisions after it is chosen.
CONDITIONS = Conditions(live_delay=True, delay_mix=(.02, .67, .31))

# Lists that several players had card for card at 600 to 2000 trophies in November 2026
# (trophycoach.com, arena 3 to 6 guides), and the arena 3 list of skycoach.gg. The most
# common one is left out because training knows it (decks.USER_DECK).
DECKS = (
    ("battle_ram", "cannon", "valkyrie", "mini_pekka", "archers", "minions", "skeletons", "arrows"),
    ("giant", "goblin_hut", "barbarians", "valkyrie", "mini_pekka", "mega_minion", "tombstone", "fireball"),
    ("giant", "mega_minion", "bomber", "mini_pekka", "archers", "spear_goblins", "fireball", "goblin_cage"),
    ("battle_ram", "cannon", "musketeer", "knight", "bomber", "skeletons", "fireball", "arrows"),
    ("giant", "valkyrie", "musketeer", "mini_pekka", "mega_minion", "knight", "goblin_hut", "goblin_cage"),
    ("battle_ram", "barbarians", "cannon", "knight", "mega_minion", "mini_pekka", "tombstone", "fireball"),
    ("giant", "wizard", "mini_pekka", "archers", "minions", "skeletons", "cannon", "fireball"),
    ("battle_ram", "wizard", "barbarians", "valkyrie", "mini_pekka", "skeleton_dragons", "inferno_tower", "rocket"),
    ("hog_rider", "musketeer", "cannon", "knight", "skeletons", "electro_spirit", "fireball", "arrows"),
    ("giant", "battle_ram", "wizard", "valkyrie", "barbarians", "mini_pekka", "mega_minion", "goblin_cage"),
    ("hog_rider", "goblin_barrel", "witch", "wizard", "valkyrie", "mini_pekka", "skeleton_army", "baby_dragon"),
    ("pekka", "battle_ram", "hog_rider", "wizard", "valkyrie", "barbarians", "mini_pekka", "skeleton_dragons"),
)
# hog26.pt only knows hog cycle.
HOG_DECKS = (DECKS[8], ("hog_rider", "musketeer", "cannon", "knight", "skeletons", "electro_spirit", "fireball", "zap"))
# Paper 2, from 2026-12-26: the account as it was in its live matches, with the errors measured there. Its
# scores are never compared with those of paper 1.
#   hog: 11 live matches of that day, 5 won. Towers 7, opponents 1 (2 times) or 2 (9 times) levels higher.
#   giant: 66 live matches of 2026-12-25, 37 won. Towers 5 in the first 13 and 6 after that, opponents 2
#   (39 times) or 3 (22 times) levels higher.
PAPERS = {
    "hog": (("hog_rider", "skeletons", "cannon", "zap", "fireball", "electro_spirit", "musketeer", "valkyrie"),
            (7, 7, 8, 7, 6, 7, 6, 6), 7, 7),
    "giant": (DECK, (3, 7, 5, 5, 6, 6, 6, 6), 6, 7),
}
# The leads in the 75 live matches of those two days whose lead is known and at least 1.
PAPER_LEADS = (1, 2, 3), (5, 48, 22)
VIEWS = ("measured", "clean")
EPICS, EPIC_LEVEL = frozenset(("goblin_barrel", "witch", "skeleton_army", "baby_dragon", "pekka")), 6

# (network, style). With 6 workers each one meets a single kind and loads a single opponent.
KINDS = (("general", SELF), ("il", SELF), ("hog26", SELF),
         ("everlight", "punish"), ("everlight", "one_lane"), ("everlight", "late"))
# How many levels the opponent's towers are ahead: 2 to 4 in the live matches. The three
# weaker networks lose nearly every battle at 2.
LEADS, WEAK_LEADS = ((2, 3, 4), (.3, .4, .3)), ((3, 4), (.5, .5))

LANES = {"one_lane_left": 0, "one_lane_right": 1}
STYLES = ("punish", "late", *LANES)
LATE_FROM_S = 120.


def restyle(step, match_scalars, names):
    """Redraw the gate and tile of the rows whose name is one of this exam's styles.

    ``punish`` waits with a full bar and attacks at the bridge once the enemy has spent
    its elixir. ``late`` hardly plays for two minutes and then attacks without pause.
    ``one_lane`` puts everything into the same lane all battle.
    """
    rows = [i for i, name in enumerate(names) if name in STYLES]
    if not rows:
        return step
    device = step.action.device
    index = torch.tensor(rows, device=device)
    scalars = match_scalars.to(device)[index].float()
    is_style = lambda *style: torch.tensor([names[i] in style for i in rows], device=device)
    punish, late, lane = is_style("punish"), is_style("late"), is_style(*LANES)

    enemy = 10 * (scalars[:, ENEMY_UPPER] - scalars[:, ENEMY_UNSURE] / 2)
    attack = (punish & (enemy <= 4)) | (late & (MATCH_S * (1 - scalars[:, REMAINING]) >= LATE_FROM_S))
    defend = (punish | late) & ~attack
    gate_bias = 2. * attack + .3 * lane - .7 * (late & defend)
    row_bias = .35 * attack - .25 * defend
    save_until = 9. * (punish & defend) + 7. * (late & defend)

    cells = torch.arange(step.location.shape[1], device=device)
    side = torch.tensor([LANES.get(names[i], 0) for i in rows], device=device)[:, None]
    other_lane = lane[:, None] & ((cells % GRID_WIDTH >= GRID_WIDTH // 2) != side)
    return redraw(step, index, gate_bias, row_bias, 10 * scalars[:, ELIXIR] < save_until, -8. * other_lane)


def battles(weights: Path, count: int = BATTLES) -> list[Game]:
    """The exam for one version. A shorter one is the beginning of a longer one."""
    games = []
    for index, spec in enumerate(evaluation_schedule(2 * count, SEED)[::2]):
        rng = random.Random(f"exam-{VERSION}-{index}")
        turn, kind = divmod(index, len(KINDS))
        network, style = KINDS[kind]
        other = HOG_DECKS[turn // 4 % 2] if network == "hog26" else DECKS[turn % len(DECKS)]
        seat, noisy = divmod((turn + turn // len(DECKS)) % 4, 2)

        ahead = rng.choices((0, 1, 2), (.5, .3, .2))[0]
        lead = rng.choices(*(WEAK_LEADS if style == SELF else LEADS))[0]
        tower = TOWER + ahead + lead
        cards = tuple(max(tower + rng.choices((-1, 0, 1), (.3, .5, .2))[0], EPIC_LEVEL if card in EPICS else 1)
                      for card in other)
        levels = Levels(TOWER + ahead, tuple(level + ahead for level in CARD_LEVELS), KING + ahead), Levels(tower, cards)
        group = f"{network}{'' if style == SELF else ' ' + style}|{'live' if noisy else 'clean'} view|lead {lead}"
        if style == "one_lane":
            style = rng.choice(tuple(LANES))
        games.append(Game(index + 1, 0, seat, spec.seed, DECK, other, weights, MODELS / f"{network}.pt", style, group,
                          levels=levels, noise=(bool(noisy), False)))
    return games


def paper(name: str, weights: Path, view: str = "measured", count: int = BATTLES) -> list[Game]:
    """Paper 2 for one version. Both views play the same battles."""
    deck, own, tower, king = PAPERS[name]
    games = []
    for index, spec in enumerate(evaluation_schedule(2 * count, SEED + 1000)[::2]):
        rng = random.Random(f"paper-2-{index}")
        turn, kind = divmod(index, len(KINDS))
        network, style = KINDS[kind]
        other = HOG_DECKS[turn // 2 % 2] if network == "hog26" else DECKS[turn % len(DECKS)]
        lead = rng.choices(*PAPER_LEADS)[0]
        cards = tuple(max(tower + lead + rng.choices((-1, 0, 1), (.3, .5, .2))[0], EPIC_LEVEL if card in EPICS else 1)
                      for card in other)
        group = f"{network}{'' if style == SELF else ' ' + style}|lead {lead}"
        if style == "one_lane":
            style = rng.choice(tuple(LANES))
        games.append(Game(index + 1, 0, (turn + turn // len(DECKS)) % 2, spec.seed, deck, other, weights,
                          MODELS / f"{network}.pt", style, group,
                          levels=(Levels(tower, own, king), Levels(tower + lead, cards)), noise=(view != "clean", False)))
    return games


def paper_fingerprint(name: str) -> str:
    """The same for both views, whose battles are compared with each other."""
    engine = (duel.TABLES / "build.properties").read_text(encoding="utf-8", errors="replace")
    games = [(g.pair, g.seat, g.seed, g.deck, g.other, g.b.name, g.style, [asdict(side) for side in g.levels])
             for g in paper(name, Path("version.pt"))]
    errors = asdict(NoiseConfig.measured())
    del errors["spells_as_live"]  # Newer than this paper; it touches only versions with the full view, and none had sat it.
    parts = [2, games, asdict(CONDITIONS), errors, duel.DECISION_TICKS, engine,
             {network: _digest(MODELS / f"{network}.pt") for network, _ in KINDS}]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def fingerprint() -> str:
    """Identify everything about the exam except who sits it."""
    engine = (duel.TABLES / "build.properties").read_text(encoding="utf-8", errors="replace")
    games = [(g.pair, g.seat, g.seed, g.deck, g.other, g.b.name, g.style, [asdict(side) for side in g.levels], g.noise)
             for g in battles(Path("version.pt"))]
    live = asdict(NoiseConfig.live())
    for name in ("unit_invented_prob", "position_offset_std_tiles", "spells_as_live"):
        del live[name]  # Newer than this exam and zero in it.
    parts = [VERSION, games, asdict(CONDITIONS), live, duel.DECISION_TICKS, engine,
             {name: _digest(MODELS / f"{name}.pt") for name, _ in KINDS}]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def by_factor(rows) -> dict[str, list]:
    """The rows under each opponent, view and level lead."""
    result = {"all": list(rows)}
    for row in rows:
        for part in row["group"].split("|"):
            result.setdefault(part, []).append(row)
    return result


def compare(new, old) -> dict:
    """How much better ``new`` did than ``old`` in the battles both have finished."""
    result = {}
    old = {row["pair"]: row for row in old}
    both = [row for row in new if row["pair"] in old]
    for name, rows in by_factor(both).items():
        legs = [dict(row, leg=0) for row in rows] + [dict(old[row["pair"]], leg=1) for row in rows]
        result[name] = gains(legs)["all"]
    return result


def sit(weights: Path, args, exam: str, view: str | None = None) -> dict:
    """Play the battles that this version has not played yet and return its report."""
    sees = weights in args.see_levels
    out = args.out_dir / f"{_digest(weights)[:12]}{'-sees-levels' if sees else ''}{'-full-view' if weights in args.full_view else ''}{f'-{view}' if view else ''}.json"
    report = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"fingerprint": exam, "rows": []}
    if report["fingerprint"] != exam:
        raise ValueError(f"{out} belongs to another exam; choose a new --out-dir")
    done = {row["pair"] for row in report["rows"]}
    sheet = paper(args.paper, weights, view, args.pairs) if view else battles(weights, args.pairs)
    todo = [game for game in sheet if game.pair not in done]
    if todo:
        start = perf_counter()
        rows, _ = run({"exam": todo}, args)
        report["rows"] = sorted(report["rows"] + rows["exam"], key=lambda row: row["pair"])
        report |= {"weights": str(weights), "sees_levels": sees, "full_view": weights in args.full_view, "seconds": report.get("seconds", 0) + perf_counter() - start}
        out.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    return report | {"rows": [row for row in report["rows"] if row["pair"] <= args.pairs]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", type=Path, nargs="+", help="versions to examine; the first is what the others are compared with")
    p.add_argument("--battles", type=int, default=BATTLES, dest="pairs", help=f"battles per version (default: {BATTLES})")
    p.add_argument("--out-dir", type=Path, required=True, help="keeps one report per version; finished battles are not replayed")
    p.add_argument("--see-levels", type=Path, nargs="+", default=[], metavar="CHECKPOINT",
                   help="which versions learned to see tower levels, besides those next to a view.json")
    p.add_argument("--full-view", type=Path, nargs="+", default=[], metavar="CHECKPOINT",
                   help="which versions learned with train_ppo --full-view")
    p.add_argument("--paper", choices=tuple(PAPERS), help="paper 2 with this deck instead of the first exam")
    p.add_argument("--views", choices=VIEWS, nargs="+", default=["measured"],
                   help="paper 2: with the errors measured in live matches, without any, or both to see their cost")
    p.add_argument("--minutes", type=float, help="stop each version after this long; run again to finish it")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--envs", type=int, default=48, help="battles per worker")
    p.add_argument("--device")
    live_check.add_argument(p)
    args = p.parse_args(argv)
    if min(args.pairs, args.workers, args.envs) < 1 or args.pairs > BATTLES or (args.minutes or 1) <= 0:
        p.error(f"counts must be positive and --battles at most {BATTLES}")
    versions = list(dict.fromkeys(path.resolve() for path in args.weights))
    named = {path.resolve() for path in args.see_levels}
    if not named <= set(versions):
        p.error("--see-levels names a checkpoint that is not examined")
    args.full_view = frozenset(path.resolve() for path in args.full_view)
    if not args.full_view <= set(versions):
        p.error("--full-view names a checkpoint that is not examined")
    for path in versions:
        if not path.is_file():
            p.error(f"weights not found: {path}")
    if reason := duel.engine_unavailable_reason():
        p.error(reason)
    args.see_levels, args.conditions, args.seed = sees_levels(versions, named), CONDITIONS, SEED
    args.first_look, args.look_every = args.pairs, args.pairs
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.paper:
        args.noise_kind = "measured"
    exam, summary, first = paper_fingerprint(args.paper) if args.paper else fingerprint(), [], None
    if args.paper == "hog":  # The other papers are for decks without live measurements.
        _, cards, tower, king = PAPERS[args.paper]
        fixed = [f"{item}=part of the paper, which stays the same so that versions can be compared"
                 for item in ("play delay", "level lead of the opponent", "battles at our levels", "card levels", "opponents' cards")]
        for path in versions:
            for view in dict.fromkeys(args.views):
                live_check.require("exam", args.paper, live_check.settings_of(
                    noise="measured" if view == "measured" else False, conditions=CONDITIONS, full_view=path in args.full_view,
                    see_levels=path in args.see_levels, focus=args.paper, at_our_levels=1.)
                    | {"card levels": {"levels": list(cards), "tower": tower, "king": king}}, fixed + args.differs, args.out_dir / f"{_digest(path)[:12]}-{view}-live-check.json")
    for path, view in ((path, view) for path in versions for view in (dict.fromkeys(args.views) if args.paper else (None,))):
        rows = sit(path, args, exam, view)["rows"]
        first = first or rows
        found = {name: sum(map(score, valid)) / len(valid) for name, part in by_factor(rows).items()
                 if (valid := [row for row in part if score(row) is not None])}
        whole = summarize(rows, SEED)
        summary.append({"weights": str(path), "view": view, "complete": len(rows) == args.pairs, "score": found, "against_first": None
                        if rows is first else compare(rows, first),
                        **{key: whole[key] for key in ("valid_games", "faults", "stats_by_side")}})
        print(f"[exam] {path.parent.name}/{path.stem}{f' ({view})' if view else ''}: {found.get('all', 0):.1%} of {whole['valid_games']} battles"
              f"{'' if summary[-1]['complete'] else ' (not finished)'}", flush=True)
        for name, gain in (summary[-1]["against_first"] or {}).items():
            if gain["pairs"]:
                print(f"[exam]   {name:<20} {gain['mean']:+6.1%} +- {gain['margin_95']:.1%} in {gain['pairs']}", flush=True)
        (args.out_dir / "summary.json").write_text(json.dumps({"fingerprint": exam, "versions": summary}) + "\n",
                                                   encoding="utf-8")
    return 0 if all(entry["complete"] for entry in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
