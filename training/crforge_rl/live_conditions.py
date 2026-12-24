"""Optional live-like conditions for simulated battles: reaction delay and uneven levels.

Both apply to both seats, because a human opponent has a reaction time and an
account level too. Everything is off unless asked for.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random

WAIT = 0  # sim_policy's, without importing torch here

# Decisions (0.25 s each) from choosing a card to handing it to the game, with
# probabilities. Measured on 22 live matches of 2026-12-22: 0.30 s median, 0.39 s
# at the 90th percentile, plus one 0.045 s frame. The live loop is blocked by the
# gesture, so it neither looks nor thinks until the card is down.
DELAYS = ((1, .70), (2, .25), (3, .05))
MAX_LEVEL = 16
# How often the opponent's towers are 1, 2, 3, 4 levels above the account's. LIVE_GAPS is
# from 45 live matches up to 2026-12-24 afternoon: 14, 19 and 12 times 2, 3 and 4 levels.
GAPS, LIVE_GAPS = (.2, .55, .25, 0.), (0., .3, .4, .3)


class Reaction:
    """One seat's hand. Call it once per decision; skip observing while ``busy``."""

    def __init__(self, rng: Random, delays=DELAYS, slow_look=0.):
        self.rng, self.delays, self.slow_look = rng, delays, slow_look
        self.action, self.left = WAIT, 0

    @property
    def busy(self) -> bool:
        return self.left > 0

    def __call__(self, action, mask) -> int:
        """Turn the action chosen now into the one the engine gets now."""
        if self.left:
            self.left -= 1
            # The board can close the tile meanwhile; the card then stays in hand.
            return self.action if not self.left and mask[self.action] else WAIT
        if action != WAIT:
            self.action = int(action)
            self.left = self.rng.choices(*zip(*self.delays))[0]
        elif self.slow_look and self.rng.random() < self.slow_look:
            self.action, self.left = WAIT, 1
        return WAIT

    def fork(self, seed) -> Reaction:
        other = copy(self)
        other.rng = Random(seed)
        return other


def reactions(seed, delays=DELAYS, slow_look=0.) -> list[Reaction]:
    return [Reaction(Random(f"reaction-{seed}-{side}"), delays, slow_look) for side in range(2)]


def busy(pair, side) -> bool:
    return pair is not None and pair[side].busy


def give(vector, pair) -> None:
    """Pass both seats' chosen actions through their hands, just before a step."""
    for side, reaction in enumerate(pair or ()):
        vector.actions[0, side] = reaction(int(vector.actions[0, side]), vector.masks[0, side])


@dataclass(frozen=True)
class Levels:
    """One side's levels: its towers and its eight cards in deck order."""

    tower: int
    cards: tuple[int, ...]
    king: int | None = None  # None: the same as the princess towers

    @property
    def plain(self):
        return self.tower, self.cards

    def seen_from(self, own: Levels) -> float:
        """This side's tower health on the scale where the other side's average card is level 11."""
        return 1.1 ** (self.tower - sum(own.cards) / len(own.cards))

    def setup(self):
        from .duel import _engine_module

        return _engine_module().SideSetup(king_level=self.king or self.tower, tower_level=self.tower, card_levels=self.cards)


def _clamp(level, low, high):
    return max(low, min(high, level))


class LevelSampler:
    """Draw both sides' levels within what each card's rarity allows."""

    def __init__(self, tables: Path):
        def rows(name):
            return json.loads((tables / f"{name}.json").read_text(encoding="utf-8"))["rows"]

        lowest = {name: row["columns"]["RelativeLevel"] + 1 for name, row in rows("rarities").items()}
        self.lowest = {name: lowest[row["columns"]["Rarity"]]
                       for table in ("spells_characters", "spells_buildings", "spells_other")
                       for name, row in rows(table).items() if row["columns"].get("Rarity") in lowest}

    def sample_account(self, rng: Random, own_levels, other_rows, *, tower: int, king: int,
                       gaps=GAPS) -> tuple[Levels, Levels]:
        """The account's own card levels, now or after some upgrades. Returns (own, other).

        In 15 live matches up to 2026-12-24 its princess towers were level 2 and the
        opponents' level 4 (13 times) or 5, with cards at about their tower's level.
        """
        ahead = rng.choices((0, 1, 2), (.5, .3, .2))[0]
        own = Levels(tower + ahead, tuple(min(level + ahead, MAX_LEVEL) for level in own_levels), king + ahead)
        other = min(own.tower + rng.choices((1, 2, 3, 4), gaps)[0], MAX_LEVEL)
        cards = tuple(_clamp(other + rng.choices((-1, 0, 1), (.3, .5, .2))[0], self.lowest[card], MAX_LEVEL)
                      for card in other_rows)
        return own, Levels(other, cards)

    def sample(self, rng: Random, rows0, rows1) -> tuple[Levels, Levels]:
        """``rows0`` and ``rows1`` are the engine's card names of the physical seats' decks."""
        decks = [[self.lowest[card] for card in rows] for rows in (rows0, rows1)]
        # A deck exists only where all its cards do: a legendary is never below 9.
        floor = max(map(max, decks))
        if rng.random() < .5:
            # The account's current matches: towers 2, cards 2 to 4. Rarer decks keep
            # that shape at the lowest level they can be played at.
            towers = [max(2, floor - 2)] * 2
            offsets, weights = (0, 1, 2), (1, 1, 1)
        else:
            towers = [rng.randint(floor, 15)] * 2
            towers[rng.randrange(2)] += rng.choices((0, 1, 2), (.4, .4, .2))[0]
            offsets, weights = (-1, 0, 1), (.2, .6, .2)
        return tuple(
            Levels(min(tower, MAX_LEVEL), tuple(_clamp(tower + rng.choices(offsets, weights)[0], low, MAX_LEVEL)
                                                for low in deck))
            for tower, deck in zip(towers, decks)
        )


@dataclass(frozen=True)
class Conditions:
    """What a collection or an evaluation was asked to simulate; stored with its output."""

    live_delay: bool = False
    live_levels: float = 0.
    delay_mix: tuple[float, ...] = ()  # weights of 1, 2, ... decisions; empty means DELAYS
    live_decks: float = 0.  # share of the account-level battles against decks like the live ones
    slow_look: float = 0.  # chance that a seat misses the decision after one where it waited

    @staticmethod
    def add_arguments(parser) -> None:
        parser.add_argument("--live-delay", action="store_true",
                            help="both seats play a card 0.25 to 0.75 s after choosing it, and look away meanwhile")
        parser.add_argument("--delay-mix", type=float, nargs="+", default=[], metavar="WEIGHT",
                            help="with --live-delay: how often a card takes 1, 2, ... decisions to come down")
        parser.add_argument("--slow-look", type=float, default=0., metavar="CHANCE",
                            help="with --live-delay: chance to skip the next decision after waiting; .28 gives the "
                                 "0.32 s between live decisions")
        parser.add_argument("--live-levels", type=float, default=0., metavar="SHARE",
                            help="share of games with uneven, sampled levels (default: 0, everything level 11)")
        parser.add_argument("--live-decks", type=float, default=0., metavar="SHARE",
                            help="share of the battles at the account's levels where the opponent carries the cards, "
                                 "and has the level lead, seen in live matches")

    @classmethod
    def from_args(cls, parser, args) -> Conditions:
        if not 0 <= args.live_levels <= 1:
            parser.error("--live-levels must be between 0 and 1")
        if args.delay_mix and (not args.live_delay or min(args.delay_mix) < 0 or not sum(args.delay_mix)):
            parser.error("--delay-mix needs --live-delay and nonnegative weights")
        if not 0 <= args.slow_look < 1 or args.slow_look and not args.live_delay:
            parser.error("--slow-look must be at least 0 and below 1 and needs --live-delay")
        if not 0 <= args.live_decks <= 1 or args.live_decks and not args.live_levels:
            parser.error("--live-decks must be between 0 and 1 and needs --live-levels")
        return cls(args.live_delay, args.live_levels, tuple(args.delay_mix), args.live_decks, args.slow_look)

    @property
    def delays(self) -> tuple:
        return tuple(enumerate(self.delay_mix, 1)) or DELAYS

    @property
    def flags(self) -> list:
        """The command line that asks for these conditions."""
        return (["--live-delay"] * self.live_delay + ["--live-levels", self.live_levels] * bool(self.live_levels)
                + ["--delay-mix", *self.delay_mix] * bool(self.delay_mix)
                + ["--live-decks", self.live_decks] * bool(self.live_decks)
                + ["--slow-look", self.slow_look] * bool(self.slow_look))

    def reactions(self, seed) -> list[Reaction] | None:
        return reactions(seed, self.delays, self.slow_look) if self.live_delay else None

    def levels(self, sampler: LevelSampler, seed, rows0, rows1) -> tuple[Levels, Levels] | None:
        """Levels of the physical seats for one battle seed, or None for level 11."""
        rng = Random(f"levels-{seed}")
        if not self.live_levels or rng.random() >= self.live_levels:
            return None
        return sampler.sample(rng, rows0, rows1)
