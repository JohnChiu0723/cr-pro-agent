"""Fixed decks, the formal card pool and human-like random deck sampling.

The card catalogue is a small JSON snapshot under this package so deck sampling
never needs to start a JVM or reload ``configs/cards.yaml``.  Tests compare it
with the crforge inventory, the live catalog and the policy vocabulary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random

Deck = tuple[str, ...]

USER_DECK: Deck = (
    "giant", "minions", "musketeer", "knight", "mini_pekka", "archers", "arrows", "fireball",
)

# The deck the account plays now (its deck page, 2026-12-23 15:20) and its levels as of 2026-12-24.
ACCOUNT_DECK: Deck = (
    "minions", "skeletons", "goblin_cage", "arrows", "fireball", "giant", "musketeer", "valkyrie",
)
ACCOUNT_LEVELS: tuple[int, ...] = (3, 6, 5, 5, 5, 6, 5, 6)
ACCOUNT_TOWER, ACCOUNT_KING = 2, 4  # the two princess towers, the king tower
# Commons, rares and epics exist at this level; legendaries and champions do not.
LOW_ARENA_LEVEL = 6



@dataclass(frozen=True)
class FocusDeck:
    """The one deck that a run trains, and the conditions it is played under."""

    cards: Deck
    levels: tuple[int, ...]
    tower: int
    king: int
    evolutions: tuple[str, ...] = ()
    hero: str | None = None
    # Weights of the opponent's towers being so many levels above ours; None: like the live matches.
    gaps: Mapping[int, float] | None = None
    share: float = .5  # Part of the training battles at these levels; the rest cover every card and level.
    low_arena: bool = False  # Opponents at our levels hold only cards of the low arenas.
    # With slots: weights of an opponent having 0, 1 or 2 evolutions.
    foe_evolutions: tuple[float, float, float] = (0., 0., 1.)

    @property
    def slotted(self) -> bool:
        return bool(self.evolutions or self.hero)


FOCUS_DECKS: dict[str, FocusDeck] = {
    "account": FocusDeck(ACCOUNT_DECK, ACCOUNT_LEVELS, ACCOUNT_TOWER, ACCOUNT_KING, low_arena=True),
    # Chosen by the user on 2026-12-25. Skeleton King exists from level 11 on.
    "skeleton_king": FocusDeck(
        ("skeleton_army", "skeleton_king", "witch", "elixir_golem", "night_witch", "goblin_curse", "rage", "void"),
        (11,) * 8, 11, 11, evolutions=("skeleton_army", "witch"), hero="skeleton_king",
        gaps={-1: .2, 0: .5, 1: .3},
    ),
    # The account's deck since 2026-12-25 14:22, about 2000 trophies. That day opponents' towers were 2 levels
    # higher in 39 of 66 matches, 3 in 23 and 1 in 3.
    # The simulated opponents play better than those people: with the same gaps the starting model won 3% at 2
    # levels and none of 231 at 3, against about half of the real matches. So the gaps here are smaller, for
    # battles that can go either way.
    "hog": FocusDeck(
        ("hog_rider", "skeletons", "cannon", "zap", "fireball", "electro_spirit", "musketeer", "valkyrie"),
        # Read on its deck page on 2026-12-31. Runs before that day used 7, 7, 8, 7, 6, 7, 6, 6 with towers 6 and
        # king 7, and neither the evolution nor the ability. On 2027-01-01 the towers and king were 10 and the electro
        # spirit 9; on 2027-01-02 the skeletons were 11 and, from match 627 on, the fireball 10.
        (11, 11, 10, 8, 10, 9, 9, 7), 10, 10, evolutions=("cannon",), hero="musketeer",
        gaps={-1: .15, 0: .3, 1: .35, 2: .2}, share=.75, low_arena=True, foe_evolutions=(.6, .25, .15),
    ),
    # The deck the account changes to once it has The Log (user, 2026-12-31): Hog 2.6. The skeletons have no
    # evolution. The Log is assumed to be at 9 until its level can be read. Levels and towers read on 2027-01-01, the skeletons' and the fireball's on 2027-01-02.
    # Opponents showed 0, 1 or 2 evolutions in 46, 9 and 5 of 60 matches (hogclimb12 to 14). Some never came up,
    # so the weights here are a little higher.
    "hog_cycle": FocusDeck(
        ("hog_rider", "musketeer", "cannon", "skeletons", "ice_spirit", "ice_golem", "fireball", "the_log"),
        (11, 9, 10, 11, 11, 9, 10, 9), 10, 10, evolutions=("cannon",), hero="musketeer",
        gaps={-1: .15, 0: .3, 1: .35, 2: .2}, share=.75, low_arena=True, foe_evolutions=(.6, .25, .15),
    ),
    # The deck before that one with the upgrades known by then, to compare the two against the same opponents.
    "account_now": FocusDeck(
        ACCOUNT_DECK, (3, 7, 5, 5, 6, 6, 6, 6), 6, 7, gaps={-1: .15, 0: .3, 1: .35, 2: .2}, low_arena=True,
    ),
}


TRAIN_DECKS: tuple[Deck, ...] = (
    # Hog 2.6; Hog Earthquake.
    ("hog_rider", "musketeer", "ice_golem", "skeletons", "ice_spirit", "cannon", "fireball", "the_log"),
    ("hog_rider", "firecracker", "knight", "skeletons", "ice_spirit", "tesla", "earthquake", "the_log"),
    # Classic log bait; Royal Giant cycle.
    ("goblin_barrel", "princess", "knight", "goblin_gang", "ice_spirit", "inferno_tower", "rocket", "the_log"),
    ("royal_giant", "fisherman", "hunter", "phoenix", "skeletons", "electro_spirit", "fireball", "the_log"),
    # Giant double prince; P.E.K.K.A bridge spam.
    ("giant", "prince", "dark_prince", "electro_wizard", "mega_minion", "miner", "zap", "fireball"),
    ("pekka", "battle_ram", "bandit", "royal_ghost", "electro_wizard", "magic_archer", "poison", "zap"),
    # LavaLoon; Royal Recruits and Hogs.
    ("lava_hound", "balloon", "tombstone", "mega_minion", "skeleton_dragons", "guards", "fireball", "arrows"),
    ("royal_recruits", "royal_hogs", "flying_machine", "zappies", "goblin_cage", "barbarian_barrel", "fireball", "arrows"),
    # Miner Wall Breakers; 3.0 X-Bow.
    ("miner", "wall_breakers", "knight", "bats", "spear_goblins", "bomb_tower", "poison", "the_log"),
    ("x_bow", "tesla", "archers", "knight", "skeletons", "ice_spirit", "fireball", "the_log"),
    # Golem beatdown; Goblin Giant Sparky.
    ("golem", "night_witch", "baby_dragon", "mega_minion", "lumberjack", "lightning", "tornado", "barbarian_barrel"),
    ("goblin_giant", "sparky", "mini_pekka", "dark_prince", "bats", "electro_wizard", "rage", "zap"),
)

EVAL_DECKS: tuple[Deck, ...] = (
    # Miner Mortar bait.
    ("mortar", "miner", "rascals", "goblin_gang", "spear_goblins", "minion_horde", "fireball", "the_log"),
    # LumberLoon Freeze.
    ("balloon", "lumberjack", "freeze", "bowler", "baby_dragon", "inferno_dragon", "tornado", "barbarian_barrel"),
    # Splashyard.
    ("graveyard", "poison", "knight", "ice_wizard", "baby_dragon", "tombstone", "tornado", "barbarian_barrel"),
    # Mega Knight Ram Rider.
    ("mega_knight", "ram_rider", "bandit", "electro_wizard", "inferno_dragon", "lightning", "zap", "barbarian_barrel"),
)

DEFAULT_DECK_MIX: tuple[float, float, float] = (0.2, 0.3, 0.5)  # USER_DECK, TRAIN_DECKS, random
MIRROR_CHANCE = 0.25

CARD_POOL_PATH = Path(__file__).with_name("card_pool.json")
_CARD_POOL_DATA = json.loads(CARD_POOL_PATH.read_text(encoding="utf-8"))
# Cards excluded because they reliably fault the engine; name -> human reason.
FAULT_EXCLUSIONS: dict[str, str] = dict(_CARD_POOL_DATA.get("excluded_fault", {}))

# Event cards are not part of the formal ladder pool even if a future engine
# build exposes them.  Tower troop cards are listed explicitly as 塔兵.
EVENT_CARD_PREFIXES = ("super_", "party_")
EVENT_CARDS = frozenset((
    "raging_prince", "terry", "santa_hog_rider", "elixir_blob", "elixir_golemite",
    "tower_princess", "dagger_duchess", "cannoneer",
))


@dataclass(frozen=True)
class CardInfo:
    name: str
    cost: int
    kind: str
    air_unit: bool = False
    champion: bool = False
    win_condition: bool = False
    air_defense: bool = False
    weight: float = 1.0


class CardPool:
    """The formal card pool with deck-shape validation and weighted sampling.

    Deck rules (all enforced by rejection sampling):
      * eight distinct cards;
      * 1..3 spells, at least one costing <= 3 elixir (small spell);
      * 0..2 buildings;
      * at least one main tower-damaging win condition;
      * anti-air score >= 2: each air-targeting troop/building scores 1,
        each air-targeting spell scores 0.5;
      * average elixir cost in [2.6, 4.6];
      * at most one champion.

    ``counts`` optionally holds how often each card has already appeared.  Card
    weights are ``base_weight / (1 + count)`` (inverse weighting) so long runs
    keep card frequency balanced.
    """

    def __init__(self, cards: Sequence[CardInfo] | None = None, *, path: Path | None = None):
        if cards is None:
            if path is None:
                data = _CARD_POOL_DATA
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
            cards = tuple(CardInfo(**entry) for entry in data["cards"])
        self.cards: tuple[CardInfo, ...] = tuple(cards)
        self.by_name = {card.name: card for card in self.cards}
        if len(self.by_name) != len(self.cards):
            raise ValueError("duplicate card in CardPool")
        self.names: tuple[str, ...] = tuple(card.name for card in self.cards)

    def __len__(self) -> int:
        return len(self.cards)

    def __iter__(self):
        return iter(self.cards)

    def __contains__(self, name: str) -> bool:
        return name in self.by_name

    def validate(self, deck: Sequence[str]) -> bool:
        if len(deck) != 8 or len(set(deck)) != 8:
            return False
        try:
            cards = [self.by_name[name] for name in deck]
        except KeyError:
            return False
        spells = [card for card in cards if card.kind == "spell"]
        if not 1 <= len(spells) <= 3:
            return False
        if not any(card.cost <= 3 for card in spells):
            return False
        if sum(card.kind == "building" for card in cards) > 2:
            return False
        if not any(card.win_condition for card in cards):
            return False
        air_score = sum(
            0.5 if card.kind == "spell" else 1.0
            for card in cards if card.air_defense
        )
        if air_score < 2.0:
            return False
        average = sum(card.cost for card in cards) / 8.0
        if not 2.6 <= average <= 4.6:
            return False
        if sum(card.champion for card in cards) > 1:
            return False
        return True

    def sample(self, rng: Random, counts: Mapping[str, int] | None = None) -> Deck:
        """Draw one valid deck by weighted rejection sampling."""
        if not self.cards:
            raise ValueError("empty card pool")
        weights = [
            card.weight / (1.0 + (counts.get(card.name, 0) if counts is not None else 0))
            for card in self.cards
        ]
        while True:
            pool = list(range(len(self.cards)))
            chosen = []
            weight = list(weights)
            for _ in range(8):
                total = sum(weight)
                if total <= 0:
                    pick = 0
                else:
                    target = rng.random() * total
                    acc = 0.0
                    pick = len(weight) - 1
                    for index, value in enumerate(weight):
                        acc += value
                        if target < acc:
                            pick = index
                            break
                chosen.append(self.cards[pool.pop(pick)].name)
                weight.pop(pick)
            if self.validate(chosen):
                return tuple(chosen)


DEFAULT_POOL = CardPool()


def low_arena_pool(lowest: Mapping[str, int], resolve) -> CardPool:
    """Cards that exist at LOW_ARENA_LEVEL. ``lowest`` is LevelSampler's, ``resolve`` DeckRowCache's."""
    return CardPool([card for card in DEFAULT_POOL.cards if lowest[resolve(card.name)] <= LOW_ARENA_LEVEL])


# In how many of the account's latest 130 ladder matches (2026-12-31, 3,430 to 4,011 trophies) the opponent
# showed each card, read from the screen. Cards seen once or twice are left out: some of those are misread.
# Count again when the trophies have moved by several hundred, and change "opponents' cards" in live_measured.json.
LIVE_CARDS_DATE = "2026-12-31"
LIVE_MATCHES = 130
LIVE_CARDS: dict[str, int] = {
    "skeletons": 45, "goblin_barrel": 44, "wizard": 35, "hog_rider": 33, "skeleton_army": 32, "mini_pekka": 32,
    "knight": 29, "fireball": 29, "ice_spirit": 27, "witch": 26, "spear_goblins": 26, "dart_goblin": 23, "valkyrie":
    22, "baby_dragon": 22, "archers": 20, "prince": 20, "musketeer": 18, "minions": 17, "dark_prince": 17,
    "inferno_tower": 17, "barbarians": 16, "bomb_tower": 15, "ice_golem": 15, "bats": 15, "the_log": 14,
    "goblin_gang": 14, "skeleton_barrel": 13, "royal_hogs": 13, "cannon": 12, "tombstone": 11, "giant": 11,
    "goblin_hut": 11, "goblins": 10, "zappies": 10, "electro_spirit": 10, "goblin_cage": 9, "skeleton_dragons": 9,
    "tesla": 9, "royal_recruits": 8, "flying_machine": 8, "bomber": 8, "mega_minion": 6, "arrows": 6, "balloon": 5,
    "giant_snowball": 5, "suspicious_bush": 5, "fire_spirit": 5, "guards": 5, "mortar": 5, "minion_horde": 5,
    "x_bow": 5, "royal_giant": 4, "battle_ram": 4, "hunter": 3, "inferno_dragon": 3,
}


class LivePool:
    """Decks whose cards turn up in the proportions of the account's live matches."""

    def __init__(self, names):
        seen = {name: count / LIVE_MATCHES for name, count in LIVE_CARDS.items() if name in names}
        # A match shows fewer than eight of the opponent's cards, so the shares are raised to add up to a deck.
        raised = 8 / sum(seen.values())
        self.shares = {name: min(.95, share * raised) for name, share in seen.items()}

    def sample(self, rng: Random, counts: Mapping[str, int] | None = None) -> Deck:
        """``counts`` is ignored: these decks are meant to repeat the common cards."""
        while True:
            deck = [name for name, share in self.shares.items() if rng.random() < share]
            if len(deck) == 8:
                rng.shuffle(deck)
                return tuple(deck)


def sample_deck(rng: Random, counts: Mapping[str, int] | None = None) -> Deck:
    """Sample one formal-pool deck, optionally balancing by previous counts."""
    return DEFAULT_POOL.sample(rng, counts)


def _normalized_mix(mix: Sequence[float]) -> tuple[float, float, float]:
    values = tuple(float(value) for value in mix)
    if len(values) != 3 or any(value < 0 for value in values) or sum(values) <= 0:
        raise ValueError("deck_mix must be three nonnegative weights with a positive sum")
    return values


def sample_training_deck(
    rng: Random,
    mix: Sequence[float] = DEFAULT_DECK_MIX,
    counts: Mapping[str, int] | None = None,
) -> Deck:
    """Pick USER_DECK / TRAIN_DECKS / random according to the three-part mix."""
    user_weight, train_weight, random_weight = _normalized_mix(mix)
    total = user_weight + train_weight + random_weight
    roll = rng.random() * total
    if roll < user_weight:
        return USER_DECK
    if roll < user_weight + train_weight:
        return rng.choice(TRAIN_DECKS)
    return sample_deck(rng, counts)


def sample_matchup(
    rng: Random,
    mix: Sequence[float] = DEFAULT_DECK_MIX,
    counts: Mapping[str, int] | None = None,
    mirror_chance: float = MIRROR_CHANCE,
) -> tuple[Deck, Deck]:
    """Sample learner and opponent decks; opponent mirrors with ``mirror_chance``."""
    learner = sample_training_deck(rng, mix, counts)
    if rng.random() < mirror_chance:
        return learner, learner
    return learner, sample_training_deck(rng, mix, counts)


def sample_opponent_deck(
    rng: Random,
    focus: Deck,
    mix: Sequence[float],
    counts: Mapping[str, int] | None = None,
    pool: CardPool = DEFAULT_POOL,
) -> Deck:
    """Opponent of a learner that always plays ``focus``: mirror / TRAIN_DECKS / random from ``pool``."""
    kind = rng.choices(range(3), weights=_normalized_mix(mix))[0]
    if kind == 0:
        return focus
    return rng.choice(TRAIN_DECKS) if kind == 1 else pool.sample(rng, counts)


def training_opponent_deck(rng: Random) -> Deck:
    """Legacy helper: mirror USER_DECK half the time, else uniform TRAIN_DECKS."""
    return USER_DECK if rng.random() < 0.5 else rng.choice(TRAIN_DECKS)
