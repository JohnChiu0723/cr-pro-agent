"""Fixed level-11 decks for crforge self-play and held-out evaluation."""

from __future__ import annotations

from random import Random

Deck = tuple[str, ...]

USER_DECK: Deck = (
    "giant", "minions", "musketeer", "knight", "mini_pekka", "archers", "arrows", "fireball",
)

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


def training_opponent_deck(rng: Random) -> Deck:
    """Choose a mirror matchup half the time; otherwise sample the training pool uniformly."""
    return USER_DECK if rng.random() < 0.5 else rng.choice(TRAIN_DECKS)
