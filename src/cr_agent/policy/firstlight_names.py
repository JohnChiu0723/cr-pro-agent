"""Declared FirstLight/crforge names for the shared live/simulation card vocabulary."""

from __future__ import annotations

from collections.abc import Mapping

from cr_agent.state.tables import Catalog, resolve_card_name


# Internal card/entity rows whose names differ from the live catalog.
# Do not guess a parent card for an unlisted helper object or a new card.
CRFORGE_ALIASES = {
    "angry_barbarian": "elite_barbarians",
    "angry_barbarians": "elite_barbarians",
    "archer": "archers",
    "axe_man": "executioner",
    "assassin": "bandit",
    "barb_log": "barbarian_barrel",
    "barbarian": "barbarians",
    "bat": "bats",
    "blowdart_goblin": "dart_goblin",
    "dart_barrell": "flying_machine",
    "bush_goblin": "goblins",
    "dark_magic": "void",
    "giant_buffer": "rune_giant",
    "goblin_demolisher_kamikaze_form": "goblin_demolisher",
    "heal": "heal_spirit",
    "merge_maiden": "spirit_empress",
    "merge_maiden_mounted": "spirit_empress",
    "merge_maiden_normal": "spirit_empress",
    "dark_witch": "night_witch",
    "elite_archer": "magic_archer",
    "elite_barbarian": "elite_barbarians",
    "fire_spirits": "fire_spirit",
    "firespirit_hut": "furnace",
    "ghost": "royal_ghost",
    "goblin": "goblins",
    "goblin_party_hut": "party_hut",
    "goblin_party_rocket": "party_rocket",
    "ice_golemite": "ice_golem",
    "ice_spirits": "ice_spirit",
    "log": "the_log",
    "minion": "minions",
    "mini_sparky": "zappies",
    "mini_sparkys": "zappies",
    "moving_cannon": "cannon_cart",
    "prince_buff": "raging_prince",
    "rage_barbarian": "lumberjack",
    "recruit": "royal_recruits",
    "royal_hog": "royal_hogs",
    "skeleton": "skeletons",
    "skeleton_balloon": "skeleton_barrel",
    "skeleton_dragon": "skeleton_dragons",
    "skeleton_warrior": "guards",
    "skeleton_warriors": "guards",
    "snowball": "giant_snowball",
    "spear_goblin": "spear_goblins",
    "super_archer": "super_archers",
    "super_elite_archer": "super_magic_archer",
    "super_hog_rider": "santa_hog_rider",
    "super_hog_rider_terry": "terry",
    "super_ice_golemite": "super_ice_golem",
    "three_musketeer": "three_musketeers",
    "wallbreakers": "wall_breakers",
    "wallbreaker": "wall_breakers",
    "witch_mother": "mother_witch",
    "xbow": "x_bow",
    "zap_machine": "sparky",
}


def _adapter_names(names: Mapping[str, int], catalog: Catalog | None) -> dict[str, int]:
    """Add declared canonical aliases without overriding native vocabulary IDs."""
    result = dict(names)
    inferred: dict[str, set[int]] = {}
    catalog_aliases = catalog.aliases if catalog is not None else {}
    for key, vocab in names.items():
        # Do not infer from spelling, entity suffixes or prototype similarity.
        alias = CRFORGE_ALIASES.get(key, catalog_aliases.get(key))
        if alias is None:
            continue
        target = resolve_card_name(alias)
        if target in names or (catalog is not None and target not in catalog.cards):
            continue
        inferred.setdefault(target, set()).add(int(vocab))
    for target, ids in inferred.items():
        if len(ids) == 1:
            result[target] = next(iter(ids))
    return result
