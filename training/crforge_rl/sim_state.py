"""Convert one crforge Ladder v4 seat observation into the live policy's GameState.

Only the seat's flat observation and public vocabulary are inputs; no mask, other
seat, battle object or JVM is needed. The layout/visibility contract is from
crforge docs/environment.md and env/src/main/java/org/crforge/env/Schema.java
@ 4fc26db10e3b83ce08f9b99b31e0ab5360b06af1.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from cr_agent.estimator.clock import is_overtime, multiplier
from cr_agent.perception.hp_reader import estimate_tower_abs_hp
from cr_agent.state.schemas import (
    CardSlot,
    CycleState,
    ElixirInterval,
    GameState,
    TowerState,
    UnitState,
)
from cr_agent.state.tables import load_mapping, resolve_card_name


# Internal crforge card/entity rows whose names differ from the live catalog.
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

_CARDS_YAML = Path(__file__).resolve().parents[2] / "configs" / "cards.yaml"
_EVOLUTION = re.compile(r"(?:^evo_|_(?:evo|ev\d+)$)")


def _snake(raw: str) -> str:
    raw = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", raw)
    raw = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw)
    return re.sub(r"[\s_-]+", "_", raw.strip().lower())


class NameMap:
    """Vocabulary lookup from ``vector.metadata``, not ``vector.schema``.

    ``resolve(id)`` returns a canonical catalog name or None. ``unknown_counts``
    counts unresolved lookups by raw vocabulary name (or ``#<id>`` for an invalid
    id), including repeat lookups. The v4 -1 sentinel is not an unknown name.
    ``unknown_total`` is the sum of those counts; stats span seat resets.
    """

    def __init__(self, metadata: Mapping):
        self.raw_names = tuple(metadata["vocabulary"]["names"])
        catalog = load_mapping(_CARDS_YAML)
        self.cards = catalog["cards"]
        self.aliases = catalog.get("aliases", {})
        self.unknown_counts: Counter[str] = Counter()
        self._resolved = tuple(self._normalize(raw) for raw in self.raw_names)
        self._evolved = tuple(bool(_EVOLUTION.search(_snake(raw))) for raw in self.raw_names)

    def _normalize(self, raw: str) -> str | None:
        key = _EVOLUTION.sub("", _snake(raw)).removesuffix("_hero")
        key = CRFORGE_ALIASES.get(key, key)
        # Mirror the YAML aliases locally rather than changing the live process's
        # global alias table via load_catalog().
        seen = set()
        while key in self.aliases and key not in seen:
            seen.add(key)
            key = self.aliases[key]
        resolved = resolve_card_name(key)
        if key in self.cards:
            return key
        return resolved if resolved in self.cards else None

    def resolve(self, vocab_id: int) -> str | None:
        vocab_id = int(vocab_id)
        if vocab_id == -1:
            return None
        if 0 <= vocab_id < len(self.raw_names):
            result = self._resolved[vocab_id]
            if result is None:
                self.unknown_counts[self.raw_names[vocab_id]] += 1
            return result
        self.unknown_counts[f"#{vocab_id}"] += 1
        return None

    def evolved(self, vocab_id: int) -> bool:
        return 0 <= vocab_id < len(self._evolved) and self._evolved[vocab_id]

    @property
    def unknown_total(self) -> int:
        return sum(self.unknown_counts.values())


@dataclass
class SeatState:
    """Memory for one seat of one battle. Reset on each new episode."""

    _plays: dict[int, str | None] = field(default_factory=dict, init=False, repr=False)
    _last_play_count: int | None = field(default=None, init=False, repr=False)
    _last_tick: int | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        self._plays.clear()
        self._last_play_count = None
        self._last_tick = None


class _Observation:
    """Use the Python Schema API; a mapping of decoded v4 fields also works."""

    def __init__(self, observation, schema):
        self.raw = observation
        self.schema = schema

    def get(self, field_name: str, default=None):
        if isinstance(self.raw, Mapping):
            return self.raw.get(field_name, default)
        try:
            return self.schema.field(self.raw, field_name)
        except KeyError:
            return default

    def rows(self):
        if isinstance(self.raw, Mapping):
            return self.raw.get("entities", ())
        return self.schema.entities(self.raw)

    def entity(self, row, field_name: str, default=None):
        if isinstance(row, Mapping):
            return row.get(field_name, default)
        index = self.schema.entity.get(field_name)
        return default if index is None else row[index]


def _item(values, index, default):
    return values[index] if 0 <= index < len(values) else default


def _unit_states(obs: _Observation, names: NameMap) -> tuple[UnitState, ...]:
    flags = obs.schema.flags
    units = []
    for row in obs.rows():
        def get(key, default=None):
            return obs.entity(row, key, default)

        side = get("side")
        if side not in (0, 1) or get("kind") != obs.schema.kinds["character"]:
            continue
        bits = int(get("flags", flags["alive"]))
        # The lowered Tesla and faint invisible units are drawn by SeatView.
        # An underground trail and a body waiting to deploy are not named units.
        if not (bits & flags["alive"]):
            continue
        if get("state", -1) == 11 or (side == 1 and bits & flags.get("underground", 1 << 3)):
            continue
        vocab_id = int(get("row", -1))
        name = names.resolve(vocab_id)
        if name is None:
            continue
        hp, max_hp = int(get("hp", -1)), int(get("max_hp", -1))
        evolved = names.evolved(vocab_id)
        category = "evolution" if evolved else "building" if bits & flags.get("building", 1 << 5) else "unit"
        units.append(UnitState(
            name=name,
            category=category,
            side="enemy" if side == 1 else "ally",
            x=float(get("x")) / 1000,
            y=float(get("y")) / 1000,
            hp_ratio=_ratio(hp, max_hp),
            evolved=evolved,
            air=bool(bits & flags.get("air", 1 << 4)),
            track_id=int(get("id", -1)),
        ))
    return tuple(units)


def _ratio(hp: int, max_hp: int) -> float | None:
    return min(1.0, hp / max_hp) if hp >= 0 and max_hp > 0 else None


def _towers(obs: _Observation) -> dict[str, TowerState]:
    towers = {}
    for live_side, sim_side in (("ally", "own"), ("enemy", "enemy")):
        for lane in ("left", "right", "king"):
            prefix = f"{sim_side}_{lane}"
            hp = int(obs.get(f"{prefix}_hp", -1))
            maximum = int(obs.get(f"{prefix}_max_hp", -1))
            troop = "king" if lane == "king" else "princess"
            # Live has no HP bar for an undamaged king. A destroyed tower is
            # known to be down, even if its maximum is absent.
            ratio = 0.0 if hp == 0 else _ratio(hp, maximum)
            if troop == "king" and ratio == 1.0:
                ratio = None
            absolute = None if ratio is None else float(estimate_tower_abs_hp(ratio, troop, 11))
            towers[f"{live_side}_{lane}"] = TowerState(absolute, ratio, troop)
    return towers


def _hand(obs: _Observation, names: NameMap, deck_ids: tuple[int, ...]):
    cards = obs.get("hand_card", ())
    cost = obs.get("hand_cost", ())
    pending = obs.get("hand_pending", ())
    forms = obs.get("hand_form", ())
    slots = obs.get("deck_slot", ())
    counts = obs.get("deck_evolution", ())
    deck_indexes = {vocab_id: index for index, vocab_id in enumerate(deck_ids)}

    def describe(index, vocab_id, *, form=None, listed_cost=None):
        name = names.resolve(vocab_id)
        if name is None:
            return CardSlot(index, None, 0, False)
        stats = names.cards[name]
        deck_index = deck_indexes.get(vocab_id, -1)
        evo_flag = getattr(obs.schema, "slot_evolution", 1)
        required = stats.get("evo_cycles") if _item(slots, deck_index, 0) & evo_flag else None
        charges = max(0, int(_item(counts, deck_index, 0))) if required else 0
        evolved = (
            form == getattr(obs.schema, "form_evolved", 1) if form is not None
            else required is not None and charges >= required
        )
        cost = int(stats["cost"] if listed_cost is None else listed_cost)
        # Live's ready is the visual slot state, not an affordability check.
        return CardSlot(index, name, cost, True, evolved, charges, required)

    hand = tuple(
        # The live hand hides the played card while its slot is refilling.
        CardSlot(index, None, 0, False) if _item(pending, index, 0)
        else describe(index, int(_item(cards, index, -1)),
                      form=_item(forms, index, None), listed_cost=_item(cost, index, None))
        for index in range(4)
    )
    nxt = describe(-1, int(obs.get("next_card", -1)))
    return hand, nxt if nxt.name is not None else None


def _cycle(obs: _Observation, names: NameMap, state: SeatState, tick: int) -> CycleState:
    count = obs.get("enemy_play_count")
    count = None if count is None else int(count)
    if ((state._last_tick is not None and tick < state._last_tick)
            or (count is not None and state._last_play_count is not None
                and count < state._last_play_count)):
        state.reset()
    state._last_tick, state._last_play_count = tick, count

    known: dict[str, None] = {}
    charges: dict[str, int] = {}
    needs: dict[str, int] = {}
    seen_counts = obs.get("enemy_seen_evolution", ())
    seen_needs = obs.get("enemy_seen_evolution_need", ())
    for index, vocab_id in enumerate(obs.get("enemy_seen", ())):
        name = names.resolve(vocab_id)
        if name is None:
            continue
        known[name] = None
        need = int(_item(seen_needs, index, 0))
        charge = int(_item(seen_counts, index, -1))
        if need > 0 and charge >= 0:
            charges[name] = charge
            needs[name] = need

    play_flags = obs.get("enemy_play_flags", ())
    ages = obs.get("enemy_play_ticks", ())
    shown = obs.schema.play_flags["card_shown"]
    for index, vocab_id in enumerate(obs.get("enemy_play_card", ())):
        if count is not None:
            ordinal = count - index
            if ordinal <= 0:
                break
        else:
            age = int(_item(ages, index, 0))
            if age <= 0:
                continue
            ordinal = tick - age
        if ordinal in state._plays and state._plays[ordinal] is not None:
            continue
        # Keep a gap for an unrevealed tunnel or an unmapped play: dropping it
        # from the four-play window would imply a hand the seat cannot know.
        state._plays[ordinal] = (
            names.resolve(vocab_id) if _item(play_flags, index, 0) & shown else None
        )

    ordered = tuple(card for _, card in sorted(state._plays.items()))
    play_log = tuple(card for card in ordered if card is not None)
    for card in play_log:
        known.setdefault(card, None)
    if count is not None:
        window = tuple(state._plays.get(i) for i in range(max(1, count - 3), count + 1))
    else:
        window = ordered[-4:]
    visible = tuple(card for card in window if card is not None)
    window_unique = len(visible) == 4 and len(set(visible)) == 4
    hand = (
        tuple(card for card in known if card not in visible)
        if len(known) == 8 and window_unique else None
    )
    excluded = (
        tuple(card for card in visible if visible.count(card) == 1)
        if len(window) == len(visible) else ()
    )
    ready = tuple(card for card in known if card in needs and charges[card] >= needs[card])
    return CycleState(
        known_cards=tuple(known),
        play_log=play_log,
        hand=hand,
        hand_excluded=excluded,
        unseen_count=max(0, 8 - len(known)),
        evolution_charges=charges,
        evolution_ready=ready,
        ready_in_hand=tuple(card for card in (hand or ()) if card in ready),
        broken=hand is None and (len(known) > 8 or (len(window) == 4 and not window_unique)),
    )


def _elixir(value, scale: int) -> float:
    return max(0.0, min(10.0, float(value) / scale))


def convert_observation(observation, schema, names: NameMap, state: SeatState) -> GameState:
    """Read a flat single-seat v4 row with ``schema`` (or a decoded field mapping).

    Only ``state`` and ``names.unknown_counts`` are changed. A ``SeatState``
    must not be shared between seats. Elixir is crforge's seat-visible count,
    not the opposing seat's real gauge; the estimate forms a point interval.
    """
    if getattr(schema, "version", 4) != 4:
        raise ValueError("sim_state requires crforge schema v4")
    obs = _Observation(observation, schema)
    scale = schema.scales.get("elixir_scale", 10_000)
    tick = int(obs.get("tick", 0))
    elapsed = max(0.0, float(obs.get("time_ms", tick * schema.scales.get("ms_per_tick", 50))) / 1000)
    overtime = bool(obs.get("overtime", is_overtime(elapsed)))
    enemy_count = obs.get("enemy_elixir", -1)
    if enemy_count < 0:
        interval = ElixirInterval(0.0, 10.0)
    else:
        enemy = _elixir(enemy_count, scale)
        interval = ElixirInterval(enemy, enemy)
    deck_ids = tuple(int(card) for card in obs.get("deck", ()))
    # The yes-delay action mask uses spendable elixir after outstanding plays.
    own_count = obs.get("elixir", 0) - obs.get("elixir_reserved", 0)
    hand, next_card = _hand(obs, names, deck_ids)
    return GameState(
        elapsed_s=elapsed,
        phase=multiplier(elapsed),
        own_elixir=_elixir(own_count, scale),
        hand=hand,
        opponent_elixir=interval,
        opponent_cycle=_cycle(obs, names, state, tick),
        # crforge's section clock is not FirstLight's whole-match clock.
        time_left_s=None,
        overtime=overtime,
        next_card=next_card,
        units=_unit_states(obs, names),
        towers=_towers(obs),
        screen="battle" if obs.get("result", 0) == 0 else "non_battle",
        own_deck=tuple(name for vocab_id in deck_ids if (name := names.resolve(vocab_id)) is not None),
    )
