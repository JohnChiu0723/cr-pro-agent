"""Seeded, episode-local perception errors on a policy's GameState view."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from random import Random

from cr_agent.policy import spell_view
from cr_agent.state.schemas import CardSlot, GameState, TowerState, UnitState


# Within-class mistakes keep the observed air/building metadata meaningful.
_CONFUSIONS = (
    ("giant", "royal_giant", "goblin_giant"),
    ("knight", "mini_pekka", "valkyrie"),
    ("archers", "musketeer", "firecracker"),
    ("goblins", "spear_goblins", "dart_goblin"),
    ("minions", "mega_minion", "bats"),
    ("baby_dragon", "inferno_dragon", "electro_dragon", "skeleton_dragons"),
    ("cannon", "tesla", "inferno_tower", "bomb_tower"),
)

# What live play makes of card spells, from the 92 matches up to 2026-12-27. The detector has no class for the first
# three. The next three were almost never seen before they landed: an enemy fireball once in 22 looks that show
# one in the air. The share of casts seen at all was not counted; one in five also keeps the policy used to them.
_NEVER_READ = frozenset({"void", "vines", "goblin_curse"})
_HARD_TO_READ = frozenset({"fireball", "rocket", "arrows"})
_HARD_LOST, _FLYING_LOST = .8, .2
# Left after correcting for the height of a flight; an estimate.
_FLIGHT_OFFSET_STD_TILES = 1.


@dataclass(frozen=True)
class NoiseConfig:
    unit_miss_prob: float = 0.05
    burst_start_prob: float = 0.018
    burst_min_frames: int = 2
    burst_max_frames: int = 4
    position_std_tiles: float = 0.22
    # An error that stays the same for as long as the unit is there, on each axis.
    position_offset_std_tiles: float = 0.
    unit_label_error_prob: float = 0.018
    # Errors that last as long as the unit does: never seen, or always taken for another one.
    unit_lost_prob: float = 0.
    unit_mistaken_prob: float = 0.
    confusion_groups: tuple[tuple[str, ...], ...] = _CONFUSIONS
    unit_hp_missing_prob: float = 0.12
    # Per look, an enemy that is not there starts to be seen, for one look up to a second.
    unit_invented_prob: float = 0.
    # Card spells, for versions with the full view, are missed as often as in live play. Our own are known from the play.
    spells_as_live: bool = False
    enemy_elixir_drift_std_per_sqrt_second: float = 0.11
    enemy_elixir_max_bias: float = 1.8
    # Live play charges an opponent's card only once it is recognized, up to this many seconds late, or never.
    enemy_play_delay_s: float = 0.
    enemy_play_lapse_prob: float = 0.
    hand_slot_missing_prob: float = 0.015
    tower_hp_std_ratio: float = 0.009

    @classmethod
    def live(cls) -> NoiseConfig:
        """From 14 live matches up to 2026-12-24.

        A recognized unit drops out of 0.6% of frames, far less than the defaults assume, but
        about one played unit in eight was never recognized as itself near where it was put
        (minions 7 of 60, giant 6 of 48, knight 6 of 51, musketeer 0 of 45; archers and
        mini P.E.K.K.A. were worse). The opponent's elixir, checked by hand in three matches, was off
        by 0.5, 0.8 and 1.4 on average, always too high: a play is charged 0 to 2 seconds late, and
        now and then one is missed. These settings give 1.0, and 73% within 0.3 against 76% live.
        """
        return cls(unit_miss_prob=.004, burst_start_prob=.001, unit_label_error_prob=.002,
                   unit_lost_prob=.06, unit_mistaken_prob=.08, unit_hp_missing_prob=.02,
                   enemy_elixir_drift_std_per_sqrt_second=0, enemy_elixir_max_bias=0,
                   enemy_play_delay_s=2., enemy_play_lapse_prob=.02)

    @classmethod
    def measured(cls) -> NoiseConfig:
        """From 60 frames of 5 hog matches on 2026-12-26 (4 won), enemies counted by eye.

        13 of 140 enemies were missed (4.6 to 14.3%), 3 of the 127 others had a wrong name, 8 of 135
        readings were nobody. The median position error was .38 tiles, .32 per
        axis, which includes the error of reading the frames by eye; it belongs to the unit, for one
        that stands still moves only .01 (median) to .08 (90%) between looks. Followed units dropped
        out about 3 times in 100 looks, 44% of them for one look, 21% for two and 35% for longer.
        How long an invented unit lasts was not measured. The opponent's elixir is as in ``live``.
        """
        return replace(cls.live(), unit_miss_prob=.013, burst_start_prob=.017, burst_max_frames=5, unit_lost_prob=.025,
                       unit_mistaken_prob=.03, position_std_tiles=.03, position_offset_std_tiles=.32, unit_invented_prob=.05,
                       spells_as_live=True)

    @classmethod
    def disabled(cls) -> NoiseConfig:
        return cls(
            unit_miss_prob=0, burst_start_prob=0, position_std_tiles=0,
            unit_label_error_prob=0, unit_hp_missing_prob=0,
            enemy_elixir_drift_std_per_sqrt_second=0, enemy_elixir_max_bias=0,
            hand_slot_missing_prob=0, tower_hp_std_ratio=0,
        )

    def __post_init__(self) -> None:
        probabilities = (
            self.unit_miss_prob, self.burst_start_prob, self.unit_label_error_prob,
            self.unit_hp_missing_prob, self.hand_slot_missing_prob, self.unit_lost_prob, self.unit_mistaken_prob,
            self.unit_invented_prob, self.enemy_play_lapse_prob,
        )
        scales = (
            self.position_std_tiles, self.position_offset_std_tiles, self.enemy_elixir_drift_std_per_sqrt_second,
            self.enemy_elixir_max_bias, self.tower_hp_std_ratio, self.enemy_play_delay_s,
        )
        if not all(0 <= value <= 1 for value in probabilities):
            raise ValueError("noise probabilities must be in [0, 1]")
        if not all(isfinite(value) and value >= 0 for value in scales):
            raise ValueError("noise scales must be finite and nonnegative")
        if (
            not isinstance(self.burst_min_frames, int) or not isinstance(self.burst_max_frames, int)
            or not 2 <= self.burst_min_frames <= self.burst_max_frames
        ):
            raise ValueError("burst frame bounds must be integers with 2 <= min <= max")
        labels = [label for group in self.confusion_groups for label in group]
        if any(len(group) < 2 for group in self.confusion_groups) or len(labels) != len(set(labels)):
            raise ValueError("confusion groups must be disjoint and contain at least two labels")


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class VisionNoise:
    """Create one instance per noisy seat per episode; call in observation order.

    Only the returned view is noisy. Neither the engine nor the critic's clean
    input changes. Two instances with the same seed and input sequence agree.
    """

    def __init__(self, seed: int, config: NoiseConfig = NoiseConfig()) -> None:
        self.config = config
        self._rng = Random(seed)
        self._remaining: dict[tuple[str, int], int] = {}
        self._fate: dict[tuple[str, int], str | None] = {}  # a lasting error: "" unseen, or the wrong name
        self._offset: dict[tuple[str, int], tuple[float, float]] = {}
        self._flights: dict[tuple[str, object], tuple[float, float] | None] = {}  # enemy spells: None unseen, or the offset
        self._invented: list[list] = []  # units that are not there, and for how many more looks
        self._last_elapsed: float | None = None
        self._elixir_bias = 0.0
        self._enemy_elixir: float | None = None
        self._uncharged: list[tuple[float, float]] = []  # when an opponent's play is charged, and its cost
        self._confusions = {
            label: tuple(other for other in group if other != label)
            for group in config.confusion_groups for label in group
        }

    def _draw_fate(self, unit: UnitState) -> str | None:
        draw = self._rng.random()
        if draw < self.config.unit_lost_prob:
            return ""
        others = self._confusions.get(unit.name)
        if others and not unit.evolved and draw < self.config.unit_lost_prob + self.config.unit_mistaken_prob:
            return self._rng.choice(others)
        return None

    def _spells(self, units: tuple[UnitState, ...]) -> tuple[UnitState, ...]:
        """The units without the spells that live play would not see, enemy flights a little off."""
        rng, old, self._flights = self._rng, self._flights, {}
        visible = []
        for unit in units:
            if unit.category == spell_view.FLYING and unit.side == "enemy":
                key = (unit.name, unit.track_id)
                if key not in old:
                    lost = rng.random() < (_HARD_LOST if unit.name in _HARD_TO_READ else _FLYING_LOST)
                    old[key] = None if lost else (rng.gauss(0, _FLIGHT_OFFSET_STD_TILES), rng.gauss(0, _FLIGHT_OFFSET_STD_TILES))
                self._flights[key] = offset = old[key]
                if offset is None:
                    continue
                unit = replace(unit, x=_clamp(unit.x + offset[0], 0, 17.999999), y=_clamp(unit.y + offset[1], 0, 31.999999))
            # Live play tells a flight from an effect by its movement, which takes a second look.
            if unit.name in _NEVER_READ and spell_view.is_spell(unit) or unit.category == spell_view.FLYING and unit.velocity is None:
                continue
            visible.append(unit)
        return tuple(visible)

    def _units(self, units: tuple[UnitState, ...]) -> tuple[UnitState, ...]:
        config, rng = self.config, self._rng
        if config.spells_as_live:
            units = self._spells(units)
        old, self._remaining = self._remaining, {}
        visible = []
        for unit in units:
            key = None if unit.track_id is None or unit.track_id < 0 else (unit.side, unit.track_id)
            fate = None
            if key is not None and (config.unit_lost_prob or config.unit_mistaken_prob):
                if key not in self._fate:
                    self._fate[key] = self._draw_fate(unit)
                fate = self._fate[key]
                if fate == "":
                    continue
            if key is not None:
                remaining = old.get(key, 0)
                if not remaining and rng.random() < config.burst_start_prob:
                    remaining = rng.randint(config.burst_min_frames, config.burst_max_frames)
                if remaining:
                    if remaining > 1:
                        self._remaining[key] = remaining - 1
                    continue
            if rng.random() < config.unit_miss_prob:
                continue
            x, y = unit.x, unit.y
            if config.position_std_tiles:
                x = _clamp(x + rng.gauss(0, config.position_std_tiles), 0, 17.999999)
                y = _clamp(y + rng.gauss(0, config.position_std_tiles), 0, 31.999999)
            if key is not None and config.position_offset_std_tiles:
                if key not in self._offset:
                    self._offset[key] = tuple(rng.gauss(0, config.position_offset_std_tiles) for _ in range(2))
                x, y = _clamp(x + self._offset[key][0], 0, 17.999999), _clamp(y + self._offset[key][1], 0, 31.999999)
            name = fate or unit.name
            alternatives = self._confusions.get(name)
            if alternatives and not unit.evolved and rng.random() < config.unit_label_error_prob:
                name = rng.choice(alternatives)
            hp = None if rng.random() < config.unit_hp_missing_prob else unit.hp_ratio
            visible.append(replace(unit, x=x, y=y, name=name, hp_ratio=hp))
        return tuple(visible) + (self._inventions(units) if config.unit_invented_prob else ())

    def _inventions(self, units: tuple[UnitState, ...]) -> tuple[UnitState, ...]:
        """Copies of enemies on the board, somewhere else: a detector mistakes effects and scenery for troops."""
        rng = self._rng
        self._invented = [[unit, left - 1] for unit, left in self._invented if left > 1]
        enemies = [unit for unit in units if unit.side == "enemy" and not unit.evolved and not spell_view.is_spell(unit)]
        if enemies and rng.random() < self.config.unit_invented_prob:
            unit = replace(rng.choice(enemies), x=rng.uniform(1, 17), y=rng.uniform(2, 30), track_id=None, hp_ratio=None)
            self._invented.append([unit, rng.randint(1, 4)])
        return tuple(unit for unit, _ in self._invented)

    def _late_charges(self, elixir: float, elapsed: float) -> float:
        """How much the opponent still seems to have from plays that were not charged (yet)."""
        config, before = self.config, self._enemy_elixir
        self._enemy_elixir = elixir
        self._uncharged = [(due, cost) for due, cost in self._uncharged if due > elapsed]
        if before is not None and before - elixir > .5:
            lapse = self._rng.random() < config.enemy_play_lapse_prob
            due = float("inf") if lapse else elapsed + self._rng.uniform(0, config.enemy_play_delay_s)
            if due > elapsed:
                self._uncharged.append((due, before - elixir))
        # The estimate stops at ten elixir, so the true value catches up with it there.
        room = 10 - elixir - sum(cost for due, cost in self._uncharged if due != float("inf"))
        for i, (due, cost) in enumerate(self._uncharged):
            if due == float("inf"):
                self._uncharged[i] = (due, _clamp(cost, 0, max(0., room)))
                room -= self._uncharged[i][1]
        return sum(cost for _, cost in self._uncharged)

    def _tower(self, tower: TowerState) -> TowerState:
        std = self.config.tower_hp_std_ratio
        hp, ratio = tower.hp, tower.hp_ratio
        if not std or hp == 0 or ratio == 0 or (ratio is None and hp is None):
            return tower
        error = self._rng.gauss(0, std)
        if ratio is None:
            return replace(tower, hp=hp * max(0.000001, 1 + error))
        measured = _clamp(ratio + error, 0.000001, 1)
        return replace(tower, hp=None if hp is None else hp * measured / ratio, hp_ratio=measured)

    def __call__(self, state: GameState) -> GameState:
        if state.screen != "battle":
            return state
        config, rng = self.config, self._rng
        elapsed = state.elapsed_s
        if self._last_elapsed is not None:
            dt = elapsed - self._last_elapsed
            if dt < 0:
                raise ValueError("create a new VisionNoise instance for a new or rewound episode")
            if dt and config.enemy_elixir_drift_std_per_sqrt_second:
                self._elixir_bias = _clamp(
                    self._elixir_bias + rng.gauss(0, config.enemy_elixir_drift_std_per_sqrt_second * sqrt(dt)),
                    -config.enemy_elixir_max_bias, config.enemy_elixir_max_bias,
                )
        self._last_elapsed = elapsed
        interval = state.opponent_elixir
        # Saturating a completely unknown interval would invent information.
        if (interval.low, interval.high) != (0, 10):
            error = self._elixir_bias
            if config.enemy_play_delay_s or config.enemy_play_lapse_prob:
                error += self._late_charges(interval.high, elapsed)
            interval = replace(
                interval, low=_clamp(interval.low + error, 0, 10), high=_clamp(interval.high + error, 0, 10),
            )
        hand = tuple(
            CardSlot(slot.index, None, 0, False)
            if slot.name is not None and rng.random() < config.hand_slot_missing_prob else slot
            for slot in state.hand
        )
        return replace(
            state, units=self._units(state.units), hand=hand, opponent_elixir=interval,
            towers={name: self._tower(tower) for name, tower in state.towers.items()},
        )
