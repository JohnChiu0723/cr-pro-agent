"""Seeded, episode-local perception errors on a policy's GameState view."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from random import Random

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


@dataclass(frozen=True)
class NoiseConfig:
    unit_miss_prob: float = 0.05
    burst_start_prob: float = 0.018
    burst_min_frames: int = 2
    burst_max_frames: int = 4
    position_std_tiles: float = 0.22
    unit_label_error_prob: float = 0.018
    # Errors that last as long as the unit does: never seen, or always taken for another one.
    unit_lost_prob: float = 0.
    unit_mistaken_prob: float = 0.
    # Own cards the detector is bad at: name, chance it never sees the unit, mean seconds until it does otherwise.
    own_unseen: tuple[tuple[str, float, float], ...] = ()
    confusion_groups: tuple[tuple[str, ...], ...] = _CONFUSIONS
    unit_hp_missing_prob: float = 0.12
    # The live tracker keeps showing a unit where it was last seen for this long after it is gone.
    unit_ghost_s: float = 0.
    enemy_elixir_drift_std_per_sqrt_second: float = 0.11
    enemy_elixir_max_bias: float = 1.8
    # Live play charges an opponent's card only once it is recognized, up to this many seconds late, or never.
    enemy_play_delay_s: float = 0.
    enemy_play_lapse_prob: float = 0.
    hand_slot_missing_prob: float = 0.015
    tower_hp_std_ratio: float = 0.009

    @classmethod
    def live(cls) -> NoiseConfig:
        """From live matches up to 2026-12-24.

        A recognized unit drops out of 0.6% of frames, far less than the defaults assume. In 21
        matches that evening own units were almost always recognized within 12 seconds (musketeer,
        giant, skeletons and minions: all but 4 of 260), except the valkyrie (14 of 73 never) and
        the goblin cage (29 of 68 never). Of 48 enemy units seen three times or more, 2 had the
        wrong name. The opponent's elixir, checked by hand in three matches, was off
        by 0.5, 0.8 and 1.4 on average, always too high: a play is charged 0 to 2 seconds late, and
        now and then one is missed. These settings give 1.0, and 73% within 0.3 against 76% live.
        """
        return cls(unit_miss_prob=.004, burst_start_prob=.001, unit_label_error_prob=.002,
                   unit_lost_prob=.015, unit_mistaken_prob=.04, unit_hp_missing_prob=.02,
                   own_unseen=(("valkyrie", .19, 2.5), ("goblin_cage", .43, 1.3)),
                   enemy_elixir_drift_std_per_sqrt_second=0, enemy_elixir_max_bias=0,
                   enemy_play_delay_s=2., enemy_play_lapse_prob=.02)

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
            self.enemy_play_lapse_prob, *(never for _, never, _ in self.own_unseen),
        )
        scales = (
            *(late for _, _, late in self.own_unseen),
            self.position_std_tiles, self.enemy_elixir_drift_std_per_sqrt_second,
            self.enemy_elixir_max_bias, self.tower_hp_std_ratio, self.enemy_play_delay_s, self.unit_ghost_s,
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
        self._own_unseen = {name: (never, late) for name, never, late in config.own_unseen}
        self._seen_from: dict[tuple[str, int], float] = {}  # when the detector starts to see an own unit
        self._fate: dict[tuple[str, int], str | None] = {}  # a lasting error: "" unseen, or the wrong name
        self._shown: dict[tuple[str, int], tuple[UnitState, float]] = {}  # last view of a unit, and when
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

    def _unseen(self, unit: UnitState, elapsed: float) -> bool:
        """Whether this own unit is of a card the detector is bad at and has not been seen yet."""
        if unit.side != "ally" or unit.name not in self._own_unseen or unit.track_id is None or unit.track_id < 0:
            return False
        key = unit.name, unit.track_id
        if key not in self._seen_from:
            never, late = self._own_unseen[unit.name]
            hidden = self._rng.random() < never
            self._seen_from[key] = float("inf") if hidden else elapsed + late * self._rng.expovariate(1)
        return elapsed < self._seen_from[key]

    def _ghosts(self, units, visible, elapsed: float) -> list[UnitState]:
        """Units that are gone but still shown where they were last seen. Nearly dead ones go at once."""
        self._shown.update({(unit.side, unit.track_id): (unit, elapsed) for unit in visible
                            if unit.track_id is not None and unit.track_id >= 0})
        alive = {(unit.side, unit.track_id) for unit in units}
        self._shown = {key: (unit, seen) for key, (unit, seen) in self._shown.items()
                       if key in alive or elapsed - seen <= self.config.unit_ghost_s
                       and (unit.hp_ratio is None or unit.hp_ratio > .25)}
        return [unit for key, (unit, _) in self._shown.items() if key not in alive]

    def _units(self, units: tuple[UnitState, ...], elapsed: float) -> tuple[UnitState, ...]:
        config, rng = self.config, self._rng
        old, self._remaining = self._remaining, {}
        visible = []
        for unit in units:
            if self._own_unseen and self._unseen(unit, elapsed):
                continue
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
            name = fate or unit.name
            alternatives = self._confusions.get(name)
            if alternatives and not unit.evolved and rng.random() < config.unit_label_error_prob:
                name = rng.choice(alternatives)
            hp = None if rng.random() < config.unit_hp_missing_prob else unit.hp_ratio
            visible.append(replace(unit, x=x, y=y, name=name, hp_ratio=hp))
        if config.unit_ghost_s:
            visible += self._ghosts(units, visible, elapsed)
        return tuple(visible)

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
            state, units=self._units(state.units, elapsed), hand=hand, opponent_elixir=interval,
            towers={name: self._tower(tower) for name, tower in state.towers.items()},
        )
