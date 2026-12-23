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
    confusion_groups: tuple[tuple[str, ...], ...] = _CONFUSIONS
    unit_hp_missing_prob: float = 0.12
    enemy_elixir_drift_std_per_sqrt_second: float = 0.11
    enemy_elixir_max_bias: float = 1.8
    enemy_elixir_min_bias: float | None = None  # None: as far below as above
    hand_slot_missing_prob: float = 0.015
    tower_hp_std_ratio: float = 0.009

    @classmethod
    def live(cls) -> NoiseConfig:
        """From 14 live matches up to 2026-12-24.

        A recognized unit drops out of 0.6% of frames, far less than the defaults assume, but
        about one played unit in eight was never recognized as itself near where it was put
        (minions 7 of 60, giant 6 of 48, knight 6 of 51, musketeer 0 of 45; archers and
        mini P.E.K.K.A. were worse). The opponent's elixir, checked by hand in three matches,
        was 0.9 to 1.7 off on average and mostly too high, because a missed play is never charged.
        """
        return cls(unit_miss_prob=.004, burst_start_prob=.001, unit_label_error_prob=.002,
                   unit_lost_prob=.06, unit_mistaken_prob=.08, unit_hp_missing_prob=.02,
                   enemy_elixir_drift_std_per_sqrt_second=.25, enemy_elixir_min_bias=-1., enemy_elixir_max_bias=3.)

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
        )
        scales = (
            self.position_std_tiles, self.enemy_elixir_drift_std_per_sqrt_second,
            self.enemy_elixir_max_bias, self.tower_hp_std_ratio,
        )
        if not all(0 <= value <= 1 for value in probabilities):
            raise ValueError("noise probabilities must be in [0, 1]")
        if not all(isfinite(value) and value >= 0 for value in scales):
            raise ValueError("noise scales must be finite and nonnegative")
        if self.enemy_elixir_min_bias is not None and not -10 <= self.enemy_elixir_min_bias <= 0:
            raise ValueError("the lowest elixir bias must be between -10 and 0")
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
        self._last_elapsed: float | None = None
        self._elixir_bias = 0.0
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

    def _units(self, units: tuple[UnitState, ...]) -> tuple[UnitState, ...]:
        config, rng = self.config, self._rng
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
            name = fate or unit.name
            alternatives = self._confusions.get(name)
            if alternatives and not unit.evolved and rng.random() < config.unit_label_error_prob:
                name = rng.choice(alternatives)
            hp = None if rng.random() < config.unit_hp_missing_prob else unit.hp_ratio
            visible.append(replace(unit, x=x, y=y, name=name, hp_ratio=hp))
        return tuple(visible)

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
                    -config.enemy_elixir_max_bias if config.enemy_elixir_min_bias is None
                    else config.enemy_elixir_min_bias, config.enemy_elixir_max_bias,
                )
        self._last_elapsed = elapsed
        interval = state.opponent_elixir
        # Saturating a completely unknown interval would invent information.
        if (interval.low, interval.high) != (0, 10):
            interval = replace(
                interval, low=_clamp(interval.low + self._elixir_bias, 0, 10),
                high=_clamp(interval.high + self._elixir_bias, 0, 10),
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
