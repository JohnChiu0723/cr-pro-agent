"""反應時間、拖曳軌跡與卡槽鎖。落點抖動發生在螢幕像素，不改競技場上的亞格決策。"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class TouchSample:
    t_s: float
    x: float
    y: float
    pressed: bool


@dataclass(frozen=True)
class Gesture:
    mode: str
    slot: int
    reaction_s: float
    samples: tuple[TouchSample, ...]


def after_waiting(gesture: Gesture, waited_s: float) -> Gesture:
    """反應時間從看到畫面那一刻起算。算出牌已經花掉的時間不再等一次，手勢本身不變。"""
    skip = min(max(0.0, waited_s), gesture.reaction_s)
    if not skip:
        return gesture
    return replace(gesture, samples=tuple(replace(sample, t_s=sample.t_s - skip) for sample in gesture.samples))


def clamp_jitter(jx: float, jy: float, limit: float = 4.0) -> tuple[float, float]:
    radius = math.hypot(jx, jy)
    if radius <= limit or radius == 0:
        return jx, jy
    scale = limit / radius
    return jx * scale, jy * scale


def cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    u: float,
) -> tuple[float, float]:
    remain = 1.0 - u
    x = (
        remain**3 * p0[0]
        + 3 * remain**2 * u * p1[0]
        + 3 * remain * u**2 * p2[0]
        + u**3 * p3[0]
    )
    y = (
        remain**3 * p0[1]
        + 3 * remain**2 * u * p1[1]
        + 3 * remain * u**2 * p2[1]
        + u**3 * p3[1]
    )
    return x, y


class Humanizer:
    def __init__(
        self,
        rng: random.Random | None = None,
        *,
        drag_probability: float = 0.45,
        max_lock_s: float = 1.5,
        clock=time.monotonic,
    ) -> None:
        self.rng = rng or random.Random()
        self.drag_probability = drag_probability
        self.max_lock_s = max_lock_s
        self.clock = clock
        self._locks: dict[int, tuple[tuple, float]] = {}

    def sample_reaction(self, complexity: float) -> float:
        """對數常態，中位數約 210ms。複雜度 0..1 再往後推，最多約 80ms。"""
        level = min(1.0, max(0.0, complexity))
        base = self.rng.lognormvariate(math.log(0.21), 0.13)
        return max(0.08, base + level * 0.08)

    def observe_hud(
        self,
        elixir: float,
        hand: tuple[str | None, ...],
        now_s: float | None = None,
    ) -> None:
        signature = _signature(elixir, hand)
        now = self.clock() if now_s is None else now_s
        stale = []
        for slot, (previous, locked_at) in self._locks.items():
            if previous != signature or now - locked_at >= self.max_lock_s:
                stale.append(slot)
        for slot in stale:
            del self._locks[slot]

    def plan(
        self,
        command,
        slot_xy: tuple[float, float],
        target_xy: tuple[float, float],
        elixir: float,
        hand: tuple[str | None, ...],
        *,
        complexity: float = 0.0,
        mode: str | None = None,
        now_s: float | None = None,
    ) -> Gesture | None:
        if command.kind != "play" or command.card_slot is None:
            return None
        now = self.clock() if now_s is None else now_s
        self.observe_hud(elixir, hand, now)
        if command.card_slot in self._locks:
            return None
        reaction = self.sample_reaction(complexity)
        if getattr(command, "is_drag", False) or mode == "drag":
            chosen = "drag"
        else:
            chosen = mode or ("drag" if self.rng.random() < self.drag_probability else "tap_tap")
        jx, jy = clamp_jitter(self.rng.gauss(0.0, 1.7), self.rng.gauss(0.0, 1.7))
        end = (target_xy[0] + jx, target_xy[1] + jy)
        if chosen == "drag":
            samples = self._drag(slot_xy, end, reaction)
        else:
            samples = self._taps(slot_xy, end, reaction)
        self._locks[command.card_slot] = (_signature(elixir, hand), now)
        return Gesture(chosen, command.card_slot, reaction, tuple(samples))

    def tap(self, xy: tuple[float, float], *, complexity: float = 0.0, reaction_s: float | None = None) -> Gesture:
        """單點一個按鈕，例如英雄技能。"""
        reaction = self.sample_reaction(complexity) if reaction_s is None else reaction_s
        jx, jy = clamp_jitter(self.rng.gauss(0.0, 1.7), self.rng.gauss(0.0, 1.7))
        x, y = xy[0] + jx, xy[1] + jy
        return Gesture("tap", -1, reaction, (
            TouchSample(reaction, x, y, True), TouchSample(reaction + self._hold(), x, y, False)))

    def _hold(self) -> float:
        return self.rng.uniform(0.045, 0.115)

    def _taps(self, slot_xy, end, reaction: float) -> list[TouchSample]:
        first = self._hold()
        gap = self.rng.uniform(0.03, 0.08)
        second = self._hold()
        down = reaction
        up = down + first
        down2 = up + gap
        return [
            TouchSample(down, slot_xy[0], slot_xy[1], True),
            TouchSample(up, slot_xy[0], slot_xy[1], False),
            TouchSample(down2, end[0], end[1], True),
            TouchSample(down2 + second, end[0], end[1], False),
        ]

    def _drag(self, slot_xy, end, reaction: float) -> list[TouchSample]:
        duration = self._hold()
        controls = _controls(self.rng, slot_xy, end)
        steps = 5
        samples = []
        for index in range(steps):
            u = index / (steps - 1)
            x, y = cubic_bezier(slot_xy, controls[0], controls[1], end, u)
            samples.append(TouchSample(reaction + duration * u, x, y, True))
        release_at = samples[-1].t_s
        samples[-1] = TouchSample(release_at - 0.001, samples[-1].x, samples[-1].y, True)
        samples.append(TouchSample(release_at, end[0], end[1], False))
        return samples


def _signature(elixir: float, hand: tuple[str | None, ...]) -> tuple:
    return (round(float(elixir), 1), tuple(hand))


def _controls(rng: random.Random, start, end) -> tuple[tuple[float, float], tuple[float, float]]:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy) or 1.0
    px, py = -dy / length, dx / length
    off1 = rng.uniform(-0.12, 0.12) * length
    off2 = rng.uniform(-0.12, 0.12) * length
    first = (start[0] + dx * 0.33 + px * off1, start[1] + dy * 0.33 + py * off1)
    second = (start[0] + dx * 0.66 + px * off2, start[1] + dy * 0.66 + py * off2)
    return first, second
