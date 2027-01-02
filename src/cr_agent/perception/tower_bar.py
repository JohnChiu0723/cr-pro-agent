"""Read tower health bars from 1280×720 RGB frames without live I/O."""

from dataclasses import dataclass

import numpy as np


# Half-open bounds of the slot interior, in screenshot coordinates.
_BARS = {
    "ally_left": (146, 223, 793, 796),
    "ally_right": (523, 600, 793, 796),
    "ally_king": (322, 428, 965, 968),
    "enemy_left": (145, 222, 195, 198),
    "enemy_right": (523, 600, 195, 198),
    "enemy_king": (322, 428, 46, 49),
}
_MAX_DY, _MAX_DX = 10, 6
# Some enemy tower skins are tall and push the bar 20 to 58 rows up (the helmet
# towers are the tallest seen). Together with the search above, these shifts
# reach 66 rows.
_TALL_SHIFTS = (-20, -36, -56)
_TALL_FRAMES = 3
_TALL_MIN_RATIO = 0.5
_EMPTY = 0.02
_EDGE_SLOT = 2  # Outline pixels beside a bar's left end that pass for empty slot.
_OFFSETS = sorted(
    (
        (dy, dx)
        for dy in (0, *(sign * i for i in range(2, 11) for sign in (-1, 1)))
        for dx in (0, -3, 3, -6, 6)
        if dy or dx
    ),
    key=lambda offset: abs(offset[0]) + abs(offset[1]),
)
_SHIFT_Y, _SHIFT_X = np.asarray(_OFFSETS, dtype=np.intp).T
_SHIFT_Y += _MAX_DY
_SHIFT_X += _MAX_DX

# The look of a king's tower moves his bar: 29 to 56 rows down in 30 matches. Its
# gold frame is always the same, so find that first.
_KING_AREA = {"ally_king": (945, 1000), "enemy_king": (8, 90)}
# From one gold line to the other, and from a line to the half of the bar next to it.
_KING_FRAME = slice(18, 22)
_KING_HALF = slice(5, 10)
_KING_FREE_END = slice(78, 103)  # The health number never reaches this part.


def _classify(band: np.ndarray, ally: bool) -> tuple[np.ndarray, np.ndarray]:
    # Signed channels preserve negative differences in the prototype's tests.
    r, g, b = band.transpose(2, 0, 1).astype(np.int16, order="C")
    flash = (r > 180) & (g > 180) & (b > 180)
    if ally:
        diff = b - r
        fill = (b > 180) & (diff > 80)
    else:
        diff = r - g
        # A hit fades the red through pale pink before it reaches white.
        # The orange placement tint turns bare ground red enough to pass for a
        # full bar, but there blue stays below green.
        fill = (r > 190) & (b > 60) & (((diff > 90) & (b > g)) | ((g > 100) & (b > 140)))

    if ally:
        slot = (90 < b) & (b < 150) & (r < 95) & (diff > 25)
    else:
        slot = (70 < r) & (r < 130) & (g < 75) & (b < 100) & (diff > 25)
    return fill | flash, slot


def _majority(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (a & b) | ((a | b) & c)


def _prefix(values: np.ndarray) -> np.ndarray:
    prefix = np.empty((*values.shape[:-1], values.shape[-1] + 1), dtype=np.int16)
    prefix[..., 0] = 0
    values.cumsum(axis=-1, dtype=np.int16, out=prefix[..., 1:])
    return prefix


def _boundary_costs(fill: np.ndarray) -> np.ndarray:
    # At k=0 every fill pixel is an error. Moving the split right
    # removes one error for fill and adds one error for non-fill.
    prefix = _prefix(fill)
    return np.arange(prefix.shape[-1], dtype=np.int16) - 2 * prefix + prefix[..., -1:]


def _consistent(rows: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Every row must fit the voted boundary, allowing for a few digit pixels."""
    at_k = np.take_along_axis(_boundary_costs(rows), np.asarray(k)[..., None, None], axis=-1)
    return 100 * at_k[..., 0].max(axis=-1) <= 12 * rows.shape[-1]


def _from_edge(voted: np.ndarray, slot: np.ndarray) -> bool:
    """Whether the fill starts at the slot's left edge. Both rows start a few columns before it.

    The health number is white like a bar being hit, so on a nearly dead tower its
    rows look like a short bar. But empty slot shows to the left of the number.
    """
    return bool(np.count_nonzero(slot[:voted.argmax()] & ~voted[:voted.argmax()]) <= _EDGE_SLOT)


def _shifted_boundary(
    image_rgb: np.ndarray, x0: int, x1: int, y0: int, y1: int, ally: bool
) -> int | None:
    # Classify the search area once. Prefix sums on the voted masks let us
    # reject low-coverage offsets before materializing their three-row bands.
    fill, slot = _classify(
        image_rgb[y0 - _MAX_DY:y1 + _MAX_DY, x0 - _MAX_DX:x1 + _MAX_DX], ally
    )
    voted = _majority(fill[:-2], fill[1:-1], fill[2:])
    voted_slot = _majority(slot[:-2], slot[1:-1], slot[2:])
    coverage = _prefix(voted | voted_slot)
    n = x1 - x0
    count = coverage[_SHIFT_Y, _SHIFT_X + n] - coverage[_SHIFT_Y, _SHIFT_X]
    enough = 10 * count >= 9 * n
    if not enough.any():
        return None

    ys = _SHIFT_Y[enough]
    xs = _SHIFT_X[enough, None] + np.arange(n)
    costs = _boundary_costs(voted[ys[:, None], xs])
    good = np.flatnonzero(10 * costs.min(axis=-1) <= n)
    if not good.size:
        return None

    rows = ys[good, None, None] + np.arange(3)[None, :, None]
    cols = xs[good, None, :]
    row_fill = fill[rows, cols]
    # An unclassified row has no boundary. Its all-false fill mask would
    # otherwise yield k=0 and agree with two slot-colored outline rows.
    has_evidence = (row_fill | slot[rows, cols]).any(axis=-1).all(axis=-1)
    valid = np.flatnonzero(has_evidence & _consistent(row_fill, costs[good].argmin(axis=-1)))
    if not valid.size:
        return None
    # The dark outline under a bar passes for an empty slot. Seasonal towers put
    # the bar several rows higher, so believe "empty" only when no offset fills.
    found = costs[good[valid]].argmin(axis=-1)
    for k, y in zip(found, ys[good[valid]]):
        if k and _from_edge(voted[y], voted_slot[y]):
            return int(k)
    return None if found.all() else 0


def _king_boundary(area: np.ndarray, ally: bool) -> int | None:
    """Filled columns of a king's bar, or None when its whole gold frame is not in sight."""
    # The health number covers the upper gold line of the opponent's bar and the
    # lower one of ours. Read from the other line, and turn the opponent's bar over.
    if not ally:
        area = area[::-1]
    r, g, b = area.transpose(2, 0, 1).astype(np.int16, order="C")
    gold = (r > 205) & (g > 160) & (b < 135) & (r - b > 110)
    n = area.shape[1]
    for y in np.flatnonzero(10 * np.count_nonzero(gold, axis=1) >= 9 * n):
        other = gold[y:][_KING_FRAME, _KING_FREE_END]
        if not other.size or 10 * np.count_nonzero(other, axis=1).max() < 8 * other.shape[1]:
            continue
        red, green, blue = r[y:][_KING_HALF], g[y:][_KING_HALF], b[y:][_KING_HALF]
        flash = (red > 180) & (green > 180) & (blue > 180)
        if ally:
            fill = (blue > 180) & (blue - red > 80)
        else:
            fill = (red > 185) & (red - green > 90) & (blue > 50)
        # Holding a card tints the opponent's half, so the empty brown part turns red.
        slot = (55 <= red) & (red <= 185) & (30 <= green) & (green <= 110) & (blue <= 105) & (red - blue >= 15)
        voted = np.median(fill | flash, axis=0) > 0
        if 10 * np.count_nonzero(voted | (np.median(slot, axis=0) > 0)) < 9 * n:
            continue
        costs = _boundary_costs(voted)
        if 10 * costs.min() <= n:
            return int(costs.argmin())
    return None


def tower_bar_ratio(image_rgb: np.ndarray, name: str, shift: int = 0) -> float | None:
    """Return one visible tower's health ratio, or None for no reliable bar."""
    x0, x1, y0, y1 = _BARS[name]
    y0, y1 = y0 + shift, y1 + shift
    if image_rgb.shape != (1280, 720, 3) or image_rgb.dtype != np.uint8:
        return None

    ally = name.startswith("ally")
    if name in _KING_AREA:
        k = _king_boundary(image_rgb[slice(*_KING_AREA[name]), x0:x1], ally)
        return None if k is None else _EMPTY if k == 0 else (k + 3) / (x1 - x0 + 3)
    fill, slot = _classify(image_rgb[y0:y1, x0:x1], ally)
    voted = _majority(*fill)
    voted_slot = _majority(*slot)
    n = x1 - x0
    k = None
    if 10 * np.count_nonzero(voted | voted_slot) >= 9 * n:
        costs = _boundary_costs(voted)
        if 10 * costs.min() <= n and (fill | slot).any(axis=-1).all() and _consistent(fill, costs.argmin()):
            k = int(costs.argmin())
            if k:
                edge = _classify(image_rgb[y0:y1, x0 - _MAX_DX:x1], ally)
                if not _from_edge(_majority(*edge[0]), _majority(*edge[1])):
                    k = None
    if not k:
        shifted = _shifted_boundary(image_rgb, x0, x1, y0, y1, ally)
        k = k if shifted is None else shifted
    if k is None:
        return None
    # The crown covers up to three columns of possible fill.
    return _EMPTY if k == 0 else (k + 3) / (n + 3)


def _has_red(image_rgb: np.ndarray, name: str, shift: int) -> bool:
    """White counts as a bar being hit, so an emote's speech bubble reads as a full bar."""
    x0, x1, y0, y1 = _BARS[name]
    band = image_rgb[y0 + shift - _MAX_DY:y1 + shift + _MAX_DY, x0:x1].astype(np.int16)
    red = (band[..., 0] > 190) & (band[..., 0] - band[..., 1] > 90)
    return 2 * np.count_nonzero(red) >= 3 * (x1 - x0)


_FALL_S, _FALL_HEALTHY_S = 1.5, 3.0
_LOW_RATIO = 0.15
# An emote's bubble covers a bar for up to 2.7 seconds and its dark outline reads as
# an empty bar. A healthy tower must look empty for longer than that.
_EMPTY_S = 3.0
_AFTER_EMPTY_S = 1.0  # The bubble fades out too, so it must be gone this long.
_MIN_MISSING = 3  # One slow frame must not count as a long absence.


@dataclass(slots=True)
class _TowerState:
    value: float | None = None
    last_seen: float | None = None
    fallen: bool = False
    missing: int = 0
    streak: int = 0  # Negative for drops, positive for increases or recovery.
    empty_since: float | None = None  # When a healthy tower first looked empty,
    last_empty: float | None = None  # and when it last did.

    def update(self, elapsed_s: float, reading: float | None, *, king: bool) -> float | None:
        healthy = self.value is not None and self.value >= _LOW_RATIO
        if reading == _EMPTY and healthy and not self.fallen:
            if self.empty_since is None:
                self.empty_since = elapsed_s
            self.last_empty = elapsed_s
            if elapsed_s < self.empty_since + _EMPTY_S:
                # Leave last_seen alone: a tower that goes down now must not be noticed later.
                self.streak = self.missing = 0
                return self.value
            self.value, self.last_seen, self.missing = reading, elapsed_s, 0
            self.empty_since = self.last_empty = None
            return reading
        if reading is not None:
            self.empty_since = self.last_empty = None

        if reading is None:
            self.streak = 0
            self.missing += 1
            if self.missing >= _MIN_MISSING:
                self.empty_since = None
            if self.last_empty is not None and elapsed_s < self.last_empty + _AFTER_EMPTY_S:
                return 0.0 if self.fallen else self.value
            if not king and self.last_seen is not None and self.missing >= _MIN_MISSING:
                # Our own card label can cover a healthy tower's bar for almost two
                # seconds. A tower that was nearly dead needs less doubt.
                low = self.value is not None and self.value <= _LOW_RATIO
                if elapsed_s >= self.last_seen + (_FALL_S if low else _FALL_HEALTHY_S):
                    self.fallen = True
            return 0.0 if self.fallen else self.value

        # A visible bar ends the absence even if the value needs confirmation.
        self.last_seen = elapsed_s
        self.missing = 0
        if self.fallen:
            self.streak += 1
            if self.streak < 5:
                return 0.0
            self.fallen = False
        elif self.value is not None:
            if reading >= self.value + 0.03:
                self.streak = max(0, self.streak) + 1
                if self.streak < 3:
                    return self.value
            elif self.value - reading > 0.5:
                self.streak = min(0, self.streak) - 1
                if self.streak > -2:
                    return self.value

        self.value = reading
        self.streak = 0
        return reading


class TowerBarTracker:
    """Smooth transient readings and track prolonged princess-bar absence."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._elapsed_s: float | None = None
        self._towers = {name: _TowerState() for name in _BARS}
        # Rows to move each bar by, and the tall-skin shift now being confirmed.
        self._shift = {name: 0 for name in _BARS}
        self._candidate: dict[str, tuple[int, int]] = {}

    def update(self, elapsed_s: float, image_rgb: np.ndarray) -> dict[str, float | None]:
        if self._elapsed_s is not None and elapsed_s < self._elapsed_s:
            self.reset()
        self._elapsed_s = elapsed_s
        return {
            name: state.update(elapsed_s, self._read(image_rgb, name, state), king=name.endswith("king"))
            for name, state in self._towers.items()
        }

    def _read(self, image_rgb: np.ndarray, name: str, state: _TowerState) -> float | None:
        ratio = tower_bar_ratio(image_rgb, name, self._shift[name])
        if state.value is None and ratio == _EMPTY and not name.endswith("king"):
            # Every bar starts full. An empty one that was never seen with health is
            # the shadow under a taller skin's bar, and believing it hides that skin.
            ratio = None
        if ratio is not None or state.value is not None or name not in ("enemy_left", "enemy_right"):
            self._candidate.pop(name, None)
            return ratio
        # Never read in this battle: the skin may be a tall one. Bars start full,
        # so a short one up there is something else.
        for shift in _TALL_SHIFTS:
            ratio = tower_bar_ratio(image_rgb, name, shift)
            if ratio is not None and ratio >= _TALL_MIN_RATIO and _has_red(image_rgb, name, shift):
                last, count = self._candidate.get(name, (shift, 0))
                count = count + 1 if last == shift else 1
                self._candidate[name] = (shift, count)
                if count < _TALL_FRAMES:
                    return None
                self._shift[name] = shift
                return ratio
        self._candidate.pop(name, None)
        return None
