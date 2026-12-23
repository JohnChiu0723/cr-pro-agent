"""Opponent playing styles for collection and evaluation.

A style reuses the network output it is given and only redraws the opponent's
sampled command, so it costs no extra forward pass or video memory. The learner
is never styled. ``scripted`` is crforge's rule bot and ignores the network;
``past`` is an earlier version of the policy (see ``versions.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random

import torch

from cr_agent.policy.firstlight_v4.config import MATCH_SCALAR_NAMES

GRID_WIDTH, OWN_ROWS = 18, 15
SPELL_ROW = 28  # Only spells may target the enemy's back rows.
ELIXIR = MATCH_SCALAR_NAMES.index("own_elixir_over_10")
SELF, SCRIPTED, PAST = "self", "scripted", "past"


@dataclass(frozen=True)
class Style:
    """Biases are added to log probabilities before sampling again.

    ``row_bias`` is per arena row towards the enemy, measured from the seat's own
    back line, so a positive value pushes placements to the bridge.
    ``save_until`` makes the opponent hold cards below that much elixir.
    """

    gate_bias: float = 0.0
    row_bias: float = 0.0
    save_until: float = 0.0


STYLES = {
    # Plays as soon as it can, at the bridge.
    "rush": Style(gate_bias=1.5, row_bias=0.35),
    # Plays rarely and deep in its own half.
    "turtle": Style(gate_bias=-0.7, row_bias=-0.35),
    # Holds back until the bar is nearly full, so it always has an answer ready.
    "saver": Style(gate_bias=1.0, save_until=8.0),
}
NAMES = (SELF, PAST, *STYLES, SCRIPTED)


def parse_mix(items) -> dict[str, float]:
    """``["self=4", "rush=1"]`` to weights. Empty means plain self-play."""
    mix = {}
    for item in items or ():
        name, sep, weight = item.partition("=")
        if name not in NAMES or name in mix:
            raise ValueError(f"unknown or repeated opponent style {name!r}; choose from {', '.join(NAMES)}")
        try:
            value = float(weight) if sep else 1.0
        except ValueError:
            raise ValueError(f"bad weight in {item!r}") from None
        if not 0 <= value < float("inf"):
            raise ValueError(f"weight must be finite and nonnegative: {item!r}")
        mix[name] = value
    if mix and not any(mix.values()):
        raise ValueError("opponent mix needs a positive weight")
    return mix


def draw(rng: Random, mix: dict[str, float]) -> str:
    """Draw a style. Plain self-play consumes no randomness, so old seeds replay."""
    if not mix:
        return SELF
    return rng.choices(tuple(mix), weights=tuple(mix.values()))[0]


def restyle(step, match_scalars, names):
    """Redraw the gate and tile for the rows whose name is a biased style.

    ``step`` is a ``FirstStep``; its candidate stays, because the tile
    distribution is conditional on it. Spells keep their own aim. The returned
    step's log probabilities still describe the unstyled draw.
    """
    action, gate, location, legal = step.action, step.gate, step.location, step.legal
    rows = [i for i, name in enumerate(names) if name in STYLES]
    if not rows:
        return step
    index = torch.tensor(rows, device=action.device)
    styles = [STYLES[names[i]] for i in rows]
    column = lambda values: torch.tensor(values, dtype=torch.float32, device=action.device)
    held = match_scalars.to(action.device)[index, ELIXIR].float() * 10 < column([s.save_until for s in styles])

    play = gate[index, 1].float() + column([s.gate_bias for s in styles])
    chance = torch.sigmoid(play - gate[index, 0].float())
    gates = (torch.rand_like(chance) < chance) & legal[index].bool() & ~held

    cells = torch.arange(location.shape[1], device=action.device)
    rows_ahead = cells // GRID_WIDTH
    depth = rows_ahead.clamp(max=OWN_ROWS - 1).float()
    logits = location[index].float()
    blocked = logits <= torch.finfo(logits.dtype).min / 2
    logits = (logits + column([s.row_bias for s in styles])[:, None] * depth).masked_fill(blocked, -torch.inf)
    # Cards without a tile have nothing to sample; keep theirs.
    spell = (~blocked[:, rows_ahead >= SPELL_ROW]).any(dim=1)
    usable = step.grid[index].bool() & torch.isfinite(logits).any(dim=1) & ~spell
    drawn = action[index, 2].clone()
    if usable.any():
        drawn[usable] = torch.multinomial(logits[usable].softmax(-1), 1).squeeze(1)

    result = action.clone()
    result[index, 0] = gates.to(action.dtype)
    result[index, 2] = drawn.to(action.dtype)
    return replace(step, action=result)
