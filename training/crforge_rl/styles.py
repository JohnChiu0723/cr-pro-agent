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
REMAINING, MATCH_S = MATCH_SCALAR_NAMES.index("remaining_time_over_300000ms"), 300.0
SELF, SCRIPTED, PAST, PUSH = "self", "scripted", "past", "push"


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
# How real opponents opened 30 live matches: three quarters of their cards in the first 25
# seconds went to the front row, one after another in the same lane, the first at 13 seconds
# (half of them between 11 and 18). After that these seats play like the policy. The value is
# the lane's middle column; "push" in a mix draws the lane.
PUSHES = {"push_left": 3, "push_right": 14}
PUSH_FROM_S, PUSH_UNTIL_S = 8.0, 28.0
PUSH_CHANCE = 0.08  # per decision, of playing an affordable card
NAMES = (SELF, PAST, *STYLES, PUSH, SCRIPTED)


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
    name = rng.choices(tuple(mix), weights=tuple(mix.values()))[0]
    return rng.choice(tuple(PUSHES)) if name == PUSH else name


def restyle(step, match_scalars, names):
    """Redraw the gate and tile for the rows whose name is a biased style or an opening push.

    ``step`` is a ``FirstStep``; its candidate stays, because the tile
    distribution is conditional on it. Spells keep their own aim. The returned
    step's log probabilities still describe the unstyled draw.
    """
    step = _open_with_push(step, match_scalars, names)
    action = step.action
    rows = [i for i, name in enumerate(names) if name in STYLES]
    if not rows:
        return step
    index = torch.tensor(rows, device=action.device)
    styles = [STYLES[names[i]] for i in rows]
    column = lambda values: torch.tensor(values, dtype=torch.float32, device=action.device)
    held = match_scalars.to(action.device)[index, ELIXIR].float() * 10 < column([s.save_until for s in styles])
    return redraw(step, index, column([s.gate_bias for s in styles]), column([s.row_bias for s in styles]), held)


def redraw(step, index, gate_bias, row_bias, held, cell_bias=0.):
    """Draw the gate and tile of the rows ``index`` again. The biases have one value per row.

    ``held`` rows play nothing. ``cell_bias`` is added per arena cell.
    """
    action, gate, location, legal = step.action, step.gate, step.location, step.legal
    play = gate[index, 1].float() + gate_bias
    chance = torch.sigmoid(play - gate[index, 0].float())
    gates = (torch.rand_like(chance) < chance) & legal[index].bool() & ~held

    cells = torch.arange(location.shape[1], device=action.device)
    rows_ahead = cells // GRID_WIDTH
    depth = rows_ahead.clamp(max=OWN_ROWS - 1).float()
    logits = location[index].float()
    blocked = logits <= torch.finfo(logits.dtype).min / 2
    logits = (logits + row_bias[:, None] * depth + cell_bias).masked_fill(blocked, -torch.inf)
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


def _open_with_push(step, match_scalars, names):
    rows = [i for i, name in enumerate(names) if name in PUSHES]
    if not rows:
        return step
    device = step.action.device
    index = torch.tensor(rows, device=device)
    elapsed = MATCH_S * (1 - match_scalars.to(device)[index, REMAINING].float())
    opening = elapsed < PUSH_UNTIL_S
    ready = opening & (elapsed >= PUSH_FROM_S) & step.legal[index].bool()
    gates = torch.where(opening, ready & (torch.rand_like(elapsed) < PUSH_CHANCE), step.action[index, 0].bool())

    logits = step.location[index].float()
    cells = torch.arange(logits.shape[1], device=device)
    lane = torch.tensor([PUSHES[names[i]] for i in rows], device=device)[:, None]
    front = (cells // GRID_WIDTH == OWN_ROWS - 1) & ((cells % GRID_WIDTH - lane).abs() <= 1)
    front &= logits > torch.finfo(logits.dtype).min / 2
    spell = (logits[:, cells // GRID_WIDTH >= SPELL_ROW] > torch.finfo(logits.dtype).min / 2).any(dim=1)
    usable = opening & step.grid[index].bool() & front.any(dim=1) & ~spell
    drawn = step.action[index, 2].clone()
    if usable.any():
        drawn[usable] = torch.multinomial(logits[usable].masked_fill(~front[usable], -torch.inf).softmax(-1), 1).squeeze(1)

    result = step.action.clone()
    result[index, 0] = gates.to(result.dtype)
    result[index, 2] = drawn.to(result.dtype)
    return replace(step, action=result)
