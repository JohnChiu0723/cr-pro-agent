"""Learned corrections of when to play, which card, and where.

Training the whole network is slow, because in one iteration luck hides which choices
paid off and most of each step is noise. These corrections are linear in what the
network already sees, so they can be fitted exactly to many recorded iterations at
once and checked on battles that were left out.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .config import MATCH_SCALAR_NAMES, TOWER_FEATURE_NAMES
from .tensors import GATE_ACT, GATE_WAIT

SPELLS = (3, 4)  # Child types of a spell in flight and of one lying on the ground.
LANES = (0., .5, 1.01)
DEPTHS = (-1., .3, .47, .7, 1.01)  # Own back, own front, river and enemy front, enemy back.
MIN_PLAY = MIN_CHOICE = 1e-3  # The fit has hardly seen what the policy all but rules out.
_SCALAR = {name: index for index, name in enumerate(MATCH_SCALAR_NAMES)}
_TOWER_HP = TOWER_FEATURE_NAMES.index("hitpoints_ratio")


class Moment(NamedTuple):
    """What one decision looks like. ``x`` and ``y`` run from 0 to 1, own side first."""

    scalars: Tensor  # [B, MATCH_SCALAR_NAMES]
    towers: Tensor  # [B, 6] hit-point ratios
    owner: Tensor  # [B, U], 0 own and 1 enemy
    x: Tensor
    y: Tensor
    kind: Tensor
    mask: Tensor
    hand: Tensor  # [B, C] vocabulary numbers of the cards that can be played now, else 0
    logit: Tensor  # [B] the policy's own log odds of playing now


def moment(batch, logit: Tensor) -> Moment:
    groups, cards = batch.groups, batch.candidates
    height, width = batch.explicit_spatial_planes.shape[-2:]
    return Moment(batch.match_scalars.float(), batch.towers.features[..., _TOWER_HP].float(), groups.owner_type,
                  groups.position[..., 0].float() / width, groups.position[..., 1].float() / height,
                  groups.child_type[:, :groups.mask.shape[1]], groups.mask, cards.visible_card_vocab_id * cards.mask, logit.float())


def facts(seen: Moment, deck: Tensor) -> Tensor:
    """[B, K] plain numbers about the moment. The order is part of a stored correction."""
    def scalar(name):
        return seen.scalars[:, _SCALAR[name]]

    elixir, speed = scalar("own_elixir_over_10"), scalar("elixir_multiplier_over_3")
    logit = seen.logit.clamp(-14., 14.)
    columns = [elixir, elixir ** 2, elixir > .95, elixir < .4, 1. - scalar("remaining_time_over_300000ms"),
               speed > .5, speed > .9, scalar("overtime_or_sudden_death"),
               scalar("visible_entity_count_over_capacity"), scalar("candidate_count_over_capacity"),
               scalar("enemy_elixir_upper_over_10")]
    down = seen.towers <= 0.
    held = (seen.hand[:, :, None] == deck).any(1)
    odds = [logit, logit ** 2 / 10., logit > -.8473]  # Odds of 30%.
    plain = torch.cat((torch.stack([c.float() for c in columns], 1), seen.towers, down[:, 1:3], down[:, 4:6], held,
                       torch.stack([c.float() for c in odds], 1)), 1)
    body = seen.mask & (seen.kind != SPELLS[0]) & (seen.kind != SPELLS[1])

    def between(value, edges):
        return torch.stack([(value >= low) & (value < high) for low, high in zip(edges, edges[1:])], -1)

    side = torch.stack((seen.owner == 1, seen.owner == 0), -1) & body[..., None]  # [B, U, 2], enemy first
    where = (between(seen.x, LANES)[..., None] & between(seen.y, DEPTHS)[..., None, :]).flatten(2)  # [B, U, zones]
    standing = (where[..., None] & side[:, :, None]).sum(1)  # [B, zones, 2]
    enemy, own = (standing > 0).float().unbind(-1)
    counts = standing.clamp(max=4).flatten(1).float()
    lift, rich = elixir[:, None], (elixir[:, None] > .45).float()
    return torch.cat((plain, enemy, own, counts, enemy * lift, enemy * rich, own * lift, enemy * logit[:, None]), 1)


def width(deck_size: int) -> int:
    zones = (len(LANES) - 1) * (len(DEPTHS) - 1)
    return 24 + deck_size + 8 * zones


class _Linear(nn.Module):
    """A score that is linear in standardized features, times a strength."""

    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.register_buffer("strength", torch.tensor(1.))
        self.weight = nn.Parameter(torch.zeros(size))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, features: Tensor) -> Tensor:
        known = ((features.float() - self.mean) / self.scale).clamp(-6., 6.)
        return self.strength * (known @ self.weight + self.bias)


def summary(encoded) -> Tensor:
    """[B, S] the network's view of the whole moment, before its memory of earlier moments."""
    return torch.cat((encoded.scene_state, encoded.spatial_summary, encoded.scalar_summary, encoded.event_summary,
                      encoded.previous_action_summary, encoded.candidate_summary), 1).float()


def tilt(logp: Tensor, score: Tensor, limit: float, rows: Tensor | None = None) -> Tensor:
    """Move probability towards options with a higher score, among those the policy considers at all."""
    likely = logp.exp() >= MIN_CHOICE
    if rows is not None:
        likely = likely & rows[:, None]
    chance = torch.where(likely, logp, -torch.inf)
    chance = torch.where(likely.any(1, keepdim=True), chance, 0.).softmax(1)
    shift = (score - (chance * score).sum(1, keepdim=True)).clamp(-limit, limit)
    moved = torch.where(likely, logp + shift, -torch.inf)
    total = torch.where(likely, logp, -torch.inf)
    some = likely.any(1, keepdim=True)
    moved = torch.where(some, moved, 0.)
    total = torch.where(some, total, 0.)
    return torch.where(likely, moved - moved.logsumexp(1, keepdim=True) + total.logsumexp(1, keepdim=True), logp)


class Advice(nn.Module):
    def __init__(self, deck, summary_dim: int, candidate_dim: int, spatial_dim: int, limits=(2., 8., 8.)):
        super().__init__()
        self.settings = dict(deck=[int(card) for card in deck], summary_dim=summary_dim, candidate_dim=candidate_dim,
                             spatial_dim=spatial_dim, limits=[float(x) for x in limits])
        self.limits = self.settings["limits"]  # Largest change of log odds: when, which, where.
        self.register_buffer("deck", torch.tensor(self.settings["deck"], dtype=torch.long), persistent=False)
        self.when = _Linear(width(len(self.settings["deck"])) + summary_dim)
        self.which = _Linear(candidate_dim)
        self.where = _Linear(spatial_dim)

    def gate(self, batch, encoded, logits: Tensor) -> Tensor:
        """Gate logits [B, 2] with the odds of playing now shifted."""
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            odds = logits[:, GATE_ACT] - logits[:, GATE_WAIT]
            features = torch.cat((facts(moment(batch, odds), self.deck), summary(encoded)), 1)
            shift = torch.where(odds.sigmoid() > MIN_PLAY, self.when(features).clamp(-self.limits[0], self.limits[0]), 0.)
            return torch.stack((logits[:, GATE_WAIT], logits[:, GATE_ACT] + shift), 1)

    def card(self, logp: Tensor, memory: Tensor) -> Tensor:
        with torch.autocast(device_type=logp.device.type, enabled=False):
            return tilt(logp, self.which(memory), self.limits[1])

    def tile(self, logp: Tensor, spatial: Tensor, rows: Tensor) -> Tensor:
        with torch.autocast(device_type=logp.device.type, enabled=False):
            with torch.no_grad():  # The other tiles are not moved, so they need no score.
                row, cell = ((logp.exp() >= MIN_CHOICE) & rows[:, None]).nonzero(as_tuple=True)
            score = torch.zeros_like(logp).index_put((row, cell), self.where(spatial.flatten(2)[row, :, cell]))
            return tilt(logp, score, self.limits[2], rows)
