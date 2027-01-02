"""Small ensemble of support-constrained corrections to FirstLight log probabilities."""

import torch
from torch import nn
from torch.nn import functional as F

from .advice import Advice

DEFAULT_PLAY_SUPPORT = .01


def support_logp(logp, power):
    """Log probabilities that decide support: p ** power, renormalized.

    A base sharpened to temperature T puts plays it merely dislikes (most area
    spells) at practically zero. power=T judges them by the original policy.
    """
    lowest = torch.finfo(logp.dtype).min
    illegal = logp <= lowest / 2
    tempered = (logp * power).masked_fill(illegal, lowest).log_softmax(-1).masked_fill(illegal, -torch.inf)
    # Selecting instead of branching avoids a device sync; power 1 stays exact.
    return torch.where(torch.as_tensor(power, device=logp.device) == 1., logp, tempered)


def position_features(cell, grid, height, width):
    half = (width + 1) // 2
    col = cell.remainder(width)
    row = torch.where(grid, cell // width, height)
    sym = torch.where(grid, torch.minimum(col, width - 1 - col), half)
    return torch.cat((F.one_hot(row, height + 1), F.one_hot(sym, half + 1)), dim=-1).float()


class _Score(nn.Module):
    def __init__(self, option_dim, dec_dim):
        super().__init__()
        self.o = nn.Sequential(nn.Dropout(.3), nn.Linear(option_dim, 64))
        self.c = nn.Sequential(nn.Dropout(.3), nn.Linear(dec_dim, 64))
        self.m = nn.Sequential(nn.GELU(), nn.Dropout(.3), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        self.l = nn.Linear(option_dim, 1)

    def combine(self, a, b):
        return self.m(a + b + a * b).squeeze(-1)

    def forward(self, option, dec):
        return self.combine(self.o(option), self.c(dec)) + self.l(option).squeeze(-1)


class _Member(nn.Module):
    def __init__(self, dec_dim, candidate_dim, location_dim):
        super().__init__()
        self.card = _Score(candidate_dim, dec_dim)
        self.location = _Score(location_dim, dec_dim)


class PlayAdapter(nn.Module):
    def __init__(self, dec_dim, candidate_dim=256, spatial_dim=128, height=32, width=18, members=3,
                 support=DEFAULT_PLAY_SUPPORT, advice=()):
        super().__init__()
        if min(dec_dim, candidate_dim, spatial_dim, height, width, members) < 1:
            raise ValueError("play adapter dimensions and member count must be positive")
        if not 0 < support <= 1:
            raise ValueError("play adapter support must be in (0, 1]")
        self.settings = dict(dec_dim=dec_dim, candidate_dim=candidate_dim, spatial_dim=spatial_dim,
                             height=height, width=width, members=members)
        self.advice = nn.ModuleList()  # Later corrections see the result of the earlier ones.
        for settings in advice:
            self.add_advice(Advice(**settings))
        self.height = height
        self.width = width
        self.candidate_dim = candidate_dim
        self.spatial_dim = spatial_dim
        half = (width + 1) // 2
        self.members = nn.ModuleList(_Member(dec_dim, candidate_dim, candidate_dim + spatial_dim + height + half + 2)
                                     for _ in range(members))
        for name, size in (("dec", dec_dim), ("candidate", candidate_dim), ("spatial", spatial_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_scale", torch.ones(size))
        self.register_buffer("scale", torch.tensor(1.))
        self.register_buffer("support", torch.tensor(float(support)))
        self.register_buffer("support_power", torch.tensor(1.))
        col = torch.arange(width)
        self.register_buffer("sym_col", torch.minimum(col, width - 1 - col), persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + "support", self.support.new_full((), DEFAULT_PLAY_SUPPORT))
        state_dict.setdefault(prefix + "support_power", self.support_power.new_ones(()))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def add_advice(self, advice):
        self.advice.append(advice)
        self.settings["advice"] = [dict(each.settings) for each in self.advice]

    def advise_gate(self, batch, encoded, logits):
        for advice in self.advice:
            logits = advice.gate(batch, encoded, logits)
        return logits

    def advise_card(self, logp, memory):
        for advice in self.advice:
            logp = advice.card(logp, memory)
        return logp

    def advise_tile(self, logp, spatial, rows):
        for advice in self.advice:
            logp = advice.tile(logp, spatial, rows)
        return logp

    def redistribute(self, logp, delta, *, rows=None):
        supported = support_logp(logp, self.support_power).exp() >= self.support
        active = supported.sum(-1, keepdim=True) >= 2
        if rows is not None:
            active = active & rows[:, None]
        # Reduce over the full row for inactive rows to avoid logsumexp(-inf, ...).
        eligible = supported | ~active
        base = logp.masked_fill(~eligible, -torch.inf)
        peak = delta.masked_fill(~eligible, -torch.inf).amax(-1, keepdim=True)
        adjusted = base + (delta - peak)
        normalized = adjusted - adjusted.logsumexp(-1, keepdim=True)
        return torch.where(supported & active, normalized + base.logsumexp(-1, keepdim=True), logp)

    def card(self, dec, candidate_memory):
        with torch.autocast(device_type=dec.device.type, enabled=False):
            dec = (dec.float() - self.dec_mean) / self.dec_scale
            candidate = (candidate_memory.float() - self.candidate_mean) / self.candidate_scale
            return sum(m.card(candidate, dec[:, None]) for m in self.members) * (self.scale / len(self.members))

    def _project_grid(self, layer, candidate, spatial):
        c = self.candidate_dim
        s = c + self.spatial_dim
        r = s + self.height + 1
        # The position one-hots select columns of the same linear layer used
        # in single-cell training; the final row/col columns are no-grid sentinels.
        weight = layer.weight
        bias = F.linear(candidate, weight[:, :c], layer.bias)[:, None, None]
        row = weight[:, s:s + self.height].T[:, None]
        col = weight[:, r:].index_select(1, self.sym_col).T
        return F.linear(spatial, weight[:, c:s]) + bias + row + col

    def location(self, dec, candidate, spatial):
        with torch.autocast(device_type=dec.device.type, enabled=False):
            dec = (dec.float() - self.dec_mean) / self.dec_scale
            candidate = (candidate.float() - self.candidate_mean) / self.candidate_scale
            spatial = (spatial.permute(0, 2, 3, 1).float() - self.spatial_mean) / self.spatial_scale
            total = 0
            for member in self.members:
                score = member.location
                a = self._project_grid(score.o[1], score.o[0](candidate), score.o[0](spatial))
                b = score.c(dec)[:, None, None]
                total = total + score.combine(a, b) + self._project_grid(score.l, candidate, spatial).squeeze(-1)
            return total * (self.scale / len(self.members))

    def redistribute_tiles(self, logp, dec, candidate, spatial, rows=None):
        """``redistribute(logp, location(...), rows=rows)``, scoring only the few tiles it can move."""
        if self.training:  # Dropout is drawn for whole boards.
            return self.redistribute(logp, self.location(dec, candidate, spatial).flatten(1), rows=rows)
        with torch.no_grad():
            supported = support_logp(logp, self.support_power).exp() >= self.support
            needed = supported & (supported.sum(-1, keepdim=True) >= 2)
            if rows is not None:
                needed = needed & rows[:, None]
            row, cell = needed.nonzero(as_tuple=True)
        with torch.autocast(device_type=dec.device.type, enabled=False):
            dec = (dec.float() - self.dec_mean) / self.dec_scale
            candidate = (candidate.float() - self.candidate_mean) / self.candidate_scale
            tiles = (spatial.flatten(2)[row, :, cell].float() - self.spatial_mean) / self.spatial_scale
            total = 0
            for member in self.members:
                score = member.location
                a = self._project_tiles(score.o[1], candidate, tiles, row, cell)
                total = (total + score.combine(a, score.c(dec)[row])
                         + self._project_tiles(score.l, candidate, tiles, row, cell).squeeze(-1))
            delta = torch.zeros_like(logp).index_put((row, cell), total * (self.scale / len(self.members)))
        return self.redistribute(logp, delta, rows=rows)

    def _project_tiles(self, layer, candidate, tiles, row, cell):
        """``_project_grid`` at single tiles; ``row`` names each tile's row of ``candidate``."""
        c = self.candidate_dim
        s = c + self.spatial_dim
        r = s + self.height + 1
        weight = layer.weight
        return (F.linear(tiles, weight[:, c:s]) + F.linear(candidate, weight[:, :c], layer.bias)[row]
                + weight[:, s:s + self.height].T[cell // self.width]
                + weight[:, r:].T[self.sym_col[cell % self.width]])
