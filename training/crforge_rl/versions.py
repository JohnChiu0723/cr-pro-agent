"""Run several versions of one policy on a single network.

Every accepted round is the same frozen base plus a small play adapter, so older
versions share the base forward pass and cost almost no extra time or video memory.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from cr_agent.policy.firstlight_v4.build import build_model, load_catalog_bundle, load_checkpoint, preferred_device
from cr_agent.policy.firstlight_v4.extra_cards import extend_state_dict

from .sim_policy import BatchedFirstLight

ADAPTER = "play_adapter."


class VersionRouter(nn.Module):
    """Stand in for a play adapter and send every batch row to its own version.

    ``adapters`` may contain None, the plain base policy. Without a route every
    row uses the first version.
    """

    def __init__(self, adapters):
        super().__init__()
        self.adapters = nn.ModuleList(a for a in adapters if a is not None)
        slots = iter(range(len(self.adapters)))
        self.slots = [None if a is None else next(slots) for a in adapters]
        self.rows = None

    def route(self, versions=None):
        """Set the version of each row for the next forward pass, or clear it."""
        self.rows = None if versions is None else list(versions)

    def _groups(self, count, device):
        """Yield (adapter, row indices) for the rows that have an adapter."""
        if self.rows is None:
            if self.slots[0] is not None:
                yield self.adapters[self.slots[0]], torch.arange(count, device=device)
            return
        if len(self.rows) != count:
            raise ValueError(f"route has {len(self.rows)} rows for a batch of {count}")
        for version, slot in enumerate(self.slots):
            rows = [i for i, v in enumerate(self.rows) if v == version]
            if slot is not None and rows:
                yield self.adapters[slot], torch.tensor(rows, device=device)

    def card(self, dec, memory):
        out = dec.new_zeros(memory.shape[:2], dtype=torch.float32)
        for adapter, rows in self._groups(len(dec), dec.device):
            out[rows] = adapter.card(dec[rows], memory[rows])
        return out

    def location(self, dec, candidate, spatial):
        out = dec.new_zeros((len(dec), *spatial.shape[2:]), dtype=torch.float32)
        for adapter, rows in self._groups(len(dec), dec.device):
            out[rows] = adapter.location(dec[rows], candidate[rows], spatial[rows])
        return out

    def _each(self, before, correct):
        """Apply ``correct(adapter, values)`` to the rows of each version."""
        after = before
        for adapter, index in self._groups(len(before), before.device):
            chosen = torch.zeros(len(before), dtype=torch.bool, device=before.device)
            chosen[index] = True
            after = torch.where(chosen[:, None], correct(adapter, before), after)
        return after

    def advise_gate(self, batch, encoded, logits):
        return self._each(logits, lambda adapter, x: adapter.advise_gate(batch, encoded, x))

    def advise_card(self, logp, memory):
        return self._each(logp, lambda adapter, x: adapter.advise_card(x, memory))

    def advise_tile(self, logp, spatial, rows):
        return self._each(logp, lambda adapter, x: adapter.advise_tile(x, spatial, rows))

    def redistribute_tiles(self, logp, dec, candidate, spatial, rows=None):
        for adapter, index in self._groups(len(logp), logp.device):
            chosen = torch.zeros(len(logp), dtype=torch.bool, device=logp.device)
            chosen[index] = True
            logp = adapter.redistribute_tiles(logp, dec, candidate, spatial, chosen if rows is None else chosen & rows)
        return logp

    def redistribute(self, logp, delta, *, rows=None):
        for adapter, index in self._groups(len(logp), logp.device):
            chosen = torch.zeros(len(logp), dtype=torch.bool, device=logp.device)
            chosen[index] = True
            logp = adapter.redistribute(logp, delta, rows=chosen if rows is None else chosen & rows)
        return logp


def _base_state(payload, bundle):
    # Rounds saved before a card was added have a shorter card table.
    state = extend_state_dict(payload["model_state_dict"], bundle)
    return {k: v for k, v in state.items() if not k.startswith(ADAPTER)}


def same_base(first: dict, second: dict, bundle: dict) -> bool:
    """Whether two checkpoints differ in nothing but their play adapter."""
    a, b = _base_state(first, bundle), _base_state(second, bundle)
    configs = [(p.get("contract") or {}).get("model_config") for p in (first, second)]
    return configs[0] == configs[1] and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def load_versions(paths, catalog, device=None, *, bundle_path: str | Path | None = None) -> BatchedFirstLight:
    """Load versions that share a base; the wrapper's router numbers them in order."""
    bundle = load_catalog_bundle(bundle_path)
    payloads = [load_checkpoint(path) for path in paths]
    for path, payload in zip(paths, payloads):
        if not same_base(payloads[0], payload, bundle):
            raise ValueError(f"{path} does not share its base network with {paths[0]}")
    net = build_model(payloads[0], bundle)
    adapters = [net.play_adapter]
    for payload in payloads[1:]:
        settings = (payload.get("contract") or {}).get("play_adapter")
        if settings is None:
            adapters.append(None)
            continue
        from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter

        adapter = PlayAdapter(**settings)
        adapter.load_state_dict({k.removeprefix(ADAPTER): v for k, v in payload["model_state_dict"].items()
                                 if k.startswith(ADAPTER)})
        adapters.append(adapter)
    if len(paths) > 1:
        net.play_adapter = VersionRouter(adapters)
    net.to(preferred_device() if device is None else torch.device(device)).eval()
    net.refresh_rollout_static_memory()
    return BatchedFirstLight(net, bundle, catalog, temperature=1.)
