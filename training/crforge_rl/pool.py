"""Record many iterations of one fixed policy, so that corrections can be learned from all of them.

One iteration of PPO moves the policy by less than the luck in it. With ``--pool`` the
trainer only plays: the policy stays as it is, the critic keeps learning, and each
iteration leaves one file with what the network saw and what came of it. ``advise.py``
fits corrections to all files at once.
"""

from __future__ import annotations

import torch

from cr_agent.policy.firstlight_v4.advice import MIN_PLAY, Moment, facts, moment, summary
from cr_agent.policy.firstlight_v4.tensors import GATE_ACT, GATE_WAIT

from .ppo_core import MAX_TOKENS, TOKEN_DIM

CARDS = 8  # Most cards that can be on offer.
TILES = 24  # Best tiles kept for each play; they hold nearly all of the chance.
NEVER = -1e9  # Log chance of a missing or forbidden choice.


def _cards(x, count, value=0):
    """Pad or cut the second axis to ``CARDS``."""
    if count >= CARDS:
        return x[:, :CARDS]
    return torch.nn.functional.pad(x, (0, 0) * (x.dim() - 2) + (0, CARDS - count), value=value)


class Recorder:
    """Keeps the learner's view of every decision that mattered, on the network's own device."""

    def __init__(self, streams: int, deck, device):
        self.deck = torch.tensor(sorted(deck), dtype=torch.long, device=device)
        self.count = torch.zeros(streams, dtype=torch.long, device=device)
        self.parts = []

    def start(self) -> None:
        self.count.zero_()
        self.parts.clear()

    @torch.no_grad()
    def add(self, obs, encoded, step, learns, stream) -> None:
        """``learns`` marks the learner's rows of the batch and ``stream`` numbers them, one row per stream."""
        number = self.count[stream]
        self.count[stream] += 1
        self.keep(obs, encoded, step, torch.nonzero(learns).flatten(), stream, number)

    @torch.no_grad()
    def keep(self, obs, encoded, step, rows, stream, number) -> None:
        """Keep those of the batch's ``rows`` that mattered; ``number`` counts the decisions of each stream."""
        played = step.action[rows, 0] == GATE_ACT
        chance = step.gate[rows, GATE_ACT].exp()
        kept = torch.nonzero(played | (chance > MIN_PLAY)).flatten()
        rows, played = rows[kept], played[kept]
        odds = step.gate[:, GATE_ACT] - step.gate[:, GATE_WAIT]
        seen = Moment(*(x[rows] for x in moment(obs, odds)))
        part = {"stream": stream[kept].short(), "number": number[kept].short(), "action": step.action[rows].short(),
                "chance": chance[kept].float(), "facts": facts(seen, self.deck).half(),
                "scene": summary(encoded)[rows].half()}
        plays = rows[played]
        offered = step.candidate.shape[1]
        tiles, cell = step.location[plays], step.action[plays, 2:3]
        best = tiles.topk(TILES, 1).indices
        missed = (best != cell).all(1, keepdim=True)
        last = torch.arange(TILES, device=best.device) == TILES - 1
        best = torch.where(last & missed, cell, best)
        ground = encoded.spatial_memory[plays].flatten(2)
        part |= {
            "card_logp": _cards(step.candidate[plays].float(), offered, NEVER).clamp(min=NEVER),
            "card_memory": _cards(encoded.candidate_memory[plays].float(), offered).half(),
            "tile": best.short(), "tile_logp": tiles.gather(1, best).float().clamp(min=NEVER),
            "tile_memory": ground.gather(2, best[:, None].expand(-1, ground.shape[1], -1)).transpose(1, 2).float().half(),
        }
        self.parts.append(part)

    def take(self) -> dict:
        """Everything since ``start``, on the CPU. Rows about plays follow the order of the played decisions."""
        views = {name: torch.cat([part[name] for part in self.parts]).cpu() for name in self.parts[0]}
        self.parts.clear()
        return views


def pack_features(features: torch.Tensor) -> dict:
    """The critic's input without its empty places."""
    plain = features.shape[1] - MAX_TOKENS * TOKEN_DIM
    tokens = features[:, plain:].reshape(-1, MAX_TOKENS, TOKEN_DIM)
    used = tokens[..., 0] > 0
    return {"plain": features[:, :plain].clone(), "used": used, "tokens": tokens[used].half()}


def unpack_features(packed: dict) -> torch.Tensor:
    tokens = torch.zeros(*packed["used"].shape, TOKEN_DIM)
    tokens[packed["used"]] = packed["tokens"].float()
    return torch.cat((packed["plain"], tokens.flatten(1)), 1)


def round_record(streams: list[dict], views: dict) -> dict:
    """One iteration: every decision's outcome and critic input, plus the network's ``views``."""
    lengths = [sum(len(s["action"]) for s in stream["segments"]) for stream in streams]
    first = torch.tensor([0, *lengths]).cumsum(0)
    whole = {name: torch.cat([s[name] for stream in streams for s in stream["segments"]])
             for name in ("action", "logp", "gate", "candidate_logp", "reward", "done", "valid", "features")}
    row = first[views["stream"].long()] + views["number"].long()
    if not torch.equal(whole["action"][row].short(), views["action"]):
        raise RuntimeError("the recorded views do not belong to the recorded decisions")
    size = whole["features"].shape[1]
    bootstrap = torch.stack([torch.zeros(size) if s["bootstrap"] is None else s["bootstrap"] for s in streams])
    features = pack_features(whole.pop("features"))
    return {"lengths": torch.tensor(lengths), "bootstrap": bootstrap,
            "open": torch.tensor([s["bootstrap"] is not None for s in streams]),
            "decisions": whole | {"action": whole["action"].short()}, "features": features,
            "views": views | {"row": row.int()}}
