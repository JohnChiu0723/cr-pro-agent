"""First-command policy distribution, returns and checkpoint I/O for crforge PPO."""

import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from cr_agent.policy.firstlight_v4.decoding import ShadowCandidateLegality, elixir_multiplier_from_match_scalars
from cr_agent.policy.firstlight_v4.model import _distribution
from cr_agent.policy.firstlight_v4.tensors import (
    GATE_ACT, TARGET_GRID, concatenate_tensor_records,
)


@dataclass
class FirstStep:
    action: torch.Tensor  # [gate, candidate, cell]; auxiliary candidate/cell even on waits
    log_prob: torch.Tensor
    gate: torch.Tensor  # normalized log probabilities
    candidate: torch.Tensor
    location: torch.Tensor
    grid: torch.Tensor
    legal: torch.Tensor
    entropy: torch.Tensor  # gate entropy
    state: object


def _open_up(distribution, heat):
    """Flatten a choice by ``heat`` (a number or [B, 1]); above 1, less likely options are tried more often."""
    logits = distribution.logits
    blocked = logits <= torch.finfo(logits.dtype).min / 2
    return Categorical(logits=torch.where(blocked, logits, logits / heat), validate_args=False)


def first_distribution(net, batch, context, *, action=None, sample_rows=None, heat=None):
    """Marginal of V4's native sampler up to and including the first target.

    Draw a candidate even on a wait for the conditional location KL estimator.
    Its draw and the target draw contribute zero to the executed wait's logp.
    ``sample_rows`` (bool [B]) allows mixing sampled and forced rows in one
    batch: True rows sample (as if ``action`` were None), False rows use
    ``action``. It requires ``action``. ``heat`` is a pair for the card and
    the tile, see ``_open_up``; when to play is never changed.
    """
    if action is not None and sample_rows is not None:
        sample_rows = sample_rows.to(device=action.device, dtype=torch.bool)
        if tuple(sample_rows.shape) != (int(action.shape[0]),):
            raise ValueError("sample_rows must be bool [B] matching action")
    shadow = ShadowCandidateLegality(
        batch.candidates, net.config,
        elixir_multiplier=elixir_multiplier_from_match_scalars(batch.match_scalars),
        allowed_delay_bins=net._inference_delay_offset_mask,
    )
    candidates = shadow.candidate_mask()
    legal = candidates.any(dim=-1)
    gate = _distribution(net.gate_logits(batch, context),
                         mask=torch.stack((torch.ones_like(legal), legal), dim=1),
                         temperature=1., validate=False)
    dec = net._decoder_context(net.decoder_initial(context.policy_context), context.encoded)
    memory = context.encoded.candidate_memory
    candidate = net._candidate_distribution(dec, memory, candidates, temperature=1., validate=False)
    if heat is not None:
        candidate = _open_up(candidate, heat[0])
    if action is None:
        g, c = gate.sample(), candidate.sample()
    elif sample_rows is None:
        g, c = action[:, 0], action[:, 1]
    else:
        g = torch.where(sample_rows, gate.sample(), action[:, 0])
        c = torch.where(sample_rows, candidate.sample(), action[:, 1])
    grid = batch.candidates.target_mode.gather(1, c[:, None])[:, 0] == TARGET_GRID
    location, _ = net._location_distribution(
        dec, net._selected_candidate_memory(memory, c), context.encoded.spatial_memory,
        shadow.selected_placement(c), grid, temperature=1., validate=False,
    )
    if heat is not None:
        location = _open_up(location, heat[1])
    if action is None:
        xy = location.sample()
    elif sample_rows is None:
        xy = action[:, 2]
    else:
        xy = torch.where(sample_rows, location.sample(), action[:, 2])
    play = g == GATE_ACT
    logp = gate.log_prob(g) + torch.where(play, candidate.log_prob(c), 0.)
    logp = logp + torch.where(play & grid, location.log_prob(xy), 0.)
    return FirstStep(torch.stack((g, c, xy), dim=1), logp, gate.logits, candidate.logits,
                     location.logits, grid, legal, gate.entropy(), context.next_state)


def first_step(net, batch, state, *, action=None, episode_start=None, sample_rows=None, heat=None):
    return first_distribution(net, batch, net(batch, state, episode_start=episode_start, validate=False),
                              action=action, sample_rows=sample_rows, heat=heat)


def replay_sequence(net, rows, initial, starts, actions):
    state = initial
    for row, start, action in zip(rows, starts, actions, strict=True):
        step = first_step(net, row, state, action=action, episode_start=start)
        state = step.state
        yield step


def replay_packed(net, observations, initial, starts, actions, *, encode_block=32, freeze_core=False, heat=None,
                  taken_up=None):
    """Encode in bounded chunks, then unroll time-major observations via the V4 core.

    ``taken_up`` maps a step to (columns, their memory before it), for battles that go on from a kept moment.
    """
    length, width = starts.shape
    states = initial
    blocks = []
    for t in range(0, length, encode_block):
        rows = min(encode_block, length - t)
        batch = observations.narrow_batch(t * width, rows * width)
        with torch.no_grad() if freeze_core else nullcontext():
            encoded = net.encode_observation(batch, validate=False)
            contexts = []
            for j in range(rows):
                if taken_up and t + j in taken_up:
                    columns, memory = taken_up[t + j]
                    states = replace(states, hidden=states.hidden.index_copy(0, columns, memory.hidden.to(states.hidden)),
                                     cell=states.cell.index_copy(0, columns, memory.cell.to(states.cell)))
                ctx = net.advance_core(encoded.narrow_batch(j * width, width), states, episode_start=starts[t + j])
                states = ctx.next_state
                contexts.append(ctx)
            ctx = concatenate_tensor_records(tuple(contexts))
        blocks.append(first_distribution(net, batch, ctx,
                                         action=actions[t:t + rows].flatten(0, 1), heat=heat))
    return blocks


def _categorical_kl(current, reference):
    # V4 uses a p=0 finite sentinel for masked logits, so there is no inf-inf.
    return (current.exp() * (current - reference)).sum(dim=-1)


def reference_kl(step, gate, candidate, location, behavior_candidate, *, forward=False):
    """Gate/candidate exact; Rao-Blackwellized location KL at behavior-sampled candidate.

    Importance weighting gives the current candidate expectation even after PPO
    updates. The auxiliary draw on waits uses the same proposal.

    ``forward`` measures whether to play and which card from the reference's side. The other direction is weighted by
    the learner's own chance, so it hardly pulls where the learner has all but given up a choice the reference would make.
    """
    chosen = step.candidate.gather(1, step.action[:, 1:2]).squeeze(1)
    location_kl = _categorical_kl(step.location, location)
    tiles = torch.where(step.grid, (chosen - behavior_candidate).exp() * location_kl, 0.)
    if forward:
        return (_categorical_kl(gate, step.gate) + gate[:, GATE_ACT].exp() * _categorical_kl(candidate, step.candidate)
                + step.gate[:, GATE_ACT].exp() * tiles)
    action_kl = _categorical_kl(step.candidate, candidate) + tiles
    return _categorical_kl(step.gate, gate) + step.gate[:, GATE_ACT].exp() * action_kl


def shaped_reward(before, after, gamma, terminal=None):
    """Absorbing terminal potential is zero, regardless of the final scoreboard."""
    return gamma * after - before if terminal is None else terminal - before


def gae(rewards, values, dones, bootstrap, *, gamma, lam):
    """Backward scan for one uninterrupted seat stream, allowing multiple games."""
    # Use NumPy for the scalar CPU scan; outputs retain the input dtype.
    r, v, d = (x.detach().cpu().numpy() for x in (rewards, values, dones))
    out = r.copy()
    next_value, carry = float(bootstrap), 0.
    for t in range(len(r) - 1, -1, -1):
        keep = not d[t]
        carry = float(r[t]) - float(v[t]) + keep * gamma * (next_value + lam * carry)
        out[t] = carry
        next_value = float(v[t])
    adv = torch.from_numpy(out).to(values.device)
    return adv, adv + values


def policy_objective(logp, old_logp, advantage, valid, clip):
    # Mask before exp so excluded rows cannot produce overflow or NaN gradients.
    delta = torch.where(valid, logp - old_logp, 0.)
    advantage = torch.where(valid, advantage, 0.)
    ratio = delta.exp()
    denom = valid.sum().clamp_min(1)
    loss = -torch.minimum(ratio * advantage, ratio.clamp(1. - clip, 1. + clip) * advantage).sum() / denom
    approx_kl = (torch.expm1(delta) - delta).sum() / denom
    return loss, approx_kl


class Critic(nn.Module):
    input_dim = 24

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(self.input_dim, 128), nn.Tanh(),
                                  nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):
        return self.body(x.float()).squeeze(-1)


# One critic token: engine row, zone, then TOKEN_NUMBERS values, all seen from the valued seat.
TOKEN_ZONES = ("unit", "effect", "hand", "pending")
TOKEN_NUMBERS = 7  # own (+1) or enemy (-1), x, y, hit points, hit-point ratio, count, still deploying
TOKEN_DIM = 2 + TOKEN_NUMBERS
MAX_TOKENS = 48
ENGINE_ROWS = 2048


class UnitCritic(nn.Module):
    """Critic that knows which units and cards are in play, not only their hit points.

    Hit points alone misprice cards: a musketeer costs four elixir but has few hit points, so
    every one played looked like a loss until it had dealt its damage. The input is the plain
    24 features followed by MAX_TOKENS flattened tokens; row 0 marks an unused token.
    """

    input_dim = Critic.input_dim + MAX_TOKENS * TOKEN_DIM

    def __init__(self, width: int = 64):
        super().__init__()
        self.names = nn.Embedding(ENGINE_ROWS, width, padding_idx=0)
        nn.init.normal_(self.names.weight, std=.1)
        with torch.no_grad():
            self.names.weight[0] = 0.
        self.token = nn.Sequential(nn.Linear(width + len(TOKEN_ZONES) + TOKEN_NUMBERS, 128), nn.ReLU(),
                                   nn.Linear(128, width), nn.ReLU())
        self.body = nn.Sequential(nn.Linear(Critic.input_dim + 2 * width, 256), nn.Tanh(),
                                  nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):
        x = x.float()
        plain, tokens = x[:, :Critic.input_dim], x[:, Critic.input_dim:].reshape(len(x), MAX_TOKENS, TOKEN_DIM)
        tokens = tokens[:, :max(1, int((tokens[:, :, 0] > 0).sum(1).max()))]
        row, own = tokens[:, :, 0].long(), tokens[:, :, 2:3]
        zone = nn.functional.one_hot(tokens[:, :, 1].long(), len(TOKEN_ZONES)).float()
        seen = self.token(torch.cat((self.names(row), zone, tokens[:, :, 2:]), 2)) * (row > 0)[:, :, None]
        sides = [(seen * side).sum(1) / 4 for side in (own > 0, own < 0)]
        return self.body(torch.cat((plain, *sides), 1)).squeeze(-1)


CRITICS = {"plain": Critic, "units": UnitCritic}


def atomic_save(value, target):
    target = Path(target)
    tmp = target.with_name(target.name + ".tmp")
    try:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        for attempt in range(20):
            try:
                torch.save(value, tmp)
                break
            except OSError:
                if attempt == 19:
                    raise
                time.sleep(0.1)
        for attempt in range(20):
            try:
                tmp.replace(target)
                break
            except PermissionError:
                # Windows can transiently refuse to replace a file another
                # process (e.g. a just-finished actor) still has open; retry.
                if attempt == 19:
                    raise
                time.sleep(0.1)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def cpu_state(module):
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def export_policy(net, target):
    contract = {"model_config": asdict(net.config)}
    payload = {"model_state_dict": cpu_state(net), "contract": contract}
    if net.play_adapter is not None:
        contract["play_adapter"] = dict(net.play_adapter.settings)
        for field in ("ppo_gate_temperature", "ppo_action_temperature", "ppo_continue_temperature"):
            payload[field] = getattr(net, field)
    atomic_save(payload, target)


def save_training(path, net, critic, policy_opt, critic_opt, iteration, settings, *, export=None,
                  policy_step=0, kl_coef=None, drift_stop=None):
    payload = {
        "version": 1, "model_state_dict": cpu_state(net), "critic": cpu_state(critic),
        "policy_optimizer": policy_opt.state_dict(), "critic_optimizer": critic_opt.state_dict(),
        "iteration": iteration, "settings": settings, "policy_step": int(policy_step), "kl_coef": kl_coef,
        "torch_rng": torch.get_rng_state(),
    }
    if drift_stop is not None:
        payload["drift_stop"] = drift_stop
    atomic_save(payload, path)
    if export is not None:
        export_policy(net, export)


def save_critic(path, critic, critic_opt, iteration, *, drift_stop=None):
    """Update the critic and the counter in a training checkpoint. Its policy stays."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if drift_stop is not None:
        payload["drift_stop"] = drift_stop
    else:
        payload.pop("drift_stop", None)
    atomic_save(payload | {"critic": cpu_state(critic), "critic_optimizer": critic_opt.state_dict(),
                           "iteration": iteration, "torch_rng": torch.get_rng_state()}, path)


def load_training(path, net, critic, policy_opt, critic_opt, *, expected_base=None, expected_trainable=None):
    """Without ``net`` and ``policy_opt`` only the critic is restored."""
    # Only the trainer's own local checkpoints are trusted here.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["version"] != 1:
        raise ValueError("unsupported crforge PPO checkpoint version")
    if expected_base is not None and payload["settings"].get("base") != expected_base:
        raise ValueError(f"--base {expected_base!r} does not match checkpoint base "
                         f"{payload['settings'].get('base')!r}")
    if expected_trainable is not None and payload["settings"].get("trainable", "all") != expected_trainable:
        raise ValueError(f"--trainable {expected_trainable!r} does not match checkpoint trainable "
                         f"{payload['settings'].get('trainable', 'all')!r}")
    if net is not None:
        net.load_state_dict(payload["model_state_dict"])
        policy_opt.load_state_dict(payload["policy_optimizer"])
    critic.load_state_dict(payload["critic"])
    critic_opt.load_state_dict(payload["critic_optimizer"])
    return payload
