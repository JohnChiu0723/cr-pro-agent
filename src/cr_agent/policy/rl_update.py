"""把對戰軌跡做一次 PPO 裁切與優勢加權行為克隆。

舊策略的 log prob 用這一步一開始的網路（detach）。優勢是整批折扣回報做標準化，
done 會把回報截斷，不讓上一場的獎勵流進下一場。
"""

from __future__ import annotations

import math


def discounted_returns(rewards: list[float], dones: list[bool], gamma: float) -> list[float]:
    """done 為真的那一步不再接上後面那一場，但這一步的獎勵仍會回到同一場前面的步。"""
    total = [0.0] * len(rewards)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        if dones[index]:
            running = 0.0
        running = float(rewards[index]) + float(gamma) * running
        total[index] = running
    return total


def normalize_advantages(returns: list[float]) -> list[float]:
    count = len(returns)
    if count == 0:
        return []
    mean = sum(returns) / count
    variance = sum((item - mean) ** 2 for item in returns) / count
    std = math.sqrt(variance)
    if std < 1e-6:
        return [0.0 for _ in returns]
    return [(item - mean) / std for item in returns]


def encode_label(label: dict) -> tuple[int, int, float, float]:
    slot = int(label.get("slot", 4))
    if label.get("kind") == "wait" or slot >= 4:
        return 0, 0, 0.0, 0.0
    x = min(18.0, max(0.0, float(label.get("x") or 0.0))) / 18.0
    y = min(32.0, max(0.0, float(label.get("y") or 0.0))) / 32.0
    return 1, min(3, max(0, slot)), x, y


def label_from_command(action) -> dict:
    if getattr(action, "kind", "wait") != "play":
        return {"slot": 4, "x": 0.0, "y": 0.0, "drag": False}
    return {
        "slot": int(action.card_slot),
        "x": float(action.target_x),
        "y": float(action.target_y),
        "drag": bool(action.is_drag),
    }


def action_log_prob(action_logits, slot_logits, xy, actions, slots, points, *, std: float = 0.2):
    import torch
    import torch.nn.functional as F

    log_action = F.log_softmax(action_logits, dim=-1).gather(1, actions.view(-1, 1)).squeeze(1)
    safe_slots = slots.clamp(0, 3)
    log_slot = F.log_softmax(slot_logits, dim=-1).gather(1, safe_slots.view(-1, 1)).squeeze(1)
    pred = torch.sigmoid(xy)
    variance = max(float(std), 1e-3) ** 2
    log_xy = -0.5 * ((pred - points) ** 2).sum(dim=-1) / variance
    play = actions == 1
    zeros = torch.zeros_like(log_action)
    return (log_action + torch.where(play, log_slot, zeros) + torch.where(play, log_xy, zeros)).clamp(min=-30.0)


def policy_gradient_step(
    policy,
    transitions: list[dict],
    *,
    lr: float = 3e-4,
    gamma: float = 0.99,
    clip_eps: float = 0.2,
    beta: float = 1.0,
    awbc_coef: float = 0.5,
    std: float = 0.2,
    device: str = "cpu",
    optimizer=None,
    grad_clip: float = 1.0,
) -> dict:
    """單步更新。回傳的 optimizer 給下一場接著用。"""
    import torch

    from cr_agent.policy.bc_policy import collate_features

    if not transitions:
        raise ValueError("沒有軌跡可更新")
    torch_device = torch.device(device)
    policy.to(torch_device)
    policy.net.eval()
    rewards = [float(step.get("reward") or 0.0) for step in transitions]
    dones = [bool(step.get("done")) for step in transitions]
    advantages = normalize_advantages(discounted_returns(rewards, dones, gamma))
    batch = {key: value.to(torch_device) for key, value in collate_features([step["features"] for step in transitions]).items()}
    encoded = [encode_label(step["label"]) for step in transitions]
    actions = torch.tensor([item[0] for item in encoded], dtype=torch.long, device=torch_device)
    slots = torch.tensor([item[1] for item in encoded], dtype=torch.long, device=torch_device)
    points = torch.tensor([[item[2], item[3]] for item in encoded], dtype=torch.float32, device=torch_device)
    advantage = torch.tensor(advantages, dtype=torch.float32, device=torch_device)
    if optimizer is None:
        optimizer = torch.optim.AdamW(policy.net.parameters(), lr=lr, weight_decay=0.0)
    action_logits, slot_logits, xy = policy.net(batch)
    log_prob = action_log_prob(action_logits, slot_logits, xy, actions, slots, points, std=std)
    ratio = torch.exp(log_prob - log_prob.detach())
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    ppo = -torch.min(unclipped, clipped).mean()
    weights = torch.exp(torch.clamp(advantage.detach() / max(float(beta), 1e-6), -5.0, 5.0))
    weights = weights / weights.mean().clamp(min=1e-6)
    awbc = (weights * (-log_prob)).mean()
    loss = ppo + float(awbc_coef) * awbc
    if not torch.isfinite(loss):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(f"策略梯度 loss 不是有限數：{float(loss.detach())}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.net.parameters(), float(grad_clip))
    optimizer.step()
    policy.net.eval()
    return {
        "loss": float(loss.detach()),
        "ppo": float(ppo.detach()),
        "awbc": float(awbc.detach()),
        "steps": len(transitions),
        "device": str(torch_device),
        "optimizer": optimizer,
    }
