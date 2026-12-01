"""FirstLight 的行為克隆與優勢加權更新。

監督項學電視重播的出牌。KL 用同一批動作對凍結的基礎模型做截斷後的
Schulman 估計，避免小樣本或自我博弈把原本的節奏洗掉。
"""

from __future__ import annotations

import json
from pathlib import Path

from cr_agent.policy.rl_update import discounted_returns, normalize_advantages


def _kl(student_log_prob, teacher_log_prob):
    """Schulman 的非負近似，比值先截斷，避免 exp 把梯度打成無限大。"""

    import torch

    log_ratio = (student_log_prob - teacher_log_prob.detach()).clamp(-20.0, 20.0)
    return (torch.exp(log_ratio) - 1.0 - log_ratio).mean()


def collate_vision(rows: list[dict], device: str):
    import torch

    from cr_agent.policy.firstlight_v4.tensors import (
        RecurrentPolicyStateV4,
        concatenate_padded_tensor_records,
        concatenate_tensor_records,
    )

    if not rows:
        raise ValueError("沒有樣本可組批")
    batch = concatenate_padded_tensor_records(tuple(row["batch"] for row in rows)).to(device)
    action = concatenate_tensor_records(tuple(row["action"] for row in rows)).to(device)
    state = None
    if rows[0].get("state") is not None:
        state = RecurrentPolicyStateV4(
            hidden=torch.cat([row["state"].hidden for row in rows], dim=0).to(device),
            cell=torch.cat([row["state"].cell for row in rows], dim=0).to(device),
        )
    return batch, action, state


def _finite(values) -> bool:
    import torch

    return bool(torch.isfinite(values).all().item())


def _score(model, batch, actions, state, device: str):
    from cr_agent.policy.firstlight_v4.tensors import RecurrentPolicyStateV4

    moved_batch = batch.to(device)
    moved_actions = actions.to(device)
    if state is None:
        recurrent = model.initial_state(int(moved_batch.batch_size), device=device)
    else:
        recurrent = RecurrentPolicyStateV4(
            hidden=state.hidden.to(device),
            cell=state.cell.to(device),
        )
    return model.evaluate_actions(moved_batch, recurrent, moved_actions, validate=False)


def _optimize(model, loss, optimizer, *, lr: float, grad_clip: float, device: str):
    import torch

    del lr, device
    if not torch.isfinite(loss):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(f"更新 loss 不是有限數：{float(loss.detach())}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            torch.nan_to_num_(parameter.grad, nan=0.0, posinf=0.0, neginf=0.0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    optimizer.step()
    model.eval()
    return optimizer


def _place_teacher(teacher, device: str) -> None:
    if teacher is None:
        return
    teacher.to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)


def _optimizer(model, optimizer, lr: float, device: str):
    import torch

    torch_device = torch.device(device)
    model.to(torch_device)
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.0)
    return optimizer


def firstlight_supervised_step(
    model,
    samples: list[dict],
    *,
    teacher=None,
    lr: float = 3e-4,
    kl_coef: float = 0.1,
    device: str = "cpu",
    optimizer=None,
    grad_clip: float = 1.0,
) -> dict:
    """行為克隆加對凍結基礎模型的 KL。samples 每筆要有 batch 與 action。"""

    import torch

    if not samples:
        raise ValueError("沒有樣本可微調")
    if float(kl_coef) > 0.0 and teacher is None:
        raise ValueError("KL 正則需要凍結的基礎模型")
    _place_teacher(teacher, device)
    optimizer = _optimizer(model, optimizer, lr, device)
    batch, actions, state = collate_vision(samples, device)
    model.train()
    expert_log_prob = _score(model, batch, actions, state, device).log_prob
    if not _finite(expert_log_prob):
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        raise RuntimeError("監督 log_prob 不是有限數")
    nll = -expert_log_prob.mean()
    if float(kl_coef) > 0.0:
        with torch.no_grad():
            teacher_log_prob = _score(teacher, batch, actions, state, device).log_prob
        if not _finite(teacher_log_prob):
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            raise RuntimeError("錨點 log_prob 不是有限數")
        kl = _kl(expert_log_prob, teacher_log_prob)
    else:
        kl = expert_log_prob.new_zeros(())
    loss = nll + float(kl_coef) * kl
    _optimize(model, loss, optimizer, lr=lr, grad_clip=grad_clip, device=device)
    return {
        "loss": float(loss.detach()),
        "nll": float(nll.detach()),
        "kl": float(kl.detach()),
        "steps": len(samples),
        "device": str(device),
        "optimizer": optimizer,
    }


def firstlight_policy_gradient_step(
    model,
    transitions: list[dict],
    *,
    teacher=None,
    lr: float = 3e-4,
    gamma: float = 0.99,
    clip_eps: float = 0.2,
    beta: float = 1.0,
    awbc_coef: float = 0.5,
    kl_coef: float = 0.05,
    device: str = "cpu",
    optimizer=None,
    grad_clip: float = 1.0,
) -> dict:
    """已採樣動作上的 PPO 與優勢加權行為克隆，再加一點對基礎模型的 KL。"""

    import torch

    rows = [row for row in transitions if row.get("batch") is not None and row.get("action") is not None]
    if not rows:
        raise ValueError("沒有軌跡可更新")
    if float(kl_coef) > 0.0 and teacher is None:
        raise ValueError("KL 約束需要凍結的基礎模型")
    _place_teacher(teacher, device)
    optimizer = _optimizer(model, optimizer, lr, device)
    rewards = [float(row.get("reward") or 0.0) for row in rows]
    dones = [bool(row.get("done")) for row in rows]
    advantages = normalize_advantages(discounted_returns(rewards, dones, gamma))
    batch, actions, state = collate_vision(rows, device)
    old_log_prob = torch.tensor([float(row.get("old_log_prob") or 0.0) for row in rows], dtype=torch.float32, device=device)
    advantage = torch.tensor(advantages, dtype=torch.float32, device=device)
    model.train()
    behavior_log_prob = _score(model, batch, actions, state, device).log_prob
    if not _finite(behavior_log_prob):
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        raise RuntimeError("策略 log_prob 不是有限數")
    if float(kl_coef) > 0.0:
        with torch.no_grad():
            teacher_log_prob = _score(teacher, batch, actions, state, device).log_prob
        if not _finite(teacher_log_prob):
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            raise RuntimeError("錨點 log_prob 不是有限數")
        kl = _kl(behavior_log_prob, teacher_log_prob)
    else:
        kl = behavior_log_prob.new_zeros(())
    log_ratio = (behavior_log_prob - old_log_prob).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * advantage
    ppo = -torch.minimum(unclipped, clipped).mean()
    weights = torch.exp(torch.clamp(advantage.detach() / max(float(beta), 1e-6), -5.0, 5.0))
    weights = weights / weights.mean().clamp(min=1e-6)
    awbc = (weights * (-behavior_log_prob)).mean()
    loss = ppo + float(awbc_coef) * awbc + float(kl_coef) * kl
    _optimize(model, loss, optimizer, lr=lr, grad_clip=grad_clip, device=device)
    return {
        "loss": float(loss.detach()),
        "ppo": float(ppo.detach()),
        "awbc": float(awbc.detach()),
        "kl": float(kl.detach()),
        "steps": len(rows),
        "device": str(device),
        "optimizer": optimizer,
    }


def iter_vision_batches(samples: list[dict], batch_size: int, seed: int):
    import random

    rng = random.Random(int(seed))
    plays = [row for row in samples if row.get("kind") == "play"]
    waits = [row for row in samples if row.get("kind") != "play"]
    rng.shuffle(plays)
    rng.shuffle(waits)
    pool: list[dict] = []
    if not plays:
        pool = waits
    elif not waits:
        pool = plays
    else:
        play_index = 0
        wait_index = 0
        while play_index < len(plays) or wait_index < len(waits):
            if play_index < len(plays):
                pool.append(plays[play_index])
                play_index += 1
            for _ in range(3):
                if wait_index < len(waits):
                    pool.append(waits[wait_index])
                    wait_index += 1
    size = max(1, int(batch_size))
    for start in range(0, len(pool), size):
        yield pool[start : start + size]


def finetune_firstlight(
    samples: list[dict],
    model,
    teacher,
    *,
    epochs: int = 1,
    batch_size: int = 4,
    lr: float = 3e-4,
    kl_coef: float = 0.1,
    device: str = "cpu",
    seed: int = 0,
) -> dict:
    if not samples:
        raise ValueError("沒有樣本可微調")
    optimizer = None
    history: list[dict] = []
    for epoch in range(max(1, int(epochs))):
        for chunk in iter_vision_batches(samples, batch_size, seed + epoch):
            result = firstlight_supervised_step(
                model,
                chunk,
                teacher=teacher,
                lr=lr,
                kl_coef=kl_coef,
                device=device,
                optimizer=optimizer,
            )
            optimizer = result["optimizer"]
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": result["loss"],
                    "nll": result["nll"],
                    "kl": result["kl"],
                    "steps": result["steps"],
                }
            )
    if not history:
        raise ValueError("沒有樣本可微調")
    last = dict(history[-1])
    last["device"] = str(device)
    last["updates"] = len(history)
    last["optimizer"] = optimizer
    return last


def _network_fields(payload: dict, everlight: dict) -> dict:
    network = dict(everlight.get("network") or {})
    contract = payload.get("contract") or {}
    stored = contract.get("model_config") or {}
    for key in (
        "lstm_hidden_dim",
        "lstm_input_dim",
        "spatial_hidden_channels",
        "spatial_res_blocks",
        "card_runtime_feature_dim",
        "transformer_layers",
        "decoder_hidden_dim",
    ):
        if key in stored:
            network[key] = stored[key]
    if "delay_aware_legality" in stored:
        network["delay_aware_legality"] = stored["delay_aware_legality"]
    return network


def export_firstlight(
    model,
    source: str | Path,
    dest: str | Path,
    manifest: str | Path | None = None,
    *,
    name: str = "everlight_vision_ft",
    stage: str = "vision-ft",
    payload: dict | None = None,
    kl_coef: float | None = None,
) -> Path:
    """沿用 V4 checkpoint 的契約，只換上目前的 state_dict。"""

    import torch

    from cr_agent.policy.firstlight_v4.build import load_checkpoint

    source_path = Path(source)
    dest_path = Path(dest)
    stored = dict(payload if payload is not None else load_checkpoint(source_path))
    reference = stored.get("model_state_dict")
    if not isinstance(reference, dict):
        raise RuntimeError(f"{source_path} 沒有 V4 model_state_dict")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if set(state) != set(reference):
        missing = sorted(set(reference) - set(state))[:8]
        extra = sorted(set(state) - set(reference))[:8]
        raise RuntimeError(f"匯出的 state_dict 與 V4 檢查點鍵不一致：缺 {missing}，多 {extra}")
    stored["model_state_dict"] = state
    stored["optimizer_state_dict"] = None
    stored["scheduler_state_dict"] = None
    stored["grad_scaler_state_dict"] = None
    stored["training_stage"] = str(stage)
    extra = dict(stored.get("extra") or {})
    extra["vision_finetune"] = True
    if kl_coef is not None:
        extra["kl_coef"] = float(kl_coef)
    stored["extra"] = extra
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stored, dest_path)
    if manifest is not None:
        update_manifest(manifest, dest_path, stored, name=name, kl_coef=kl_coef)
    return dest_path


def update_manifest(
    path: str | Path,
    weights: str | Path,
    payload: dict,
    *,
    name: str = "everlight_vision_ft",
    kl_coef: float | None = None,
) -> None:
    target = Path(path)
    document = {"models": {}}
    if target.is_file():
        document = json.loads(target.read_text(encoding="utf-8"))
    models = document.setdefault("models", {})
    everlight = dict(models.get("everlight") or {})
    entry = {
        "file": Path(weights).name,
        "source_branch": everlight.get("source_branch", "yes-delay"),
        "source_commit": everlight.get("source_commit", ""),
        "source_path": "scripts/finetune_firstlight_tv.py",
        "has_20_tick_delay": bool(everlight.get("has_20_tick_delay", True)),
        "network": _network_fields(payload, everlight),
        "vision_finetune": {"anchor": "everlight.pt", "observation": "detector+card-cnn+elixir-interval"},
    }
    if kl_coef is not None:
        entry["vision_finetune"]["kl_coef"] = float(kl_coef)
    models[str(name)] = entry
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
