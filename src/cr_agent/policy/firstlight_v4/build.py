"""Build a V4 network from a checkpoint contract and the shared catalog bundle."""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path

import torch

from cr_agent.policy.firstlight_v4.catalogs import (
    AbilityCatalogV1,
    CardCatalogV1,
    EffectSemanticCatalogV1,
    EntityArchetypeCatalogV1,
    MechanicProfileCatalogV1,
)
from cr_agent.policy.firstlight_v4.config import ModelConfigV4
from cr_agent.policy.firstlight_v4.extra_cards import extend_bundle, extend_state_dict
from cr_agent.policy.firstlight_v4.model import UniversalCardPolicyV4


LEGACY_FIELD_DEFAULTS = {"delay_aware_legality": False}
BUNDLE_NAME = "catalog_bundle.pt"


def model_config_from_mapping(stored: dict) -> ModelConfigV4:
    """Fill keys that were added after a checkpoint was written.

    Missing ``delay_aware_legality`` keeps the older decision-tick rule.
    Every other missing field uses the current default, which reproduces the
    main-branch network when the checkpoint does not mention it.
    """

    defaults = asdict(ModelConfigV4())
    unknown = sorted(str(key) for key in stored if key not in defaults)
    if unknown:
        raise ValueError(f"checkpoint model_config has unknown fields: {unknown}")
    filled = dict(defaults)
    filled.update(LEGACY_FIELD_DEFAULTS)
    for key, value in stored.items():
        if isinstance(filled[key], tuple) and isinstance(value, list):
            value = tuple(value)
        filled[key] = value
    return ModelConfigV4(**{item.name: filled[item.name] for item in fields(ModelConfigV4)})


def _as_tuple(value) -> tuple:
    if isinstance(value, torch.Tensor):
        return tuple(int(item) for item in value.detach().cpu().reshape(-1).tolist())
    return tuple(value)


def catalogs_from_bundle(bundle: dict):
    raw_ids = _as_tuple(bundle["raw_card_ids"])
    cards = CardCatalogV1(bundle["card_static"], bundle["card_mechanics"], raw_ids)
    abilities = AbilityCatalogV1(bundle["ability_features"], int(bundle["ability_vocab_size"]), raw_ids)
    archetypes = EntityArchetypeCatalogV1(int(bundle["archetype_vocab_size"]), raw_ids)
    effects = EffectSemanticCatalogV1(bundle["effect_features"], raw_ids)
    mechanics = MechanicProfileCatalogV1(
        bundle["mechanic_tables"],
        int(bundle["profile_count"]),
        bundle["card_form_profile_ids"],
        bundle["ability_profile_ids"],
        bundle["archetype_profile_ids"],
        bundle["tower_troop_profile_ids"],
        raw_ids,
    )
    return cards, abilities, archetypes, effects, mechanics


def load_catalog_bundle(path: str | Path | None = None) -> dict:
    if path is None:
        path = Path(__file__).resolve().parents[4] / "models" / "firstlight" / BUNDLE_NAME
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"找不到 V4 目錄束 {target}")
    try:
        bundle = torch.load(target, map_location="cpu", weights_only=False)
    except TypeError:
        bundle = torch.load(target, map_location="cpu")
    if not isinstance(bundle, dict) or "card_static" not in bundle:
        raise ValueError(f"{target} 不是 V4 catalog bundle")
    return extend_bundle(bundle)


def load_checkpoint(path: str | Path) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"{path} 不是 V4 actor-critic checkpoint")
    return payload


def build_model(payload: dict, bundle: dict) -> UniversalCardPolicyV4:
    contract = payload.get("contract") or {}
    config = model_config_from_mapping(dict(contract.get("model_config") or {}))
    cards, abilities, archetypes, effects, mechanics = catalogs_from_bundle(bundle)
    model = UniversalCardPolicyV4(
        cards,
        ability_catalog=abilities,
        entity_archetype_catalog=archetypes,
        effect_catalog=effects,
        mechanic_profile_catalog=mechanics,
        config=config,
    )
    if "play_adapter" in contract:
        from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter

        model.play_adapter = PlayAdapter(**contract["play_adapter"])
    model.load_state_dict(extend_state_dict(payload["model_state_dict"], bundle), strict=True)
    if payload.get("ppo_gate_temperature") is not None:
        model.set_ppo_gate_temperature(float(payload["ppo_gate_temperature"]))
    if payload.get("ppo_action_temperature") is not None:
        model.set_ppo_action_temperature(float(payload["ppo_action_temperature"]))
    if payload.get("ppo_continue_temperature") is not None:
        model.set_ppo_continue_temperature(float(payload["ppo_continue_temperature"]))
    model.eval()
    return model


def preferred_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def load_firstlight_model(
    path: str | Path,
    *,
    bundle: dict | None = None,
    bundle_path: str | Path | None = None,
    device: torch.device | str | None = None,
) -> UniversalCardPolicyV4:
    payload = load_checkpoint(path)
    if bundle is None:
        bundle = load_catalog_bundle(bundle_path)
    model = build_model(payload, bundle)
    target = preferred_device() if device is None else torch.device(device)
    model.to(target)
    model.refresh_rollout_static_memory()
    return model
