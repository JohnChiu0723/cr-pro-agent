"""Copy V4 checkpoints into models/firstlight and export the catalog bundle.

The bundle is the part of the network that the training checkpoint does not
store: card, effect, and mechanic tables. Building it imports the pinned
competitive JSON through the cloned FirstLight tree. cr_agent never does.
"""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "external" / "FirstLight_CR"
DELAY = MAIN / "external" / "FirstLight_CR-yes-delay"
OUT = ROOT / "models" / "firstlight"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(MAIN))


SOURCES = (
    {
        "name": "general",
        "branch": "main",
        "repo": MAIN,
        "source": MAIN / "checkpoints" / "General" / "checkpoint-step-00000460.pt",
        "source_path": "checkpoints/General/checkpoint-step-00000460.pt",
        "delay_20_tick": False,
    },
    {
        "name": "il",
        "branch": "main",
        "repo": MAIN,
        "source": MAIN / "checkpoints" / "IL" / "checkpoint-step-00029396.pt",
        "source_path": "checkpoints/IL/checkpoint-step-00029396.pt",
        "delay_20_tick": False,
    },
    {
        "name": "hog26",
        "branch": "main",
        "repo": MAIN,
        "source": MAIN / "checkpoints" / "2_6hog_expert" / "hog26-specialist2.pt",
        "source_path": "checkpoints/2_6hog_expert/hog26-specialist2.pt",
        "delay_20_tick": False,
    },
    {
        "name": "everlight",
        "branch": "yes-delay",
        "repo": DELAY,
        "source": DELAY / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt",
        "source_path": "checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt",
        "delay_20_tick": True,
    },
)

# Public names that do not camel-case into the names used by configs/cards.yaml.
_NAME_ALIASES = {
    "log": "the_log",
    "barb_log": "barbarian_barrel",
    "giant_snowball": "snowball",
    "x_bow": "x_bow",
    "mini_pekka": "mini_pekka",
    "pekka": "pekka",
}


def _camel_to_snake(name: str) -> str:
    chars: list[str] = []
    for index, char in enumerate(name):
        previous = name[index - 1] if index else ""
        nxt = name[index + 1] if index + 1 < len(name) else ""
        if char.isupper() and index and (previous.islower() or (previous.isupper() and nxt.islower())):
            chars.append("_")
        chars.append(char.lower())
    return "".join(chars).replace("-", "_").replace(" ", "_")


def _commit(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _name_to_vocab(raw_ids: tuple[int, ...]) -> dict[str, int]:
    spec_path = MAIN / "native_runner" / "data" / "competitive" / "card_specs.json.gz"
    with gzip.open(spec_path, "rt", encoding="utf-8") as handle:
        specs = json.load(handle)["specs"]
    by_id = {int(item["card_id"]): str(item.get("name") or "") for item in specs}
    mapping: dict[str, int] = {}
    for index, card_id in enumerate(raw_ids):
        vocab = index + 2
        snake = _camel_to_snake(by_id.get(int(card_id), ""))
        if not snake:
            continue
        mapping[snake] = vocab
        mapping[snake.replace("_", "")] = vocab
        alias = _NAME_ALIASES.get(snake)
        if alias:
            mapping[alias] = vocab
    return mapping


def _rows(value) -> tuple:
    return tuple(tuple(int(item) for item in row) for row in value)


def build_bundle() -> dict:
    import torch

    from native_runner.training.card_features import _compiled_fields
    from native_runner.training.v4.catalog import AbilityCatalogV1, CardCatalogV1
    from native_runner.training.v4.config import ModelConfigV4
    from native_runner.training.v4.mechanics import EffectSemanticCatalogV1, MechanicProfileCatalogV1

    cards = CardCatalogV1(**_compiled_fields("card_catalog"))
    abilities = AbilityCatalogV1(**_compiled_fields("ability_catalog"))
    effects = EffectSemanticCatalogV1(**_compiled_fields("effect_catalog"))
    mechanics = MechanicProfileCatalogV1.from_compiled()
    archetypes = _compiled_fields("entity_archetype_catalog")
    config = ModelConfigV4()
    static, mechanic = cards.feature_tensors()
    form_ids = _rows(mechanics.card_form_profile_ids)
    if len(form_ids) != cards.vocab_size:
        raise SystemExit(f"card form profiles {len(form_ids)} != vocab {cards.vocab_size}")
    return {
        "raw_card_ids": tuple(int(value) for value in cards.raw_card_ids),
        "card_static": static.cpu(),
        "card_mechanics": mechanic.cpu(),
        "card_form_profile_ids": form_ids,
        "ability_vocab_size": int(abilities.vocab_size),
        "ability_features": abilities.feature_tensor(config).cpu(),
        "ability_profile_ids": tuple(int(value) for value in mechanics.ability_profile_ids),
        "archetype_vocab_size": 2 + len(archetypes["archetype_keys"]),
        "archetype_profile_ids": tuple(int(value) for value in mechanics.archetype_profile_ids),
        "tower_troop_profile_ids": tuple(int(value) for value in mechanics.tower_troop_profile_ids),
        "effect_features": effects.feature_tensor().cpu(),
        "profile_count": int(mechanics.profile_count),
        "mechanic_tables": mechanics.tensor_tables(),
        "name_to_vocab": _name_to_vocab(tuple(int(value) for value in cards.raw_card_ids)),
    }


def _network(payload: dict) -> dict:
    config = (payload.get("contract") or {}).get("model_config") or {}
    keys = (
        "lstm_hidden_dim",
        "lstm_input_dim",
        "spatial_hidden_channels",
        "spatial_res_blocks",
        "card_runtime_feature_dim",
        "transformer_layers",
        "decoder_hidden_dim",
        "delay_aware_legality",
    )
    return {key: config[key] for key in keys if key in config}


def main() -> None:
    import torch

    from cr_agent.policy.firstlight_v4.build import build_model

    OUT.mkdir(parents=True, exist_ok=True)
    print("building catalog bundle", flush=True)
    bundle = build_bundle()
    torch.save(bundle, OUT / "catalog_bundle.pt")
    print(
        f"cards {bundle['card_static'].shape[0]} effects {bundle['effect_features'].shape[0]} "
        f"profiles {bundle['profile_count']}",
        flush=True,
    )
    manifest = {"models": {}}
    for item in SOURCES:
        destination = OUT / f"{item['name']}.pt"
        shutil.copyfile(item["source"], destination)
        payload = torch.load(destination, map_location="cpu", weights_only=False)
        model = build_model(payload, bundle)
        count = sum(parameter.numel() for parameter in model.parameters())
        print(f"loaded {item['name']} params={count} lstm={model.config.lstm_hidden_dim}", flush=True)
        del model
        manifest["models"][item["name"]] = {
            "file": destination.name,
            "source_branch": item["branch"],
            "source_commit": _commit(item["repo"]),
            "source_path": item["source_path"],
            "has_20_tick_delay": item["delay_20_tick"],
            "network": _network(payload),
        }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
