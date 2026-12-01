"""Copy the pure PyTorch V4 modules out of the yes-delay worktree.

This script is a one-shot vendor step. It does not import private-server
entry points, and the files it writes under src/cr_agent do not import
native_runner.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external" / "FirstLight_CR" / "external" / "FirstLight_CR-yes-delay" / "native_runner"
DEST = ROOT / "src" / "cr_agent" / "policy" / "firstlight_v4"
V4 = SOURCE / "training" / "v4"


def _names_module() -> str:
    sys.path.insert(0, str(ROOT / "external" / "FirstLight_CR"))
    from native_runner.training.card_features import CARD_MECHANIC_FEATURE_NAMES, CARD_STATIC_FEATURE_NAMES
    from native_runner.training.v4.mechanics import (
        ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES,
        EFFECT_SEMANTIC_FEATURE_NAMES,
        MECHANIC_NUMERIC_FEATURE_NAMES,
        MECHANIC_TAG_NAMES,
    )

    chunks = [
        '"""Feature-name tables shared by the vendored V4 encoders."""',
        "",
        "from __future__ import annotations",
        "",
    ]
    for label, values in (
        ("CARD_STATIC_FEATURE_NAMES", CARD_STATIC_FEATURE_NAMES),
        ("CARD_MECHANIC_FEATURE_NAMES", CARD_MECHANIC_FEATURE_NAMES),
        ("ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES", ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES),
        ("EFFECT_SEMANTIC_FEATURE_NAMES", EFFECT_SEMANTIC_FEATURE_NAMES),
        ("MECHANIC_NUMERIC_FEATURE_NAMES", MECHANIC_NUMERIC_FEATURE_NAMES),
        ("MECHANIC_TAG_NAMES", MECHANIC_TAG_NAMES),
    ):
        body = ",\n".join(f"    {item!r}" for item in values)
        chunks.append(f"{label} = (\n{body},\n)\n")
    return "\n".join(chunks)


def _patch(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "from ..card_features import CARD_MECHANIC_FEATURE_NAMES, CARD_STATIC_FEATURE_NAMES",
        "from .names import CARD_MECHANIC_FEATURE_NAMES, CARD_STATIC_FEATURE_NAMES",
    )
    text = text.replace(
        "from .mechanics import ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES",
        "from .names import ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES",
    )
    text = text.replace(
        """from .catalog import CardCatalogV1, PAD_CARD_VOCAB_ID
from .config import ModelConfigV4
from .mechanics import (
    ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES,
    EFFECT_SEMANTIC_FEATURE_NAMES,
    MECHANIC_NUMERIC_FEATURE_NAMES,
    MECHANIC_TAG_NAMES,
    EffectSemanticCatalogV1,
    MechanicProfileCatalogV1,
    PAD_EFFECT_VOCAB_ID,
)""",
        """from .catalogs import (
    CardCatalogV1,
    EffectSemanticCatalogV1,
    MechanicProfileCatalogV1,
    PAD_CARD_VOCAB_ID,
    PAD_EFFECT_VOCAB_ID,
)
from .config import ModelConfigV4
from .names import (
    ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES,
    EFFECT_SEMANTIC_FEATURE_NAMES,
    MECHANIC_NUMERIC_FEATURE_NAMES,
    MECHANIC_TAG_NAMES,
)""",
    )
    text = text.replace(
        "from .catalog import AbilityCatalogV1, CardCatalogV1, EntityArchetypeCatalogV1",
        "from .catalogs import AbilityCatalogV1, CardCatalogV1, EntityArchetypeCatalogV1",
    )
    text = text.replace(
        "from .mechanics import EffectSemanticCatalogV1, MechanicProfileCatalogV1",
        "from .catalogs import EffectSemanticCatalogV1, MechanicProfileCatalogV1",
    )
    if path.name != "config.py":
        path.write_text(text, encoding="utf-8")
        return
    old = '''            "card_runtime_feature_dim": len(CARD_RUNTIME_FEATURE_NAMES),
'''
    new = ""
    if old not in text:
        raise SystemExit(f"card runtime width check not found in {path}")
    text = text.replace(old, new, 1)
    needle = '''        drifted = sorted(name for name, width in frozen_widths.items() if getattr(self, name) != width)
        if drifted:
            raise ValueError(f"V4 named feature widths drifted: {drifted}")
'''
    insert = '''        drifted = sorted(name for name, width in frozen_widths.items() if getattr(self, name) != width)
        if drifted:
            raise ValueError(f"V4 named feature widths drifted: {drifted}")
        # main checkpoints use 16 runtime columns. yes-delay / Everlight appends
        # the five pending-command columns and keeps the longer name list.
        runtime_widths = {16, len(CARD_RUNTIME_FEATURE_NAMES)}
        if self.card_runtime_feature_dim not in runtime_widths:
            raise ValueError(
                "card_runtime_feature_dim must be 16 (main) or "
                f"{len(CARD_RUNTIME_FEATURE_NAMES)} (yes-delay)"
            )
'''
    if needle not in text:
        raise SystemExit(f"frozen width tail not found in {path}")
    text = text.replace(needle, insert, 1)
    path.write_text(text, encoding="utf-8")


def _decoding() -> str:
    lines = (V4 / "decoding.py").read_text(encoding="utf-8").splitlines()
    header = '''"""V4 shadow legality. Native action submission is intentionally not included."""

from __future__ import annotations

import torch
from torch import Tensor

from .config import MATCH_SCALAR_NAMES, ModelConfigV4
from .tensors import (
    ActionCandidatesV4,
    CANDIDATE_ABILITY,
    CANDIDATE_DEPLOY,
    TARGET_GRID,
)

NATIVE_TICK_MS = 50
MIRROR_CARD_ID = 28_000_006

'''
    # Keep the delay-legality helpers and ShadowCandidateLegality. Drop the
    # native ActionV1 decoder that follows the class.
    body = "\n".join(lines[66:469])
    return header + body + "\n"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for name in ("config.py", "components.py", "tensors.py", "model.py"):
        shutil.copyfile(V4 / name, DEST / name)
        _patch(DEST / name)
    (DEST / "decoding.py").write_text(_decoding(), encoding="utf-8")
    (DEST / "names.py").write_text(_names_module(), encoding="utf-8")
    print(f"vendored V4 modules into {DEST}")


if __name__ == "__main__":
    main()
