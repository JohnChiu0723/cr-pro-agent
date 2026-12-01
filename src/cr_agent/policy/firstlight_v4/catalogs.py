"""Catalog stand-ins filled from an extracted tensor bundle.

The V4 encoders read card, effect, and mechanic tables while they build
parameters. Those tables are not stored in the training checkpoint, so the
loader reconstructs the same objects from ``catalog_bundle.pt``.
"""

from __future__ import annotations

from torch import Tensor


PAD_CARD_VOCAB_ID = 0
UNKNOWN_CARD_VOCAB_ID = 1
PAD_EFFECT_VOCAB_ID = 0


class CardCatalogV1:
    def __init__(self, static: Tensor, mechanics: Tensor, raw_card_ids: tuple[int, ...]) -> None:
        self._static = static
        self._mechanics = mechanics
        self.raw_card_ids = tuple(int(value) for value in raw_card_ids)
        self.static_dim = int(static.shape[1])
        self.mechanic_dim = int(mechanics.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self._static.shape[0])

    def feature_tensors(self) -> tuple[Tensor, Tensor]:
        return self._static, self._mechanics


class AbilityCatalogV1:
    def __init__(self, features: Tensor, vocab_size: int, card_scope: tuple[int, ...]) -> None:
        self._features = features
        self.vocab_size = int(vocab_size)
        self.card_scope = tuple(int(value) for value in card_scope)

    def feature_tensor(self, config: object | None = None) -> Tensor:
        del config
        return self._features


class EntityArchetypeCatalogV1:
    def __init__(self, vocab_size: int, card_scope: tuple[int, ...]) -> None:
        self.vocab_size = int(vocab_size)
        self.card_scope = tuple(int(value) for value in card_scope)


class EffectSemanticCatalogV1:
    def __init__(self, features: Tensor, card_scope: tuple[int, ...]) -> None:
        self._features = features
        self.card_scope = tuple(int(value) for value in card_scope)

    @property
    def vocab_size(self) -> int:
        return int(self._features.shape[0])

    def feature_tensor(self) -> Tensor:
        return self._features


class MechanicProfileCatalogV1:
    def __init__(
        self,
        tables: dict,
        profile_count: int,
        card_form_profile_ids,
        ability_profile_ids,
        archetype_profile_ids,
        tower_troop_profile_ids,
        card_scope: tuple[int, ...],
    ) -> None:
        self._tables = tables
        self.profile_count = int(profile_count)
        self.card_form_profile_ids = card_form_profile_ids
        self.ability_profile_ids = ability_profile_ids
        self.archetype_profile_ids = archetype_profile_ids
        self.tower_troop_profile_ids = tower_troop_profile_ids
        self.card_scope = tuple(int(value) for value in card_scope)
        self.profile_operations = ()

    def tensor_tables(self) -> dict:
        return self._tables
