"""A V4 network with random weights and a random observation, for tests that cannot load the real model."""

from dataclasses import fields

import torch

from cr_agent.policy.firstlight_v4 import names, tensors
from cr_agent.policy.firstlight_v4.build import catalogs_from_bundle
from cr_agent.policy.firstlight_v4.config import ModelConfigV4
from cr_agent.policy.firstlight_v4.model import UniversalCardPolicyV4

CARDS, EFFECTS, PROFILES, ROWS = 12, 6, 4, 9
KEYS = ("trigger", "operation", "target", "source", "control_path", "condition", "amount_basis", "guard")


def random_bundle() -> dict:
    tables = {f"{name}_id": torch.arange(ROWS) % 3 for name in KEYS[:-1]}
    tables |= {f"{name}_keys": ("a", "b", "c") for name in KEYS}
    tables |= {
        "profile_id": torch.arange(ROWS) % PROFILES, "guard_archetype_id": torch.zeros(ROWS, 2, dtype=torch.long),
        "guard_polarity": torch.zeros(ROWS, 2), "guard_numeric": torch.zeros(ROWS, 2, 2),
        "guard_mask": torch.zeros(ROWS, 2, dtype=torch.bool), "tags": torch.rand(ROWS, len(names.MECHANIC_TAG_NAMES)),
        "effect_vocab_id": torch.arange(ROWS) % EFFECTS, "produced_archetype_id": torch.arange(ROWS) % 5,
        "numeric": torch.rand(ROWS, len(names.MECHANIC_NUMERIC_FEATURE_NAMES)),
    }
    config = ModelConfigV4()
    return {
        "raw_card_ids": tuple(range(100, 100 + CARDS - 2)), "card_static": torch.rand(CARDS, config.card_static_dim),
        "card_mechanics": torch.rand(CARDS, config.card_mechanic_dim),
        "ability_features": torch.rand(config.ability_vocab_size, config.ability_feature_dim), "ability_vocab_size": config.ability_vocab_size,
        "archetype_vocab_size": 5, "effect_features": torch.rand(EFFECTS, len(names.EFFECT_SEMANTIC_FEATURE_NAMES)),
        "mechanic_tables": tables, "profile_count": PROFILES,
        "card_form_profile_ids": tuple((i % PROFILES,) * config.form_type_count for i in range(CARDS)),
        "ability_profile_ids": (0,) * config.ability_vocab_size, "archetype_profile_ids": (0, 1, 2, 3, 0),
        "tower_troop_profile_ids": (0,) * config.tower_troop_type_count,
    }


def random_net(seed: int = 0) -> UniversalCardPolicyV4:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        cards, abilities, archetypes, effects, mechanics = catalogs_from_bundle(random_bundle())
        return UniversalCardPolicyV4(cards, ability_catalog=abilities, entity_archetype_catalog=archetypes,
                                     effect_catalog=effects, mechanic_profile_catalog=mechanics).eval()


def random_batch(rows: int, *, groups: int = 6, children: int = 10, seed: int = 0) -> tensors.UniversalSemanticBatchV4:
    """``rows`` boards: two sides' cards, six towers, a few units and four playable cards."""
    config, random = ModelConfigV4(), torch.Generator().manual_seed(seed)

    def ids(*shape, below):
        return torch.randint(0, below, (rows, *shape), generator=random)

    def real(*shape):
        return torch.rand((rows, *shape), generator=random)

    def yes(*shape):
        return torch.ones((rows, *shape), dtype=torch.bool)

    def box(count):
        low = real(count, 2) * .5
        return torch.cat((low, low + .1), -1)

    def cards(count):
        return tensors.CardSetV4(ids(count, below=CARDS - 2) + 2, ids(count, below=2), ~yes(count, 2),
                                 real(count, config.card_runtime_feature_dim), yes(count))

    slots = 4
    values = dict(
        mask=yes(slots), elixir=torch.full((rows,), 9.), uid=torch.arange(slots).expand(rows, -1).clone(),
        own_card_row=torch.arange(slots).expand(rows, -1).clone(), effective_form=ids(slots, below=2),
        visible_card_vocab_id=ids(slots, below=CARDS - 2) + 2, effective_card_vocab_id=ids(slots, below=CARDS - 2) + 2,
        source_group_index=ids(slots, below=1) - 1, source_child_index=ids(slots, below=1) - 1,
        ability_vocab_id=ids(slots, below=1), cost=ids(slots, below=5).float() + 1,
        variant=torch.full((rows, slots), tensors.CANDIDATE_DEPLOY),
        target_mode=torch.full((rows, slots), tensors.TARGET_GRID),
        runtime_features=real(slots, config.candidate_runtime_feature_dim),
        placement=yes(slots, config.board_height, config.board_width), is_building=~yes(slots),
        exclusion_group_id=torch.arange(slots).expand(rows, -1).clone(),
        native_hand_slot=torch.arange(slots).expand(rows, -1).clone(), native_source_entity=ids(slots, below=1) - 1,
        native_visible_card_id=ids(slots, below=9) + 1)
    candidates = tensors.ActionCandidatesV4(**{
        f.name: values.get(f.name, torch.zeros(rows, slots)) for f in fields(tensors.ActionCandidatesV4)})
    two = config.max_micro_actions
    return tensors.UniversalSemanticBatchV4(
        match_scalars=real(config.generic_scalar_dim), own_cards=cards(8), opponent_cards=cards(8),
        towers=tensors.TowerSetV4(ids(6, below=3), ids(6, below=5), ids(6, below=2), real(6, config.tower_feature_dim),
                                  real(6, 2), box(6), yes(6)),
        groups=tensors.BattleGroupSetV4(
            ids(groups, below=CARDS - 2) + 2, ids(groups, below=4), ids(groups, below=2), ids(groups, below=2),
            real(groups, config.group_feature_dim), real(groups, 2), box(groups), yes(groups),
            ids(children, below=5), ids(children, below=groups), ids(children, below=8),
            real(children, config.child_feature_dim), real(children, 2), box(children), real(children), yes(children)),
        active_effects=tensors.ActiveEffectSetV4(
            ids(2, below=EFFECTS - 1) + 1, torch.full((rows, 2), tensors.EFFECT_PARENT_CHILD), ids(2, below=children),
            ids(2, below=2), real(2, len(names.ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES)), yes(2)),
        events=tensors.EventSetV4(ids(3, below=5), ids(3, below=2), ids(3, below=CARDS - 2) + 2, ids(3, below=2),
                                  ids(3, below=groups), ids(3, below=20), real(3, config.event_feature_dim), yes(3)),
        relation_edges=tensors.RelationEdgesV4(ids(5, below=20), ids(5, below=20), ids(5, below=14), yes(5)),
        explicit_spatial_planes=real(config.explicit_spatial_channels, config.board_height, config.board_width),
        previous_action=tensors.PreviousActionV4(
            ids(below=1), ids(below=1), *(ids(two, below=1) for _ in range(5)), ids(two, below=1) - 1,
            ids(two, below=1) - 1, torch.zeros(rows, two, 2), ~yes(two), ~yes(two)),
        candidates=candidates)
