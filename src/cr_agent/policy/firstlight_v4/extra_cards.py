"""遊戲後來新增、原始字彙沒有的卡。接在最後面，舊卡的編號與權重都不動。

數值特徵由 17.456 版遊戲數值表換算（11 級）；沒學過的 id 向量與機制描述，
先借用最接近的舊卡當起點，之後由訓練自己調整。
"""

from __future__ import annotations

from typing import NamedTuple

import torch


LEVEL_11 = 2.56


class ExtraCard(NamedTuple):
    name: str
    raw_id: int
    cost: int
    hitpoints: int  # 1 級
    damage: int
    hit_speed_s: float
    range_tiles: float
    speed: int
    projectile_speed: int
    champion: bool
    buildings_only: bool
    embedding_from: str
    profile_from: str


EXTRA_CARDS = (
    # 會飛、只打建築、遠程：行為最像氣球，攻擊方式最像皇家巨人。
    ExtraCard("minion_giant", 26000107, 4, 710, 60, 1.7, 4.0, 60, 600, False, True, "balloon", "royal_giant"),
    # 高血量、高單發的近戰英雄。
    ExtraCard("barbarian_king", 26000108, 7, 1375, 164, 1.4, 1.6, 60, 0, True, False, "pekka", "pekka"),
)


def _static(card: ExtraCard, width: int) -> torch.Tensor:
    damage = int(card.damage * LEVEL_11)
    row = torch.zeros(width)
    row[:9] = torch.tensor([
        card.cost / 10, int(card.hitpoints * LEVEL_11) / 5000, damage / 1000,
        damage / card.hit_speed_s / 1000, card.hit_speed_s / 5, card.range_tiles / 10,
        card.speed / 1000, 0.2, 0.1,
    ])
    row[10] = card.projectile_speed / 10000
    row[14] = row[29] = 1.0
    return row


def _mechanics(card: ExtraCard, width: int) -> torch.Tensor:
    row = torch.zeros(width)
    row[3 if card.champion else 0] = 1.0
    row[4] = 1.0
    row[6] = float(card.buildings_only)
    row[11] = float(card.projectile_speed > 0)
    return row


def extend_bundle(bundle: dict) -> dict:
    """回傳加上新卡的目錄束；已經有的卡不重複加。"""
    names = dict(bundle.get("name_to_vocab") or {})
    raw_ids = tuple(int(value) for value in bundle["raw_card_ids"])
    missing = [card for card in EXTRA_CARDS if card.raw_id not in raw_ids]
    if not missing or any(source not in names for card in missing for source in (card.embedding_from, card.profile_from)):
        return bundle
    static, mechanics = bundle["card_static"], bundle["card_mechanics"]
    forms = [tuple(row) for row in bundle["card_form_profile_ids"]]
    sources = dict(bundle.get("extra_embedding_from") or {})
    for card in missing:
        vocab = 2 + len(raw_ids)
        raw_ids += (card.raw_id,)
        names[card.name] = names[card.name.replace("_", "")] = vocab
        static = torch.cat((static, _static(card, static.shape[1]).to(static)[None]))
        mechanics = torch.cat((mechanics, _mechanics(card, mechanics.shape[1]).to(mechanics)[None]))
        base = forms[names[card.profile_from]][0]
        forms.append((base,) * len(forms[0]))
        sources[vocab] = names[card.embedding_from]
    return {
        **bundle, "raw_card_ids": raw_ids, "name_to_vocab": names, "card_static": static,
        "card_mechanics": mechanics, "card_form_profile_ids": tuple(forms), "extra_embedding_from": sources,
    }


def extend_state_dict(state: dict, bundle: dict) -> dict:
    """舊權重的 id 向量表比字彙短時，用借來的那張舊卡補齊；其他權重原樣。"""
    sources = bundle.get("extra_embedding_from") or {}
    result = dict(state)
    for key, value in state.items():
        if not key.endswith("card_encoder.id_embedding.weight"):
            continue
        extra = [sources[vocab] for vocab in sorted(sources) if vocab >= len(value)]
        if extra:
            result[key] = torch.cat((value, value[extra]))
    return result
