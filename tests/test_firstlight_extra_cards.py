"""後來才加入遊戲的卡：接在字彙最後，舊卡的編號與權重完全不變。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model  # noqa: E402
from cr_agent.policy.firstlight_v4.extra_cards import EXTRA_CARDS, ExtraCard, _mechanics, _static  # noqa: E402

BUNDLE = ROOT / "models" / "firstlight" / "catalog_bundle.pt"
WEIGHTS = ROOT / "models" / "firstlight" / "everlight.pt"
pytestmark = pytest.mark.skipif(not BUNDLE.is_file() or not WEIGHTS.is_file(), reason="needs local FirstLight files")


def _original():
    return torch.load(BUNDLE, map_location="cpu", weights_only=False)


def test_feature_formula_reproduces_a_card_the_model_already_knows():
    bundle = _original()
    row = bundle["name_to_vocab"]["royal_giant"]
    card = ExtraCard("royal_giant", 0, 6, 1236, 120, 1.8, 5.0, 45, 1000, False, True, "", "")
    assert torch.equal(_static(card, bundle["card_static"].shape[1]), bundle["card_static"][row])
    different = (_mechanics(card, bundle["card_mechanics"].shape[1]) != bundle["card_mechanics"][row]).nonzero()
    assert different.flatten().tolist() == [7]  # 只差「有覺醒版」這一欄


def test_old_cards_keep_their_ids_and_weights():
    before, after = _original(), load_catalog_bundle(BUNDLE)
    size = len(before["raw_card_ids"])
    assert after["raw_card_ids"][:size] == tuple(before["raw_card_ids"])
    assert len(after["raw_card_ids"]) == size + len(EXTRA_CARDS)
    assert all(after["name_to_vocab"][name] == vocab for name, vocab in before["name_to_vocab"].items())
    assert torch.equal(after["card_static"][: size + 2], before["card_static"])
    old = load_firstlight_model(WEIGHTS, bundle=before, device="cpu").state_dict()
    new = load_firstlight_model(WEIGHTS, bundle=after, device="cpu").state_dict()
    for key, value in old.items():
        assert torch.equal(new[key][: len(value)] if value.ndim else new[key], value), key
    table = new["card_encoder.id_embedding.weight"]
    for card in EXTRA_CARDS:
        names = after["name_to_vocab"]
        assert torch.equal(table[names[card.name]], table[names[card.embedding_from]])


def test_saved_extended_weights_load_again(tmp_path):
    payload = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    net = load_firstlight_model(WEIGHTS, device="cpu")
    payload["model_state_dict"] = net.state_dict()
    path = tmp_path / "policy.pt"
    torch.save(payload, path)
    again = load_firstlight_model(path, device="cpu").state_dict()
    assert all(torch.equal(again[key], value) for key, value in net.state_dict().items())
