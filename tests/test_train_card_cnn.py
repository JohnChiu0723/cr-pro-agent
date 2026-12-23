"""手牌分類器的訓練程式。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_card_cnn as tc  # noqa: E402


def _folder(path: Path, names, seed=0):
    path.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for name in names:
        small = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
        cv2.imwrite(str(path / f"{name}.png"), cv2.resize(small, (110, 118), interpolation=cv2.INTER_NEAREST))
    return path


@pytest.mark.parametrize("heavy", (True, False))
def test_augment_keeps_shape_and_input(heavy):
    image = np.full((118, 110, 3), 120, np.uint8)
    for seed in range(20):
        view = tc.augment(image, np.random.default_rng(seed), heavy=heavy)
        assert view.shape == image.shape and view.dtype == np.uint8
    assert (image == 120).all()


def test_grey_card_has_a_lit_sector():
    image = np.zeros((118, 110, 3), np.uint8)
    image[..., 0] = 200
    found = 0
    for seed in range(20):
        view = tc._grey_wipe(image, np.random.default_rng(seed))
        assert (view[..., 0] == view[..., 1]).all() and (view[..., 1] == view[..., 2]).all()
        found += len(np.unique(view)) == 2
    assert found >= 15


def test_class_order_keeps_old_positions(tmp_path):
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"classes": ["knight", "arrows", "empty"]}), encoding="utf-8")
    assert tc.class_order({"empty", "arrows", "knight", "void", "berserker"}, meta) == [
        "knight", "arrows", "empty", "berserker", "void",
    ]


def test_main_is_offline_and_reports_the_held_out_source(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "ROOT", tmp_path)
    monkeypatch.setattr(tc, "_fetch_module", lambda: pytest.fail("不該連網"))
    monkeypatch.setattr(tc, "calibrate_confidence", lambda *a: None)
    names = [f"card{k}" for k in range(8)]
    _folder(tmp_path / "assets/cards", names)
    _folder(tmp_path / "assets/cards_game", [*names, "zz_new"])
    args = ["--device", "cpu", "--epochs", "1", "--copies", "2", "--batch-size", "4"]
    assert tc.main(args) == 0
    meta = json.loads((tmp_path / "runs/card_cnn/card_cnn_meta.json").read_text(encoding="utf-8"))
    assert meta["classes"] == [*names, "zz_new"] and "source_holdout" not in meta
    assert tc.main([*args, "--holdout-source", "cards"]) == 0
    held = json.loads((tmp_path / "runs/card_cnn/card_cnn_meta.json").read_text(encoding="utf-8"))["source_holdout"]
    assert held["cards"] == 8 and 0 <= held["color"] <= 1 and 0 <= held["gray"] <= 1


def test_event_cards_and_tower_troops_are_not_classes(tmp_path):
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"cards": [{"name": "prince"}, {"name": "archers"}]}), encoding="utf-8")
    folder = _folder(tmp_path / "cards", ["prince", "raging_prince", "cannoneer", "archers", "archers_ev1"])
    assert set(tc.load_art([folder], tc.playable_names(pool))) == {"prince", "archers", "archers_ev1"}
    assert tc.playable_names(tmp_path / "none.json") is None


def test_warm_start_moves_old_card_rows_by_name(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    import torch

    from cr_agent.perception.card_cnn import CardSlotCNN

    path = Path(__file__).resolve().parents[1] / "scripts" / "train_card_cnn.py"
    spec = importlib.util.spec_from_file_location("train_card_cnn_warm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old, new = CardSlotCNN(3).eval(), CardSlotCNN(4).eval()
    weights = tmp_path / "card_cnn.pt"
    torch.save({"state_dict": old.state_dict()}, weights)
    (tmp_path / "card_cnn_meta.json").write_text(json.dumps({"classes": ["a", "c", "d"]}), encoding="utf-8")
    module.warm_start(new, ["a", "b", "c", "d"], weights)
    image = torch.rand(2, 3, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(new(image)[:, [0, 2, 3]], old(image))
