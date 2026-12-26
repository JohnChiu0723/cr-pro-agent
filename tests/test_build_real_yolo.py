"""偵測器訓練集的類別編號與新單位切片。"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_real_yolo as builder  # noqa: E402


def test_new_classes_never_move_old_ids():
    base = ["ally_knight", "enemy_knight", "ally_zap", "enemy_zap"]
    names = builder.extend_names(base, ["ally_berserker", "enemy_archers", "ally_knight"])
    assert names[:4] == base
    assert names[4:] == ["ally_archers", "ally_berserker", "enemy_archers", "enemy_berserker"]


def test_extra_sprites_cover_both_sides_and_are_placed(tmp_path):
    folder = tmp_path / "ronin"
    folder.mkdir()
    sprite = np.zeros((60, 50, 4), np.uint8)
    sprite[10:50, 10:40] = (230, 120, 20, 255)
    cv2.imwrite(str(folder / "a.png"), sprite)
    extra = builder.load_extra_sprites(tmp_path, 1.0)
    assert set(extra) == {"ally_ronin", "enemy_ronin"}
    red, plain = extra["enemy_ronin"]
    assert red[30, 25, 2] > 180 > red[30, 25, 0] and plain[30, 25, 0] > 180
    assert (extra["ally_ronin"][0][30, 25, :3] == (230, 120, 20)).all()
    plate = np.full((770, 600, 3), 120, np.uint8)
    bar = np.full((8, 40, 4), 255, np.uint8)
    bars = {"bar-level": {"ally": [bar], "enemy": [bar]}, "bar": {"ally": [bar], "enemy": [bar]}}
    class_of = {"ally_ronin": 7, "enemy_ronin": 9}
    seen = set()
    for seed in range(6):
        _image, lines = builder.compose(plate, extra, bars, class_of, set(), random.Random(seed), sorted(extra), 1.0)
        seen |= {int(line.split()[0]) for line in lines}
    assert seen == {7, 9}
