import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_misread_yolo as builder


BASE_NAMES = ["ally_fireball", "enemy_fireball"]
NEW_NAMES = [*BASE_NAMES, "enemy_new_a", "enemy_new_b"]


def write_names(path, names):
    path.write_text(yaml.safe_dump({"names": names}), encoding="utf-8")


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builder, "find_badges", lambda _image: [])
    frame = Path("runs/autoplay/demo/frames/f000001.png")
    frame.parent.mkdir(parents=True)
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[200:240, 100:140, 2] = 220
    assert cv2.imwrite(str(frame), image)
    (frame.parents[1] / "decision.jsonl").write_text("{}\n", encoding="utf-8")
    Path("work").mkdir()
    (Path("work") / "dets.jsonl").write_text(json.dumps([frame.as_posix(), []]) + "\n", encoding="utf-8")
    targets = [{"name": "enemy_fireball", "kind": "flame", "box": [100, 200, 40, 40]}]

    base = Path("base")
    for split in ("train", "real_val"):
        for kind, filename in (("images", "base.jpg"), ("labels", "base.txt")):
            folder = base / kind / split
            folder.mkdir(parents=True)
            (folder / filename).write_bytes(b"base fixture")
    write_names(base / "data.yaml", BASE_NAMES)

    def run(*options, out="out", additional_targets=(), drop=False, absent=False, seed=6):
        chosen = {frame.as_posix(): [*targets, *additional_targets]}
        if absent:
            chosen[frame.as_posix()] = targets
            chosen[frame.with_name("unrecorded.png").as_posix()] = list(additional_targets)
        selection = {"targets": chosen}
        if drop:
            selection["drop"] = [frame.as_posix()]
        (Path("work") / "select.json").write_text(json.dumps(selection), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [
            "build_misread_yolo.py", "--work", "work", "--base", "base",
            "--holdout", "unmatched", "--repeat", "2", "--flames", "2",
            "--seed", str(seed), "--out", out, *options,
        ])
        assert builder.main() == 0
        return Path(out)

    return run


def test_legacy_output_and_flame_rng(dataset):
    out = dataset()
    assert builder.real.load_names(out / "data.yaml") == BASE_NAMES
    labels = out / "labels" / "train"
    expected = "1 0.102649 0.128755 0.066225 0.042918"
    assert {p.name for p in labels.iterdir()} == {
        "base.txt", "miss_demo_f000001_0.txt", "miss_demo_f000001_1.txt",
        "flame_0000.txt", "flame_0001.txt",
    }
    assert (labels / "miss_demo_f000001_0.txt").read_text() == expected
    assert (labels / "miss_demo_f000001_1.txt").read_text() == expected
    assert (labels / "flame_0000.txt").read_text() == expected + "\n0 0.495033 0.114807 0.066225 0.042918"
    assert (labels / "flame_0001.txt").read_text() == expected + "\n1 0.849338 0.908798 0.066225 0.042918"
    assert (labels / "base.txt").samefile(Path("base/labels/train/base.txt"))
    assert (out / "images/real_val/base.jpg").samefile(Path("base/images/real_val/base.jpg"))


def test_rejects_reordered_base_names(dataset):
    write_names(Path("names.yaml"), [*reversed(BASE_NAMES), "enemy_new_a"])
    with pytest.raises(ValueError, match="--names.*--base"):
        dataset("--names", "names.yaml")
    assert not Path("out").exists()


def test_rejects_sparse_names_instead_of_renumbering(dataset):
    write_names(Path("names.yaml"), {0: BASE_NAMES[0], 1: BASE_NAMES[1], 3: "enemy_new_a"})
    with pytest.raises(ValueError, match="類別編號"):
        dataset("--names", "names.yaml")
    assert not Path("out").exists()


def test_rejects_extra_names_mismatch(dataset):
    write_names(Path("names.yaml"), NEW_NAMES)
    Path("extra").mkdir()
    write_names(Path("extra/data.yaml"), BASE_NAMES)
    with pytest.raises(ValueError, match="--extra.*--names"):
        dataset("--names", "names.yaml", "--extra", "extra", "--extra-count", "1")
    assert not Path("out").exists()


def test_balanced_hardlinks_manual_new_box_and_independent_flames(dataset):
    baseline = dataset(out="baseline")
    write_names(Path("names.yaml"), dict(enumerate(NEW_NAMES)))
    extra = Path("extra")
    images, labels = extra / "images/train", extra / "labels/train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    write_names(extra / "data.yaml", NEW_NAMES)
    candidates = {**{f"synth_a{i}": 2 for i in range(7)}, "synth_b0": 3, "synth_b1": 3,
                  "synth_old": 1, "not_synth": 3}
    for stem, class_id in reversed(list(candidates.items())):
        (images / f"{stem}.jpg").write_bytes(b"image fixture")
        (labels / f"{stem}.txt").write_bytes(f"0 0.3 0.3 0.2 0.2\r\n{class_id} 0.5 0.5 0.2 0.2\r\n".encode())
    opts = ("--names", "names.yaml", "--extra", "extra", "--extra-count", "4")
    target = {"name": "enemy_new_b", "kind": "manual", "badge": [220, 277], "box": [200, 280, 40, 36]}
    manual = dataset("--names", "names.yaml", out="manual", additional_targets=[target])
    out = dataset(*opts, additional_targets=[target])
    again = dataset(*opts, out="again", additional_targets=[target])
    different = dataset(*opts, out="different", seed=7, additional_targets=[target])
    assert builder.real.load_names(out / "data.yaml") == NEW_NAMES
    selected = sorted((out / "labels/train").glob("extra_*.txt"))
    assert len(selected) == 4
    assert [p.name for p in selected] == sorted(p.name for p in (again / "labels/train").glob("extra_*.txt"))
    assert [p.name for p in selected] != sorted(p.name for p in (different / "labels/train").glob("extra_*.txt"))
    chosen_counts = Counter()
    for label in selected:
        stem = label.stem.removeprefix("extra_")
        assert stem.startswith(("synth_a", "synth_b"))
        assert label.samefile(labels / f"{stem}.txt")
        assert (out / "images/train" / f"{label.stem}.jpg").samefile(images / f"{stem}.jpg")
        assert label.read_bytes() == (labels / f"{stem}.txt").read_bytes()
        chosen_counts[int(label.read_text().splitlines()[1].split()[0])] += 1
    assert chosen_counts == {2: 2, 3: 2}
    emitted = (out / "labels/train/miss_demo_f000001_0.txt").read_text().splitlines()
    assert emitted[-1] == "3 0.268212 0.212446 0.066225 0.038627"
    for flame in (baseline / "images/train").glob("flame_*.jpg"):
        assert (out / "images/train" / flame.name).read_bytes() == flame.read_bytes()
        label = Path("labels/train") / f"{flame.stem}.txt"
        assert (out / label).read_bytes() == (manual / label).read_bytes()
    with pytest.raises(ValueError, match="--extra-count.*10.*9"):
        dataset(*opts[:-1], "10", out="shortfall")
    assert not Path("shortfall").exists()


def test_missing_size_names_active_target(dataset, capsys):
    write_names(Path("names.yaml"), NEW_NAMES)
    target = {"name": "enemy_new_a", "kind": "manual", "badge": [220, 277]}
    with pytest.raises(ValueError, match="enemy_new_a"):
        dataset("--names", "names.yaml", additional_targets=[target])
    assert "enemy_new_a" in capsys.readouterr().out
    assert not Path("out").exists()


@pytest.mark.parametrize("excluded", ["drop", "never", "absent"])
def test_legacy_ignores_missing_size_for_excluded_target(dataset, excluded):
    target = {"name": "enemy_new_a", "kind": "manual", "badge": [220, 277]}
    options = ("--never", "demo") if excluded == "never" else ()
    out = dataset(*options, drop=excluded == "drop", absent=excluded == "absent", additional_targets=[target])
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert [entry["targets"] for entry in index] == ([["enemy_fireball/flame"]] if excluded == "absent" else [])


def test_sticker_avoids_units_and_labels_what_it_pasted():
    import random

    arena = np.full((900, 600, 3), 90, np.uint8)
    taken = "0 0.5 0.25 1.0 0.5"  # 上半場已有單位
    sticker = np.dstack([np.full((60, 60, 3), 200, np.uint8), np.full((60, 60), 255, np.uint8)])
    badge = np.full((21, 19, 3), 10, np.uint8)
    lines = builder.paste_sticker(arena, [taken], sticker, "enemy_x", (0, 20, 60, 60), badge, {"enemy_x": 3}, random.Random(1))
    kind, cx, cy, w, h = lines[-1].split()
    x, y = int(float(cx) * 600), int(float(cy) * 900)
    assert kind == "3" and y > 450 and arena[y, x].tolist() == [200, 200, 200]
    assert (arena[:450] == 90).all() and (arena == 10).all(axis=2).sum() == 21 * 19
    full = builder.paste_sticker(arena, ["0 0.5 0.5 1 1"], sticker, "enemy_x", (0, 20, 60, 60), badge, {"enemy_x": 3}, random.Random(1))
    assert full is None
