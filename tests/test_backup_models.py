import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import backup_models  # noqa: E402


def _file(path, text, age=3600):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    when = time.time() - age
    os.utime(path, (when, when))


def test_copies_once_and_keeps_every_version(tmp_path):
    source, target = tmp_path / "src", tmp_path / "bak"
    policy = source / "runs/crforge/x/round-1/policy.pt"
    _file(policy, "one")
    _file(source / "runs/crforge/x/best.pt", "never opened")
    _file(source / "runs/crforge/x/state.json", "never opened")
    run = lambda: backup_models.backup(source, target, backup_models.PATTERNS)
    assert len(run()["copied"]) == 1
    assert run()["kept"] == 1
    _file(policy, "two!", age=1800)
    assert len(run()["copied"]) == 1
    assert run()["copied"] == []
    assert sorted(p.read_text() for p in target.rglob("*.pt")) == ["one", "two!"]


def test_skips_files_still_being_written(tmp_path):
    _file(tmp_path / "src/models/new.pt", "x", age=5)
    result = backup_models.backup(tmp_path / "src", tmp_path / "bak", backup_models.PATTERNS)
    assert result["busy"] and not (tmp_path / "bak").exists()


def test_target_must_be_outside(tmp_path):
    with pytest.raises(SystemExit):
        backup_models.main(["--source", str(tmp_path), "--target", str(tmp_path / "b")])
