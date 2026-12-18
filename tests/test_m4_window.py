"""M4 may run across midnight, only under its live foreground supervisor."""

import json
import math
import os
from datetime import datetime, timedelta

import pytest


def test_overnight_only_for_explicit_policy():
    from nutri.experiment.train import segment_end
    from nutri.train.window import SHANGHAI, ForegroundWindow, TrainingWindow

    start = datetime(2026, 12, 18, 23, 55, tzinfo=SHANGHAI)
    with pytest.raises(ValueError):
        TrainingWindow.open(start, 6, 10, "local")
    w = ForegroundWindow.open(start, 10, "local")
    later = start + timedelta(hours=12)
    assert w.remaining(later, 43210, "local") == math.inf
    assert w.remaining(later, 9, "local") == 0
    assert w.remaining(later, float("nan"), "local") == 0
    assert w.remaining(later, 43210, "other") == 0
    assert ForegroundWindow.from_dict(w.as_dict()) == w
    assert segment_end(0, 540, math.inf, 50) == 540
    assert segment_end(50, 120, math.inf, 50) == 120
    with pytest.raises(ValueError):
        ForegroundWindow.from_dict(dict(w.as_dict(), mode="training"))


def test_only_supervised_child_can_use_an_active_foreground_session(tmp_path, monkeypatch):
    from nutri.train import common, pair

    audit = tmp_path / "audit"
    audit.mkdir()
    old = audit / "training-window.json"
    old.write_bytes(b"old audit")
    live = audit / "m4-training-window.json"
    monkeypatch.setattr(common, "HOME", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("NUTRI_FOREGROUND_TRAIN", "1")
    with pair.gpu_window("r1", tmp_path, foreground=True) as window:
        monkeypatch.setenv("NUTRI_TRAIN_UID", window.uid)
        with pytest.raises(PermissionError):
            common.require_worker("r1")
        monkeypatch.setattr(common.os, "getppid", os.getpid)
        assert common.require_worker("r1") == math.inf
        with pytest.raises(PermissionError):
            common.require_worker("other")
        with pytest.raises(BlockingIOError):
            with pair.gpu_window("r2", tmp_path, foreground=True):
                pytest.fail("a second job obtained the same device")
    with pytest.raises(PermissionError):
        common.require_worker("r1")
    assert old.read_bytes() == b"old audit"
    assert json.loads(live.read_text())["state"] == "closed"
    with pytest.raises(RuntimeError):
        with pair.gpu_window("r1", tmp_path, foreground=True) as new:
            assert new.uid != window.uid
            raise RuntimeError("interrupted")
    assert json.loads(live.read_text())["state"] == "paused"


def test_archived_training_math_and_shared_initialization_are_fixed(tmp_path):
    from nutri.experiment.train import check_program
    from scripts.assets import ROOT

    for name in ("det", "rec", "common", "preprocess", "worker"):
        p = tmp_path / f"nutri/train/{name}.py"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((ROOT / f"nutri/train/{name}.py").read_bytes())
    check_program(ROOT, tmp_path)
    path = tmp_path / "nutri/train/det.py"
    path.write_text(path.read_text().replace("step + 10)", "step + 11)"))
    with pytest.raises(ValueError):
        check_program(ROOT, tmp_path)
