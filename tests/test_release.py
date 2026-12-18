"""Validation gates, reversible deployment and concurrent readers, without starting real GPU workers."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

from scripts.assets import ROOT, sha

LIMITS = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())["gate"]


def row(uid="old", **kw):
    return dict(
        dict(
            id=uid,
            mode="native",
            scope="validation",
            version="same",
            images=30,
            device="gpu",
            field_f1=0.80,
            p95_ms=400.0,
            bytes=40000,
            serious=8,
            seed=43,
            dictionary="dict",
            split="group",
            parent=None,
        ),
        **kw,
    )


def test_gate_strict_validation_only_and_frozen_thresholds():
    from nutri.release.gate import admit

    a = row()
    assert admit(row("b", field_f1=0.81, p95_ms=440), a, LIMITS)["passed"]
    for x in (
        dict(serious=9),
        dict(field_f1=0.8),
        dict(field_f1=0.793),
        dict(p95_ms=440.01),
        dict(p95_ms=0),
        dict(p95_ms=float("nan")),
        dict(dictionary="other"),
        dict(split="foreign"),
        dict(version="other"),
        dict(images=40),
        dict(scope="test"),
        dict(device="cpu"),
        dict(field_f1=float("inf")),
    ):
        out = admit(dict(row("b", field_f1=0.81), **x), a, LIMITS)
        assert not out["passed"] and out["reasons"]
    cpu = row(device="cpu", p95_ms=1600)
    compact = row(
        "packed", device="cpu", mode="int8", parent="old", field_f1=0.795, p95_ms=1700, bytes=12000
    )
    assert admit(compact, cpu, LIMITS)["passed"]
    for bad in (
        dict(field_f1=0.79499),
        dict(serious=9),
        dict(p95_ms=1800),
        dict(bytes=40000),
        dict(parent="unrelated"),
    ):
        assert not admit(dict(compact, **bad), cpu, LIMITS)["passed"]


def test_calibration_cannot_borrow_a_holdout_even_if_its_name_is_supplied():
    from nutri.release.optimize import check_calibration

    m = dict(scope="training", training_eligible=True, version="v", ids=["a", "b", "c"])
    assert check_calibration(m, "v", ["b", "a"]) == ["a", "b"]
    for other in (["test"], [], ["b", "b"], ["../1"]):
        with pytest.raises(ValueError):
            check_calibration(m, "v", other)
    for k, val in [("scope", "validation"), ("version", "other"), ("training_eligible", False)]:
        with pytest.raises(ValueError):
            check_calibration(dict(m, **{k: val}), "v", ["a"])


def test_verified_artifact_rejects_wrong_dictionary_hash_and_outside_path(tmp_path):
    from nutri.release.registry import verify_files

    folder = tmp_path / "staged"
    folder.mkdir()
    paths = {}
    for name in ("det", "rec", "dictionary"):
        p = folder / name
        p.write_bytes((name + "-ok").encode())
        paths[name] = dict(path=name, sha256=sha(p), bytes=p.stat().st_size)
    verify_files(folder, paths, paths["dictionary"]["sha256"])
    with pytest.raises(ValueError):
        verify_files(folder, paths, "other")
    for name in ("det", "rec", "dictionary"):
        for key, val in [("path", "../missing"), ("sha256", "abc"), ("bytes", 1)]:
            with pytest.raises(ValueError):
                verify_files(
                    folder,
                    dict(paths, **{name: dict(paths[name], **{key: val})}),
                    paths["dictionary"]["sha256"],
                )


def test_release_ranking_is_not_last_round_and_cannot_use_test():
    from nutri.release.gate import rank

    old = row()
    candidates = [
        old,
        row("strong", field_f1=0.82),
        row("worse", field_f1=0.79),
        row("unsafe", field_f1=0.91, serious=14),
        row("small", field_f1=0.82, serious=7),
        row("fast", field_f1=0.82, serious=7, p95_ms=350),
        row("fast17", field_f1=0.82, serious=7, p95_ms=350, seed=17),
    ]
    assert rank(candidates, old, LIMITS)[0]["id"] == "fast17"
    with pytest.raises(ValueError):
        rank([row("leaked", scope="test")], old, LIMITS)


def test_atomic_switch_rejects_bad_warmup_and_keeps_old_request(tmp_path):
    from nutri.release.deploy import Conflict, Deployments

    entered, finish = threading.Event(), threading.Event()
    closed = []

    class Runner:
        def __init__(self, key):
            self.key = key

        def warm(self):
            if self.key == "fail":
                raise RuntimeError("cold start failure")

        def __call__(self, path, uid):
            if uid == "slow":
                entered.set()
                assert finish.wait(10)
            return {"model": self.key, "uid": uid}

        def close(self):
            closed.append(self.key)

    class Registry:
        initial = "old"

        def get(self, key):
            return row(key, field_f1=0.79 if key == "weak" else (0.80 if key == "old" else 0.82))

        def decision(self, key, against):
            return dict(passed=key != "weak", reasons=["regression"] if key == "weak" else [])

        def create(self, key):
            return Runner(key)

        def list(self):
            return []

    s = Deployments(tmp_path, Registry())
    start = s.deployment_id
    for k, exc in [("weak", ValueError), ("fail", RuntimeError)]:
        with pytest.raises(exc):
            s.promote(k, start)
        assert s.deployment_id == start
    assert "fail" in closed
    with ThreadPoolExecutor(2) as workers:
        old = workers.submit(s, "path", "slow")
        assert entered.wait(3)
        try:
            new = s.promote("better", start)
            assert s.model_id == "better" and "old" not in closed
            assert s("path", "next")["deployment_id"] == new["id"]
            with pytest.raises(Conflict):
                s.rollback(start)
        finally:
            finish.set()
        cached = old.result()
    assert cached["deployment_id"] == start and cached["model"] == "old" and "old" in closed
    restore = s.rollback(new["id"])
    assert restore["model"] == "old" and restore["id"] != start
    assert restore["previous"] == new["id"] and s.model_id == "old"
    s.close()
    other = Deployments(tmp_path, Registry())
    assert other.deployment_id == restore["id"]
    assert other("path", "more")["model"] == "old"
    other.close()
