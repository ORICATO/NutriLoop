"""Reconstruction requires the original triplet and exact, named parameter comparisons."""

import numpy as np
import pytest


def test_parameter_equality_ignores_container_but_not_tensor_bytes():
    from scripts.m6_tensors import compare_arrays

    a = {"z": np.array(42), "a": np.array([1.5, 2], dtype=np.float32)}
    r = compare_arrays(a, dict(reversed(list(a.items()))))
    assert r["equal"] and r["tensors"] == 2 and r["values"] == 3
    assert r["original"] == r["repeat"] and r["different_values"] == 0
    r = compare_arrays(a, dict(a, a=np.array([1.25, 2], dtype=np.float32)))
    assert not r["equal"] and r["max_abs"] == 0.25 and r["different_values"] == 1
    for bad in (
        {"z": a["z"]},
        dict(a, z=np.array([42])),
        dict(a, a=np.array([1.5, 2])),
        dict(a, a=np.array([np.nan, 2], dtype=np.float32)),
    ):
        with pytest.raises(ValueError):
            compare_arrays(a, bad)


def test_retrain_rejects_mutated_identity_and_copy_in_formal_folder(tmp_path):
    from nutri.studio.client import digest
    from scripts.m6_retrain import check_work, identity_for

    o = dict(
        mode="baseline",
        seed=17,
        dataset="data",
        source={"commit": "hist"},
        recipe={"mode": "baseline", "seed": 17},
        initial=["det", "rec"],
        dictionary="dict",
        split="s",
    )
    c = dict(o, binding=digest(o), id="m", weights={})
    assert identity_for(c) == o
    for patch in [
        {"recipe": {}},
        {"seed": 43},
        {"dataset": "other"},
        {"source": {}},
        {"mode": "copy"},
        {"binding": "x"},
    ]:
        with pytest.raises(ValueError):
            identity_for(dict(c, **patch))
    work = tmp_path / "copy"
    work.mkdir()
    check_work(work)
    for name in ["evaluation", "data/test", "data/validation", "m2/private/frozen/test"]:
        p = work / name
        p.mkdir(parents=True)
        with pytest.raises(ValueError):
            check_work(work)
        p.rmdir()


def test_archived_training_still_requires_foreground_ownership(monkeypatch):
    from scripts.m6_supervisor import bind_supervisor

    monkeypatch.delenv("NUTRI_TRAIN_UID", raising=False)
    with pytest.raises(PermissionError):
        bind_supervisor()
