"""Regression cases for the independent M1 review."""

import json
from dataclasses import replace

import numpy as np
import pytest


@pytest.mark.parametrize(
    "key,text",
    [
        ("a2", "８ ４克"),
        ("a2", "８　4 g"),
        ("b", "每份２ ５克"),
        ("p2", "１ ６％"),
        ("p2", "1　６％"),
    ],
)
def test_mixed_width_numeric_gaps_are_not_merged(five, key, text):
    from nutri.fields.parse import parse

    row = parse([replace(r, text=text) if r.region_id == key else r for r in five])[1]
    if key == "p2":
        assert row.reference_status == "review" and row.nrv_percent is None
    else:
        assert row.needs_review and (row.value is None or row.basis is None)


def test_empty_name_row_id_does_not_hide_conflicting_ids(five):
    from nutri.fields.parse import parse

    ids = {"a2": "r2", "p2": "r3"}
    row = parse([replace(r, row_id=ids.get(r.region_id)) for r in five])[1]
    assert row.needs_review and "row_conflict" in row.issues
    assert row.reference_status == "review" and row.nrv_percent is None
    assert row.evidence["amount"] == "a2" and row.evidence["reference"] == "p2"


def test_reject_indirectly_excluded_member_without_its_parent():
    from nutri.data.split import assert_disjoint

    other = dict(
        product_group="another",
        sha256="7" * 64,
        pixel_sha256="8" * 64,
        official_holdout=False,
        quarantined=True,
        source_split="train",
    )
    with pytest.raises(ValueError):
        assert_disjoint({"train": [other]})


def test_ambient_pytest_filter_cannot_silence_a_module(monkeypatch, tmp_path):
    from scripts.verify_m1 import check_suite, suite_environment

    monkeypatch.setenv("PYTEST_ADDOPTS", "--ignore=tests/test_host.py")
    env = suite_environment(tmp_path)
    assert not env.get("PYTEST_ADDOPTS")
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    all_ids = ["tests/a.py::test_a", "tests/test_host.py::test_b"]
    with pytest.raises(ValueError):
        check_suite(all_ids, all_ids[:1], all_ids[:1], 1)
    with pytest.raises(ValueError):
        check_suite(all_ids, all_ids, all_ids[:1], 1)
    with pytest.raises(ValueError):
        check_suite(all_ids, all_ids, [all_ids[0], all_ids[0]], 2)
    assert check_suite(all_ids, all_ids, all_ids[::-1], 2)


def test_optimizer_must_match_values_before_another_step():
    from scripts.probe import optimizer_signature

    first = {0: {"momentum_buffer": np.array([0.1, 0.2], dtype="float32")}}
    fresh = {0: {"momentum_buffer": np.array([0.0, 0.0], dtype="float32")}}
    assert optimizer_signature(first) != optimizer_signature(fresh)
    assert optimizer_signature(first) == optimizer_signature(first.copy())
    assert optimizer_signature(first)["tensors"] == 1
    with pytest.raises(ValueError):
        optimizer_signature({})


def test_gpu_record_rejects_missing_or_mismatched_moments(tmp_path):
    from scripts.doctor import validate_gpu_receipt
    from scripts.verify_m1 import BUNDLE

    r = json.loads((BUNDLE / "host.json").read_text())
    p = tmp_path / "host.json"
    r["probes"]["torch"]["optimizer_loaded_sha256"] = "b" * 64
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        validate_gpu_receipt(p)


@pytest.mark.parametrize("problem", ["prediction", "reordered", "note", "totals"])
def test_verify_recomputes_each_observation(tmp_path, problem):
    import shutil

    from scripts.verify_m1 import BUNDLE, verify

    dst = tmp_path / "audit"
    shutil.copytree(BUNDLE, dst)
    path = dst / "dev-cells.json"
    doc = json.loads(path.read_text())
    first = doc["records"][0]
    if problem == "prediction":
        first["prediction"] = "typo"
    if problem == "reordered":
        doc["records"].reverse()
    if problem == "note":
        first["visual_note"] = "different"
    if problem == "totals":
        doc["same_by_kind"]["amount"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        verify(dst)


@pytest.mark.parametrize("column", ["uid", "product_group", "duplicate_group", "sha256"])
def test_exclusion_overlap_uses_every_shared_identity(tmp_path, column):
    import csv
    import shutil

    from scripts.verify_m1 import BUNDLE, verify

    dst = tmp_path / "audit"
    shutil.copytree(BUNDLE, dst)
    with (dst / "development-exclusions.csv").open(encoding="utf-8-sig") as src:
        reserved = next(csv.DictReader(src))
    with (dst / "screening.csv").open(encoding="utf-8-sig") as src:
        entries = list(csv.DictReader(src))
    entries[0][column] = reserved[column]
    with (dst / "screening.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=entries[0])
        writer.writeheader()
        writer.writerows(entries)
    with pytest.raises(ValueError):
        verify(dst)


def test_no_development_sample_outside_quarantine(tmp_path):
    import shutil

    from scripts.verify_m1 import BUNDLE, verify

    dst = tmp_path / "audit"
    shutil.copytree(BUNDLE, dst)
    path = dst / "development-exclusions.csv"
    text = path.read_text(encoding="utf-8-sig")
    path.write_text(text.replace("A4242,", "A9999,"), encoding="utf-8-sig")
    with pytest.raises(ValueError):
        verify(dst)


def test_ocr_evidence_scope_cannot_change(tmp_path):
    import shutil

    from scripts.verify_m1 import BUNDLE, verify

    dst = tmp_path / "audit"
    shutil.copytree(BUNDLE, dst)
    path = dst / "dev-cells.json"
    record = json.loads(path.read_text())
    record["detection"] = "automatic"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verify(dst)
