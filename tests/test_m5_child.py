"""Building an incremental view must never allow held-out data or a wrong parent."""

from dataclasses import replace

import pytest


def test_clean_worker_import_never_needs_offline_return_secrets_or_crypto(tmp_path):
    import os
    import subprocess
    import sys

    from scripts.assets import ROOT

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, scripts.m5_worker; assert 'nutri.handoff.crypto' not in sys.modules",
        ],
        cwd=ROOT,
        env=dict(os.environ, NUTRI_HOME=str(tmp_path), PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-1400:]


def test_confirmed_child_contains_only_eligible_new_reviews(tmp_path, five):
    from test_iteration import make

    from nutri.service.evolve import verified_additions
    from nutri.studio.reference import truth

    q, it, ls, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    proof = it.register(body["uid"], 2, "12345678", True)
    i = it.start_iteration([proof["review_id"]])
    pairs = it.confirm(i, with_results=True)
    result = verified_additions(pairs, isolated=False)
    assert len(result) == 1 and len(truth(result[0].sample, result[0].regions)) == 5
    assert result[0].sample.usage == "feedback" and result[0].approval["reviewer"] == "01"
    assert result[0].sample.source_id == "live-reviewed"
    for change in (
        dict(source="demo"),
        dict(source="validation"),
        dict(source="synthetic_fixture"),
        dict(result_sha="bad"),
        dict(actor="AI"),
        dict(revision=1),
    ):
        with pytest.raises(ValueError):
            verified_additions([(dict(proof, **change), pairs[0][1])], isolated=False)
    with pytest.raises(ValueError):
        verified_additions(pairs, isolated=True)
    with pytest.raises(ValueError):
        verified_additions(pairs * 2, isolated=False)


def test_iteration_uses_approved_parent_and_verified_delta_only(tmp_path, five):
    from test_snapshot import fixture

    from nutri.service.evolve import check_union

    r = fixture(tmp_path, five)
    old = replace(r, sample=replace(r.sample, usage="cold"), approval={"decision": "approved"})
    new = replace(
        r,
        sample=replace(
            r.sample,
            usage="feedback",
            source_id="live-reviewed",
            image_id="extra",
            product_group="group2",
            sha256="e" * 64,
            sanitized_sha256="f" * 64,
        ),
        approval={"decision": "approved"},
    )
    assert check_union([old], [new], False) == ["demo-01", "extra"]
    for wrong in (
        replace(old, sample=replace(old.sample, usage="test")),
        replace(old, approval=None),
    ):
        with pytest.raises(ValueError):
            check_union([wrong], [new], False)
    for bad in [
        dict(usage="demo"),
        dict(source_id="synthetic-only"),
        dict(product_group=old.sample.product_group),
        dict(image_id="demo-01"),
        dict(sanitized_sha256=old.sample.sanitized_sha256),
    ]:
        with pytest.raises(ValueError):
            check_union([old], [replace(new, sample=replace(new.sample, **bad))], False)


def test_fixture_has_deterministic_truth_no_human_identity(tmp_path):
    from scripts.smoke_iteration import fixture

    a, rows = fixture(0)
    b, other = fixture(0)
    assert a == b and rows == other and len(rows) == 17
    assert all(r.image_id == "synthetic" and r.detection_confidence is None for r in rows)
    with pytest.raises(ValueError):
        fixture(-1)
