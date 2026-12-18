"""Portable verification must detect swapped memberships and a spurious gain."""

import copy

import pytest


def test_audit_a_and_b_have_separate_rankings_without_using_answers():
    from scripts.audit_m4 import check_layer

    rows = [
        dict(
            sample=f"item{j}",
            quota=2,
            tie=str(j),
            error=error,
            affected=count,
            A=int(j < 2),
            B=int(j in (2, 3)),
        )
        for j, (error, count) in enumerate([("text", 5), ("none", 0), ("missing", 3), ("unit", 1)])
    ]
    check_layer(rows)
    for key, change in (("A", 0), ("B", 1), ("error", "basis"), ("affected", 0), ("tie", "3")):
        wrong = copy.deepcopy(rows)
        wrong[0][key] = change
        with pytest.raises(ValueError):
            check_layer(wrong)


def test_portable_audit_recomputes_f1_and_rejects_cross_product_counts():
    from scripts.audit_m4 import field_score

    rows = [dict(product=str(j), tp=4, fp=1, fn=1) for j in range(30)]
    assert field_score(rows) == pytest.approx(0.8)
    for key, new in (("tp", 3), ("fp", -1), ("product", "2"), ("fn", 0)):
        bad = copy.deepcopy(rows)
        bad[0][key] = new
        with pytest.raises(ValueError):
            field_score(bad)


def test_checked_archive_copy_rejects_corruption_and_extraneous_files(tmp_path):
    from scripts.assets import sha
    from scripts.m4_archive import verify_copy

    x = tmp_path / "weights.bin"
    x.write_bytes(b"ok")
    expected = {x.name: sha(x)}
    verify_copy(tmp_path, expected)
    x.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_copy(tmp_path, expected)
    x.write_bytes(b"ok")
    (tmp_path / "unknown").write_bytes(b"unlisted")
    with pytest.raises(ValueError):
        verify_copy(tmp_path, expected)
