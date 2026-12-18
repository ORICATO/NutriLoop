"""Read-only previews, selected-only review tools and snapshot consistency guards."""

import sqlite3

import pytest


def test_sheet_output_never_contains_unlocked_answers_or_coarse_feedback(tmp_path):
    from nutri.experiment.contact import compact_field, sheets

    example = dict(
        status="ok",
        value="8.4",
        unit="克",
        nrv_percent="14",
        operator="=",
        reference_status="ok",
        issues=[],
        raw_text={"amount": "8.4克"},
        feedback="must_not_leak",
        truth="private",
    )
    assert compact_field(example) == "8.4克/14"
    assert compact_field(dict(example, reference_status="missing")) == "8.4克/-"
    assert compact_field(dict(example, status="missing")) == "-"
    assert compact_field(dict(example, issues=["invalid_basis"])) == "?"
    assert compact_field(dict(example, issues=["table_count"])) == "*"
    assert compact_field(dict(example, issues=["wrong_unit"], status="review")) == "u8.4克"
    with pytest.raises((ValueError, FileNotFoundError)):
        sheets(2, tmp_path, tmp_path / "out")
    assert not (tmp_path / "out" / "predictions.json").exists()


def test_monitor_is_read_only_and_distinguishes_committed_approval_from_export(tmp_path):
    from scripts.m4_status import counts

    loc = tmp_path
    assert counts(loc) == {} and not (loc / "actions").exists()
    (loc / "actions").mkdir()
    db = loc / "actions/workflow.db"
    with sqlite3.connect(db) as con:
        con.execute("create table latest(uid text,state text)")
        con.executemany(
            "insert into latest values(?,?)", [("one", "approved"), ("two", "submitted")]
        )
    before = db.read_bytes()
    assert counts(loc) == {"approved": 1, "submitted": 1}
    assert db.read_bytes() == before


def test_approval_budget_and_timing_must_match_locked_selection():
    from scripts.verify_m4 import slot_cost

    confirmed = {
        "u": dict(active_ms=1000, boxes=17, texts=16),
        "v": dict(active_ms=2200, boxes=20, texts=19),
    }
    slot = {"additional": ["u", "v"], "review_ms": 3200, "added_boxes": 37, "added_texts": 35}
    slot_cost(slot, confirmed)
    for change in (
        {"review_ms": 1000},
        {"added_boxes": 15},
        {"added_texts": 1},
        {"additional": ["u", "u"]},
    ):
        with pytest.raises(ValueError):
            slot_cost(dict(slot, **change), confirmed)
