"""No preselected real image is allowed to become truth or a hidden evaluation item."""

import numpy as np
import pytest


def test_ctc_blank_repeat_and_dictionary():
    from scripts.read_cells import decode

    outputs = np.eye(4)[[0, 1, 1, 0, 1, 2, 2, 0, 3]]
    assert decode(outputs, ["", "1", ".", "克"]) == ("11.克", 1.0)


def test_selection_guard_and_out_of_bounds():
    from scripts.read_cells import cells

    r = {
        "width": 150,
        "height": 54,
        "uid": "A0012",
        "audit_viewed": True,
        "quarantined": False,
        "preview": "A12",
        "source_id": "off-aws",
    }
    cell = {"uid": "A0012", "preview": "A12", "cells": [["basis", "每100g", [10, 10, 100, 25]]]}
    assert len(cells(r, cell)) == 1
    for invalid in [
        dict(audit_viewed=False),
        dict(uid="A0011"),
        dict(quarantined=True),
        dict(height=20),
    ]:
        with pytest.raises(ValueError):
            cells({**r, **invalid}, cell)


def test_preview_annotations_are_bound_and_not_labels():
    from scripts.audit_data import apply_inspection

    rows = [
        dict(uid="A0012", preview="A01", audit_viewed=True, reviewed=False, source_id="off-aws")
    ]
    notes = [
        dict(
            uid="A0012",
            preview="A01",
            scope="package",
            language="zh",
            disposition="single",
            observation="中文表格",
        )
    ]
    apply_inspection(rows, notes)
    assert rows[0]["reviewed"] is False and not rows[0]["is_crop"]
    with pytest.raises(ValueError):
        apply_inspection(rows, [dict(notes[0], uid="A0099")])
    with pytest.raises(ValueError):
        apply_inspection(rows, notes * 2)


def test_offline_inputs_are_pinned():
    from nutri.data.inventory import RESERVED
    from nutri.data.off import LOCK
    from scripts.audit_data import verify_inputs

    verify_inputs(LOCK, RESERVED)
    with pytest.raises(ValueError):
        verify_inputs(RESERVED, LOCK)
