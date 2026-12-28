"""Separate observed training signals from parsing and reference-value diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from nutri.experiment.diagnostics import reason
from nutri.experiment.evaluate import classify
from nutri.experiment.matched import Signal
from nutri.experiment.select import PRIORITY
from nutri.fields.parse import compact
from nutri.fields.refine import resolve
from nutri.fields.types import NUTRIENTS
from nutri.studio.timing import iou


@dataclass(frozen=True)
class Diagnosis:
    signal: Signal
    fields: dict[str, str]


def match_cells(labels, readings):
    """Maximize the number of valid matches first, then total IoU."""
    if not readings or not labels:
        return {}
    weights = np.array(
        [[iou(a.box, b.box) if a.kind == b.kind else 0.0 for b in readings] for a in labels]
    )
    allowed = weights >= 0.5
    edges = np.where(allowed, weights + min(weights.shape) + 1, 0)
    rows, cols = linear_sum_assignment(edges, maximize=True)
    return {
        labels[i].region_id: readings[j] for i, j in zip(rows, cols, strict=True) if allowed[i, j]
    }


def diagnose(expected, labels, observed, *, raw=()):
    """This requires a reviewed correction. No inference-only self-grading."""
    truth = {f.nutrient: f for f in expected}
    refs = {r.region_id: r for r in labels}
    tables = [r.region_id for r in labels if r.kind == "table"]
    if (
        set(truth) != set(NUTRIENTS)
        or len(expected) != 5
        or len(tables) != 1
        or len(refs) != len(labels)
        or len({x.image_id for x in (*expected, *labels, *observed)}) != 1
        or any(f.status != "ok" for f in expected)
    ):
        raise ValueError("需要同一款商品完整的核准含量与唯一的证据框")
    # Strip row identity and confidence estimates. The ideal path must still
    # solve the same geometry and parsing problem from just boxes and text.
    ideal = [
        replace(r, row_id=None, basis_id=None, detection_confidence=None, ocr_confidence=None)
        for r in labels
    ]
    oracle = {f.nutrient: f for f in resolve(ideal, mode="full").fields}
    actual = {f.nutrient: f for f in resolve(observed, mode="full", raw=raw).fields}
    aligned = match_cells(labels, observed)
    present = any(r.kind == "table" for r in observed)
    details, priorities, evidence = {}, [], set()
    count = 0
    for key in NUTRIENTS:
        gt, out = truth[key], actual[key]
        kind = reason(classify(gt, out, present), out.issues)
        if kind == "correct":
            if out.reference_status == "ok" and out.nrv_percent == gt.nrv_percent:
                details[key] = "correct"
            else:
                details[key] = "nrv_only"
                priorities.append("text")
            continue
        if kind in ("basis", "unit"):
            priorities.append(kind)
        elif kind in ("name_missing", "table_missing"):
            priorities.append("missing")
        elif kind == "amount_or_row":
            priorities.append("row")
        else:
            priorities.append("text")
        if classify(gt, oracle[key], True) != "correct":
            details[key] = "parser"
            continue
        cells = [tables[0], *(gt.evidence.get(k) for k in ("basis", "name", "amount"))]
        if any(uid not in refs for uid in cells):
            raise ValueError("核准字段没有对应证据")
        causes = set()
        for uid in cells:
            if uid not in aligned:
                causes.add("det")
            elif refs[uid].kind != "table" and compact(refs[uid].text) != compact(
                aligned[uid].text
            ):
                causes.add("ocr")
        if causes:
            count += 1
            evidence.update(causes)
        details[key] = "both" if len(causes) == 2 else next(iter(causes), "unresolved")
    priority = max(priorities, key=PRIORITY.get, default="none")
    utility = (2 if count else 0) + int(count >= 2) + int(len(evidence) == 2)
    return Diagnosis(Signal(priority, len(priorities), utility), details)
