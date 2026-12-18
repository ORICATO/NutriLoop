"""Paired timing experiment on isolated images, with independent reference annotations."""

from __future__ import annotations

import math
import random
from collections import Counter
from statistics import mean, median

import numpy as np
from scipy.optimize import linear_sum_assignment

from nutri.fields.parse import compact


def design(ids, seed=17):
    if len(ids) != 12 or len(set(ids)) != 12:
        raise ValueError("需要 12 张不同的独立计时图")
    result = {}
    for actor in ("02", "03"):
        rows = [
            dict(uid=uid, condition="manual" if (i < 6) == (actor == "02") else "assisted")
            for i, uid in enumerate(ids)
        ]
        random.Random(seed + int(actor)).shuffle(rows)
        result[actor] = rows
    return result


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    den = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / den if den > 0 else 0.0


def match(reference, trial, threshold=0.5):
    """Maximize count first, then overlap. A proposed box can cover at most one target."""
    if not reference or not trial:
        return []
    scores = np.zeros((len(reference), len(trial)))
    for i, r in enumerate(reference):
        for j, t in enumerate(trial):
            if t["kind"] != r["kind"]:
                continue
            overlap = iou(r["box"], t["box"])
            if overlap >= threshold:
                scores[i, j] = 1 + min(scores.shape) + overlap
    a, b = linear_sum_assignment(scores, maximize=True)
    return [(int(i), int(j)) for i, j in zip(a, b) if scores[i, j] > 0]


def check_time(r):
    for k in ("active_ms", "wait_ms", "pause_ms", "total_ms"):
        if type(r.get(k)) not in (int, float) or not math.isfinite(r[k]) or r[k] < 0:
            raise ValueError("计时记录不完整")
    if (
        r["active_ms"] <= 0
        or abs(r["total_ms"] - sum(r[k] for k in ("active_ms", "pause_ms", "wait_ms"))) > 5
        or r.get("confirmed") is not True
    ):
        raise ValueError("时间分项不一致或未由操作者确认")


def association_count(reference, regions, matched):
    """One complete name/amount/(printed NRV) group linked to the matched basis.

    Region and row identifiers are local to an annotation. Compare memberships
    through the IoU matching rather than requiring matching literal row IDs.
    """
    names = [(i, r) for i, r in enumerate(reference) if r["kind"] == "name" and r.get("row_id")]
    anchors = {x.get("region_id"): i for i, x in enumerate(reference) if x["kind"] == "basis"}
    good = 0
    for i, name in names:
        group = [k for k, r in enumerate(reference) if r.get("row_id") == name["row_id"]]
        header = anchors.get(name.get("basis_id"))
        if header not in matched or not all(k in matched for k in group):
            continue
        base = regions[matched[header]].get("region_id")
        row = regions[matched[i]].get("row_id")
        submitted = {k for k, x in enumerate(regions) if x.get("row_id") == row}
        expected = {matched[k] for k in group}
        if (
            row
            and base
            and submitted == expected
            and all(regions[k].get("basis_id") == base for k in expected)
        ):
            good += 1
    return good, len(names)


def summarize_trials(trials, reference):
    """No benchmark if a member, photo, condition or confirmation is missing."""
    if len(trials) != 24 or len(reference) != 12:
        raise ValueError("尚未集齐 12 张图的 24 次计时与独立参考")
    expected = {
        (e["uid"], op): e["condition"]
        for op, rows in design(list(reference), 17).items()
        for e in rows
    }
    seen = set()
    reports = []
    for r in trials:
        uid, op = r["uid"], r["annotator"]
        tag = uid, op
        if tag in seen or tag not in expected or r["condition"] != expected[tag]:
            raise ValueError("重复、越权或实验条件错配")
        seen.add(tag)
        check_time(r)
        ref = reference[uid]
        boxes = r["regions"]
        if not ref:
            raise ValueError("缺少独立参考")
        pairs = match(ref, boxes)
        ids = {i: j for i, j in pairs}
        linked, total = association_count(ref, boxes, ids)
        readable = [
            i
            for i, x in enumerate(ref)
            if x["kind"] != "table" and x.get("readability", "readable") == "readable"
        ]
        correct = sum(
            i in ids and compact(boxes[ids[i]].get("text", "")) == compact(ref[i]["text"])
            for i in readable
        )
        reports.append(
            dict(
                uid=uid,
                annotator=op,
                condition=r["condition"],
                reference=len(ref),
                detected=len(boxes),
                matched=len(pairs),
                missed=len(ref) - len(pairs),
                extra=len(boxes) - len(pairs),
                readable=len(readable),
                correct=correct,
                linked=linked,
                reference_rows=total,
                **{k: r[k] for k in ("active_ms", "pause_ms", "wait_ms", "total_ms")},
            )
        )
    pairs = []
    for uid in reference:
        by_cond = {t["condition"]: t for t in reports if t["uid"] == uid}
        manual = by_cond["manual"]["active_ms"]
        assisted = by_cond["assisted"]["active_ms"]
        pairs.append(
            dict(uid=uid, manual_ms=manual, assisted_ms=assisted, saved_ms=manual - assisted)
        )
    result = {"paired_images": len(reference), "rows": reports, "paired_deltas": pairs}
    for mode in ("manual", "assisted"):
        grp = [r for r in reports if r["condition"] == mode]
        s = {
            key: sum(r[key] for r in grp)
            for key in (
                "missed",
                "reference",
                "extra",
                "readable",
                "correct",
                "matched",
                "linked",
                "reference_rows",
            )
        }
        result[mode] = dict(
            **s,
            images=len(grp),
            operators=dict(Counter(x["annotator"] for x in grp)),
            mean_active_s=mean(t["active_ms"] for t in grp) / 1000,
            median_active_s=median(t["active_ms"] for t in grp) / 1000,
            mean_total_s=mean(t["total_ms"] for t in grp) / 1000,
            mean_wait_s=mean(t["wait_ms"] for t in grp) / 1000,
            mean_pause_s=mean(t["pause_ms"] for t in grp) / 1000,
            row_accuracy=s["linked"] / s["reference_rows"] if s["reference_rows"] else None,
            miss_rate=s["missed"] / s["reference"],
            full_text_accuracy=s["correct"] / s["readable"] if s["readable"] else None,
        )
    base = result["manual"]
    aid = result["assisted"]
    result["saved_fraction"] = 1 - aid["mean_active_s"] / base["mean_active_s"]
    result["miss_reduction_pp"] = 100 * (base["miss_rate"] - aid["miss_rate"])
    return result
