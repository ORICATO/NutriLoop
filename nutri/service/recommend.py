"""Operator-requested training advice. No inference, registration or queue mutation."""

from __future__ import annotations

import json
from collections import Counter

from nutri.experiment.actionable import diagnose
from nutri.experiment.select import ticket
from nutri.fields.types import Region
from nutri.service.evolve import verified_additions
from nutri.studio.client import digest
from nutri.studio.reference import truth


def training_signal(sample, labels, original):
    if sample.image_id != original["image_sha256"] or original["source"] != "live_unverified":
        raise ValueError("只接受同一商品的已核准反馈")
    result = diagnose(
        truth(sample, labels),
        labels,
        [Region(**r) for r in original["regions"]],
        raw=original.get("raw", ()),
    )
    return dict(
        score=result.signal.utility,
        fields=result.fields,
        counts=dict(Counter(result.fields.values())),
        affected=result.signal.affected,
    )


def choose(items, limit):
    """Use only verified, positive training signals. Reserve one in five for exploration."""
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("一次推荐 1 至 20 款")
    ranked = sorted(
        (r for r in items if r["status"] == "scored" and r["score"] > 0),
        key=lambda r: (-r["score"], ticket("feedback-tie", r["review_id"])),
    )
    slots = min(len(ranked), limit)
    count = slots - slots // 5
    explore = sorted(ranked[count:], key=lambda r: ticket("feedback-explore", r["review_id"]))
    return [r["review_id"] for r in ranked[:count] + explore[: slots - count]]


def advise(iterations, limit):
    """Re-check platform approval before computing advisory-only scores."""
    if iterations.isolated or type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("只为已核准的真实回流推荐 1 至 20 款")
    active = iterations.model.state()
    rows = iterations._free()
    items = []
    invalidated = 0
    for row in rows:
        try:
            proof, labels = iterations._verified(row["uid"], row["revision"], row["product"])
            if proof != json.loads(row["proof"]) or proof["review_id"] != row["rid"]:
                raise ValueError("核准信息已变化")
            shot = iterations.queue.details(row["uid"])["original"]
            if digest(shot) != proof["snapshot"]:
                raise ValueError("原始预测已变化")
            if shot["model"] != active["model"] or shot["deployment_id"] != active["id"]:
                items.append(dict(review_id=row["rid"], status="other_model", score=0))
                continue
            (review,) = verified_additions([(proof, labels)], isolated=False)
            values = training_signal(review.sample, review.regions, shot)
            items.append(dict(review_id=row["rid"], status="scored", **values))
        except ValueError:
            invalidated += 1
    current = iterations.model.state()
    if (current["model"], current["id"]) != (active["model"], active["id"]):
        raise ValueError("计算期间部署已切换，请刷新后重新推荐")
    # No long-lived database lock during platform calls. A task may have been
    # reserved or reopened since the first read. Enqueue always verifies again.
    free = {r["rid"]: r for r in iterations._free()}
    for item in items:
        row = free.get(item["review_id"])
        if not row:
            raise ValueError("候选已被占用，请刷新后重新推荐")
        ticket_row = iterations.queue.ticket(row["uid"])
        if ticket_row["revision"] != row["revision"] or ticket_row["state"] != "reviewed":
            raise ValueError("复核版本已变化，请刷新后重新推荐")
    return dict(
        items=items,
        selected=choose(items, limit),
        invalidated=invalidated,
        deployment=active["id"],
        limit=limit,
        queued=False,
    )
