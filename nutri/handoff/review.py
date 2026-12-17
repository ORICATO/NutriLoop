"""A separate review-only allocation over existing submissions, without reassignment of authors."""

from __future__ import annotations

import json
import re
from collections import Counter

from nutri.studio.client import annotation_hash, digest


def validate_reviews(plan, split, ids):
    """Check the entire immutable assignment, including already reviewed exceptions."""
    allowed = {"01", "02", "03"}
    if (
        not isinstance(plan, dict)
        or plan.get("purpose") != "review_only"
        or plan.get("version") != digest({k: v for k, v in plan.items() if k != "version"})
        or plan.get("split") != split
        or set(plan.get("authors", {})) != set(ids)
        or set(plan.get("reviewers", {})) != set(ids)
        or not set(plan.get("open", {})) <= set(ids)
    ):
        raise ValueError("复核分工版本或任务范围不符")
    for uid, author in plan["authors"].items():
        reviewer = plan["reviewers"][uid]
        if author not in allowed | {"AI"} or reviewer not in allowed or reviewer == author:
            raise ValueError("复核人与初标人必须不同")
        if uid in plan["open"]:
            revision, proof = plan["open"][uid]
            if (
                reviewer not in {"02", "03"}
                or type(revision) is not int
                or revision <= 0
                or not re.fullmatch(r"[a-f0-9]{64}", proof)
            ):
                raise ValueError("待复核版本无效")
    return plan


def plan_reviews(split, states):
    """Allocate by count first and then distribute large / dense tasks across the two desks."""
    if not states:
        raise ValueError("无任务")
    authors, reviewers, active = {}, {}, {}
    for uid, s in sorted(states.items()):
        authors[uid] = s["operator"]
        if s["state"] == "approved":
            reviewers[uid] = s["reviewer"]
        elif s["state"] == "submitted":
            active[uid] = [s["revision"], s["result_sha"]]
        else:
            raise ValueError("存在尚未提交或正在返工的任务，禁止将其混入复核包")
    total = len(active)
    if not total:
        raise ValueError("没有待复核任务")
    count, weight = Counter(), Counter()
    # Restrict first: a previous human author never receives their own work.
    peers = ("02", "03")
    forced = {}
    for uid in active:
        if authors[uid] in peers:
            forced[uid] = "03" if authors[uid] == "02" else "02"
    cap2 = max(
        sum(k == "02" for k in forced.values()),
        min((total + 1) // 2, total - sum(k == "03" for k in forced.values())),
    )
    cap = {"02": cap2, "03": total - cap2}

    def cost(uid):
        return states[uid]["bytes"] + int(states[uid]["boxes"]) * 65536

    for uid in sorted(active, key=lambda u: (u not in forced, -cost(u), u)):
        choices = [op for op in peers if op != authors[uid] and count[op] < cap[op]]
        if not choices:
            raise ValueError("无法在独立性约束内分包")
        op = min(choices, key=lambda x: (weight[x], count[x], x))
        reviewers[uid] = op
        count[op] += 1
        weight[op] += cost(uid)
    body = dict(
        purpose="review_only", split=split, authors=authors, reviewers=reviewers, open=active
    )
    return validate_reviews(dict(body, version=digest(body)), split, states)


def eligible(book, uid, actor):
    r = book.roster
    if not (
        r
        and r.get("purpose") == "review_only"
        and uid in r["open"]
        and r["reviewers"][uid] == actor
    ):
        return False
    s = book.state(uid)
    return (
        s["state"] == "submitted"
        and [s["revision"], s["result_sha"]] == r["open"][uid]
        and s["operator"] == r["authors"][uid]
        and s["operator"] != actor
    )


def verify_live(book, uid):
    """Compare exact initial contents before handoff; reject stale platform records on return."""
    s = book.state(uid)
    sample, tid = book.jobs[uid]
    client = book.clients[sample.usage]
    task = book._platform_task(client, tid, uid)
    if (
        task["data"].get("dataset") != book.split
        or task["data"].get("source_digest") != sample.sanitized_sha256
    ):
        raise ValueError("任务与冻结图片不符")
    rows = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if (
        len(rows) != 1
        or rows[0]["id"] != s["annotation_id"]
        or rows[0]["task"] != tid
        or not rows[0].get("completed_by")
        or annotation_hash(rows[0]) != s["result_sha"]
        or rows[0]["result"] != json.loads(s["payload"])
    ):
        raise ValueError(f"{uid} 当前平台标注与分发版本不一致")


def collect_plan(book, entries):
    """Use only the workstation ledger, never the project database of the external platform."""
    with book.db() as db:
        db.execute("BEGIN")
        if db.execute("select 1 from outbox").fetchone():
            raise ValueError("仍有尚未对账的提交")
        states = {}
        for uid in book.jobs:
            s = book.state(uid, db)
            states[uid] = dict(
                s,
                bytes=entries[uid][0].stat().st_size,
                boxes=sum(1 for r in json.loads(s["payload"]) if r["type"] == "rectanglelabels"),
            )
    return plan_reviews(book.split, states)
