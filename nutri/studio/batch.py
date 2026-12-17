"""Permit AI-origin first drafts only for a frozen, explicitly requested set of open jobs.

No operation in this module can review a draft or replace an earlier submission.
The local plan belongs to one exact split and one pair of public API projects.
"""

from __future__ import annotations

import json

from nutri.studio.client import digest


def verify_assignment(book, uid):
    file = book.root.parent / "assisted-batch" / "plan.json"
    if not file.is_file() or book.roster:
        raise ValueError("缺少本次初标范围或任务已交接")
    spec = json.loads(file.read_text())
    ids = spec.get("ids", [])
    existing = spec.get("existing", {})
    public_map = dict(
        version=book.split,
        projects={k: c.project_id for k, c in book.clients.items()},
        tasks={k: v[1] for k, v in book.jobs.items()},
    )
    if (
        spec.get("scope") != "remaining_unlabeled_reference_images"
        or spec.get("actor") != "AI"
        or spec.get("human_review_required") is not True
        or spec.get("split") != book.split
        or spec.get("task_map_digest") != digest(public_map)
        or uid not in ids
        or len(ids) != len(set(ids))
        or set(ids).intersection(existing)
        or set(ids).union(existing) != set(book.jobs)
        or any(book.jobs[k][0].usage not in {"validation", "test"} for k in ids)
    ):
        raise ValueError("禁止超出初标范围、覆盖旧稿或跨版本提交")


def submit_draft(book, uid, regions):
    verify_assignment(book, uid)
    if book.state(uid)["state"] != "new":
        raise ValueError("已标过的任务不改写")
    return book._queue_label(uid, "AI", 0, regions)
