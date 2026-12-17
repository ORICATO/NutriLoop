"""Allocate the 70 independent reference tasks, preserving work that already exists."""

import json
import sqlite3
from collections import Counter
from pathlib import Path

from nutri.data.intake import store_bytes
from nutri.studio.client import digest

CAPACITY = {"01": 24, "02": 23, "03": 23}
CROSS_CHECK = {"01": "02", "02": "03", "03": "01"}


def roster_for(split, authors):
    if not authors or any(op not in CAPACITY for op in authors.values()):
        raise ValueError("成员编号无效")
    data = dict(
        split=split,
        authors=dict(sorted(authors.items())),
        reviewers={u: CROSS_CHECK[op] for u, op in sorted(authors.items())},
    )
    return dict(data, version=digest(data))


def validate(plan, split, ids):
    if plan and plan.get("purpose") == "review_only":
        from .review import validate_reviews

        return validate_reviews(plan, split, ids)
    if not plan or set(plan["authors"]) != set(ids) or plan != roster_for(split, plan["authors"]):
        raise ValueError("分工清单、版本或交叉复核关系不匹配")
    return plan


def assign(split, ids, started):
    if len(set(ids)) != 70 or len(ids) != 70 or not set(started) <= set(ids):
        raise ValueError("任务数量或成员不符")
    authors = dict(started)
    used = Counter(authors.values())
    if set(used) - set(CAPACITY) or any(used[k] > CAPACITY[k] for k in CAPACITY):
        raise ValueError("已有操作超过所选配额，必须保留原始成员记录")
    todo = sorted(set(ids) - set(authors))
    # Preserve the front of the current workstation queue, including its open image.
    left = CAPACITY["01"] - used["01"]
    for uid in todo[:left]:
        authors[uid] = "01"
    for uid in todo[left:]:
        eligible = [k for k in ("02", "03") if used[k] < CAPACITY[k]]
        op = min(eligible, key=lambda k: (used[k], k))
        authors[uid] = op
        used[op] += 1
    if Counter(authors.values()) != CAPACITY:
        raise ValueError("分工配额校验失败")
    return roster_for(split, authors)


def persist(root, split, ids):
    root = Path(root)
    file = root / "roster.json"
    with sqlite3.connect(root / "workflow.db", timeout=12) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]:
            raise ValueError("有未对账提交，请稍后重试")
        current = db.execute("SELECT version FROM metadata WHERE id=1").fetchone()
        if not current or current[0] != split:
            raise ValueError("当前工作台版本不符")
        states = db.execute("SELECT uid,operator,reviewer FROM latest").fetchall()
        started = {uid: author for uid, author, _ in states}
        plan = (
            validate(json.loads(file.read_text()), split, ids)
            if file.exists()
            else assign(split, ids, started)
        )
        if any(
            plan["authors"][uid] != author or (reviewer and reviewer != plan["reviewers"][uid])
            for uid, author, reviewer in states
        ):
            raise ValueError("已存在不兼容的分工操作，禁止覆盖")
        if not file.exists():
            store_bytes(file, (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode())
    return plan
