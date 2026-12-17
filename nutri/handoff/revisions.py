"""Write editable reviews through the public platform API with recoverable local history."""

from __future__ import annotations

import json

from nutri.studio.client import annotation_hash
from nutri.studio.codec import decode
from nutri.studio.reference import now, truth


def canonical(uid, sample, results):
    """Use region IDs, not browser iteration order, to distinguish a real edit."""
    return {
        r.region_id: dict(
            kind=r.kind,
            text=r.text,
            box=list(r.box),
            readability=r.readability,
            row=r.row_id,
            basis=r.basis_id,
        )
        for r in decode(uid, results, sample.width, sample.height)
    }


def difference(uid, sample, old, new):
    a = canonical(uid, sample, old)
    b = canonical(uid, sample, new)
    return {
        k: dict(before=a.get(k), after=b.get(k))
        for k in sorted(a.keys() | b.keys())
        if a.get(k) != b.get(k)
    }


def ensure_journal(db):
    db.execute("""CREATE TABLE IF NOT EXISTS review_outbox(
        uid TEXT PRIMARY KEY, rev INTEGER, actor TEXT, payload TEXT, stamp TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS review_changes(
        uid TEXT, rev INTEGER, actor TEXT, stamp TEXT, before_sha TEXT,
        after_sha TEXT, diff TEXT, decision TEXT, batch TEXT, PRIMARY KEY(uid,rev))""")


def remote(book, uid, s, task_id, client):
    task = book._platform_task(client, task_id, uid)
    info = task["data"]
    if info.get("source_digest") != s.sanitized_sha256 or info.get("dataset") != book.split:
        raise ValueError(f"{uid} 当前图像或分区与分工不一致")
    match = [r for r in task["annotations"] if not r.get("was_cancelled")]
    if len(match) != 1 or not match[0].get("completed_by") or match[0].get("task") != task_id:
        raise ValueError(f"{uid} 需要核实平台标注版本")
    return match[0]


def check_revision(book, db, actor, item, expected, batch):
    uid = item["uid"]
    state = book.state(uid, db)
    if state["revision"] != item["revision"] or not book._allowed(state, actor, "review"):
        raise ValueError(f"{uid} 已有不同复核版本")
    sample, task_id = book.jobs[uid]
    client = book.clients[sample.usage]
    record = remote(book, uid, sample, task_id, client)
    if (
        record["id"] != state["annotation_id"]
        or state["operator"] != book.roster["authors"][uid]
        or state["operator"] == actor
    ):
        raise ValueError(f"{uid} 平台任务或复核身份异常")
    initial = json.loads(state["payload"])
    before = annotation_hash({"id": record["id"], "result": initial})
    if before != state["result_sha"]:
        raise ValueError("原始标注已损坏")
    changes = difference(uid, sample, initial, expected) if expected is not None else {}
    output = expected if changes else initial
    message = item["message"].strip()
    intent = json.dumps(
        [batch["id"], item["accept"], message, output], ensure_ascii=False, sort_keys=True
    )
    in_flight = None
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='review_outbox'"
    ).fetchone():
        in_flight = db.execute("SELECT * FROM review_outbox WHERE uid=?", (uid,)).fetchone()
    if in_flight and (
        in_flight["actor"] != actor
        or in_flight["rev"] != state["revision"]
        or in_flight["payload"] != intent
    ):
        raise ValueError(f"{uid} 存在另一份尚未对账的修订，请先重试上次文件")
    if annotation_hash(record) != before and not (in_flight and record["result"] == output):
        raise ValueError(f"{uid} 标注在分发后已变化，不能覆盖")
    return state, sample, client, record, changes, output, intent


def commit_revision(book, actor, item, expected, batch):
    """Preserve the original actions row. Retry an interrupted PATCH by exact content."""
    uid = item["uid"]
    with book.db() as db:
        db.execute("BEGIN IMMEDIATE")
        ensure_journal(db)
        *_, intent = check_revision(book, db, actor, item, expected, batch)
        db.execute(
            "INSERT OR IGNORE INTO review_outbox VALUES (?,?,?,?,?)",
            (uid, item["revision"], actor, intent, now()),
        )
    with book.db() as db:
        db.execute("BEGIN IMMEDIATE")
        s, sample, client, record, changes, output, _ = check_revision(
            book, db, actor, item, expected, batch
        )
        if changes and record["result"] != output:
            client.revise(record["id"], output)
        saved = remote(book, uid, sample, book.jobs[uid][1], client)
        if saved["id"] != s["annotation_id"] or saved["result"] != output:
            raise ValueError(f"{uid} 修正后回读不一致，请保留回传文件")
        if item["accept"]:
            truth(sample, decode(uid, saved["result"], sample.width, sample.height))
        decision = "approved" if item["accept"] else "returned"
        rev = book._insert(db, s, decision, s["operator"], actor, item["message"].strip(), saved)
        db.execute(
            "INSERT INTO review_changes VALUES(?,?,?,?,?,?,?,?,?)",
            (
                uid,
                rev,
                actor,
                now(),
                s["result_sha"],
                annotation_hash(saved),
                json.dumps(changes, ensure_ascii=False, sort_keys=True),
                decision,
                batch["id"],
            ),
        )
        db.execute("DELETE FROM review_outbox WHERE uid=?", (uid,))
