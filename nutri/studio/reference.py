"""Independent review of real platform submissions. No bypass to a training snapshot."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from nutri.data.snapshot import validate_regions
from nutri.fields.parse import (
    ALLOWED,
    NAMES,
    compact,
    parse_amount,
    parse_basis,
    separated_digits,
)
from nutri.fields.types import NUTRIENTS, Field
from nutri.studio.client import annotation_hash, approved, digest
from nutri.studio.codec import decode, encode
from nutri.train.window import SHANGHAI


def truth(sample, regions):
    """Build the reference by explicit human row IDs, never by predicted row matches."""
    validate_regions(sample, regions)
    by_row = {}
    header = next(r for r in regions if r.kind == "basis")
    basis = parse_basis(header.text)
    # The annotation may be an explicit package serving sentence. Keep the
    # verbatim crop for CTC and derive the amount only in reviewed pool data.
    if not basis and sample.usage == "pool" and not separated_digits(header.text):
        # A counted serving can only be converted when the two count units
        # agree and the serving is exactly one of them. Never infer from NRV.
        amount = r"(?P<amount>[0-9]+(?:\.[0-9]+)?(?:克|g|毫升|ml))"
        unit = r"[袋包盒瓶支片罐]"
        for template in (
            rf"每份食用量:?1{unit}\({amount}\)",
            rf"每份食用量:?{amount}",
            rf"\*?每份为[一1](?P<unit>{unit}),每(?P=unit)为{amount}",
        ):
            serving = re.fullmatch(template, compact(header.text), re.I)
            if serving:
                basis = parse_basis("每份" + serving["amount"])
                break
    if not basis or header.readability != "readable":
        raise ValueError("计量基准无法确认，请检查原文和单位")
    for r in regions:
        if r.kind in ("name", "amount", "reference_pct"):
            by_row.setdefault(r.row_id, {})[r.kind] = r
    result = {}
    for rid, cells in by_row.items():
        name = cells["name"]
        nutrient = NAMES.get(compact(name.text))
        # Some labels print the four characters 碳水化物. Keep them unchanged
        # in the OCR target and map the meaning only for reviewed training rows.
        if sample.usage == "pool" and compact(name.text) == "碳水化物":
            nutrient = "carbohydrate"
        if not nutrient:
            continue
        if nutrient in result:
            raise ValueError("核心营养素名称重复")
        if set(cells) != {"name", "amount", "reference_pct"} or any(
            r.readability != "readable" for r in cells.values()
        ):
            raise ValueError(f"{name.text} 缺少可读的名称、含量或参考值")
        qty, ref = cells["amount"], cells["reference_pct"]
        if not (name.x < qty.x < ref.x):
            raise ValueError(f"{name.text} 的含量或百分比列位置有误")
        amount = parse_amount(qty.text)
        if not amount or amount[2] not in ALLOWED[nutrient]:
            raise ValueError(f"{name.text} 的数值或单位需要确认")
        pct = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)%", compact(ref.text))
        if not pct or separated_digits(ref.text):
            raise ValueError(f"{name.text} 的参考值须含 %")
        operator, num, unit = amount
        evidence = {"name": name, "amount": qty, "reference": ref, "basis": header}
        result[nutrient] = Field(
            sample.image_id,
            nutrient,
            basis,
            operator,
            num,
            unit,
            Decimal(pct[1]),
            "ok",
            "ok",
            (),
            {k: v.text for k, v in evidence.items()},
            {k: v.region_id for k, v in evidence.items()},
            rid,
        )
    if len(result) != len(NUTRIENTS):
        raise ValueError("须完整复核能量、蛋白质、脂肪、碳水化合物和钠五行")
    return [result[k] for k in NUTRIENTS]


def actor(code):
    if code not in {"01", "02", "03"}:
        raise ValueError("请选择自己的成员编号")
    return code


def now():
    return datetime.now(SHANGHAI).isoformat()


class Book:
    """Append-only signed-off revisions over the platform's public API on one local workstation."""

    def __init__(self, root, split, clients, jobs, *, roster=None):
        self.split = split
        self.root = Path(root)
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.db_path = self.root / "workflow.db"
        self.clients = clients
        self.jobs = jobs
        path = self.root / "roster.json"
        if path.is_file():
            saved = json.loads(path.read_text())
            if roster is not None and roster != saved:
                raise ValueError("已有分工不可覆盖")
            roster = saved
        self.roster = None
        if roster is not None:
            from nutri.handoff.roster import validate

            self.roster = validate(roster, split, jobs)
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, version TEXT, jobs TEXT);
            CREATE TABLE IF NOT EXISTS outbox (
              uid TEXT PRIMARY KEY, revision INTEGER, operator TEXT, stamp TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS actions (
              uid TEXT, revision INTEGER, state TEXT, stamp TEXT, operator TEXT, reviewer TEXT,
              message TEXT, annotation_id INTEGER, result_sha TEXT, payload TEXT,
              PRIMARY KEY(uid,revision));
            CREATE VIEW IF NOT EXISTS latest AS SELECT * FROM actions WHERE (uid,revision) IN
                (SELECT uid,MAX(revision) FROM actions GROUP BY uid);
            """)
            fingerprint = digest(
                {k: [asdict(s), task, clients[s.usage].project_id] for k, (s, task) in jobs.items()}
            )
            db.execute("INSERT OR IGNORE INTO metadata VALUES(1,?,?)", (self.split, fingerprint))
            version, roster = db.execute("SELECT version,jobs FROM metadata WHERE id=1").fetchone()
            if (version, roster) != (self.split, fingerprint):
                raise ValueError("标注库已绑定其他分区或任务")
            unfinished = list(db.execute("SELECT uid,revision,operator FROM outbox"))
        # A previous command may have died between the public API write and the
        # local commit. Reconcile only the explicitly submitted payload and actor.
        for uid, revision, op in unfinished:
            self._publish(uid, op, revision)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.db_path, timeout=18)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def state(self, uid, db=None):
        if uid not in self.jobs:
            raise ValueError("未知任务")
        if db is None:
            with self.db() as db:
                return self.state(uid, db)
        r = db.execute("SELECT * FROM latest WHERE uid=?", (uid,)).fetchone()
        state = (
            dict(r)
            if r
            else dict(
                uid=uid, revision=0, state="new", operator="", reviewer="", message="", payload="[]"
            )
        )
        pending = db.execute("SELECT * FROM outbox WHERE uid=?", (uid,)).fetchone()
        if pending:
            if pending["revision"] != state["revision"]:
                raise ValueError("未完成请求的版本不符")
            state.update(pending_op=pending["operator"], payload=pending["payload"])
        return state

    def counts(self):
        result = dict(total=len(self.jobs), new=len(self.jobs), submitted=0, returned=0, approved=0)
        with self.db() as db:
            for state, n in db.execute("SELECT state, COUNT(*) FROM latest GROUP BY state"):
                result[state] = n
                result["new"] -= n
        return result

    def _allowed(self, s, op, mode):
        if self.roster and self.roster.get("purpose") == "review_only":
            baseline = self.roster["open"].get(s["uid"])
            if (
                mode != "review"
                or baseline != [s["revision"], s.get("result_sha")]
                or s["operator"] != self.roster["authors"][s["uid"]]
            ):
                return False
        if (
            self.roster
            and self.roster["authors" if mode == "label" else "reviewers"][s["uid"]] != op
        ):
            return False
        if s.get("pending_op"):
            return mode == "label" and op == s["pending_op"]
        if mode == "label":
            return s["state"] == "new" or (s["state"] == "returned" and s["operator"] == op)
        if mode == "review":
            return s["state"] == "submitted" and s["operator"] != op
        raise ValueError("操作类型不明")

    def pending(self, op, mode):
        actor(op)
        with self.db() as db:
            states = [self.state(uid, db) for uid in sorted(self.jobs)]
        return [
            s["uid"]
            for s in sorted(states, key=lambda s: s["state"] != "returned")
            if self._allowed(s, op, mode)
        ]

    def _edit(self, db, uid, op, revision, mode):
        if op == "AI" and mode == "label" and revision == 0:
            from nutri.studio.pilot import verify_pair

            # Keep the original pilot grant narrow. Subsequent owner-approved
            # work is bound to an explicit list of the remaining jobs.
            if (self.root.parent / "assisted-batch" / "plan.json").is_file():
                from nutri.studio.batch import verify_assignment

                verify_assignment(self, uid)
            else:
                verify_pair(self, uid)
        else:
            actor(op)
        db.execute("BEGIN IMMEDIATE")
        state = self.state(uid, db)
        if (
            type(revision) is not int
            or state["revision"] != revision
            or not self._allowed(state, op, mode)
        ):
            raise ValueError("任务已更新、已完成或不能复核自己的标注")
        sample, task = self.jobs[uid]
        return state, sample, task, self.clients[sample.usage]

    def _insert(self, db, s, state, operator, reviewer, message, annotation):
        db.execute(
            "INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                s["uid"],
                s["revision"] + 1,
                state,
                now(),
                operator,
                reviewer,
                message,
                annotation["id"],
                annotation_hash(annotation),
                json.dumps(annotation["result"], ensure_ascii=False),
            ),
        )
        return s["revision"] + 1

    def _platform_task(self, client, task_id, uid):
        obj = client.task(task_id)
        if (
            obj["id"] != task_id
            or obj["project"] != client.project_id
            or obj["data"]["image_id"] != uid
        ):
            raise ValueError("任务标识出现偏差")
        return obj

    def label(self, uid, op, revision, regions, confirmed):
        actor(op)
        if confirmed is not True:
            raise ValueError("必须由标注者逐项核对后确认")
        return self._queue_label(uid, op, revision, regions)

    def _queue_label(self, uid, op, revision, regions):
        with self.db() as db:
            state, sample, task_id, client = self._edit(db, uid, op, revision, "label")
            truth(sample, regions)
            encoded = encode(regions, sample.width, sample.height)
            if state.get("pending_op"):
                if json.loads(state["payload"]) != encoded:
                    raise ValueError("上次提交正在对账，请先重新打开该任务")
            else:
                # This transaction must reach disk before a POST or PATCH can leave.
                db.execute(
                    "INSERT INTO outbox VALUES(?,?,?,?,?)",
                    (uid, revision, op, now(), json.dumps(encoded, ensure_ascii=False)),
                )
        return self._publish(uid, op, revision)

    def _publish(self, uid, op, revision):
        with self.db() as db:
            state, sample, task_id, client = self._edit(db, uid, op, revision, "label")
            if state.get("pending_op") != op:
                raise ValueError("没有绑定本人的待提交记录")
            encoded = json.loads(state["payload"])
            task = self._platform_task(client, task_id, uid)
            existing = [r for r in task["annotations"] if not r.get("was_cancelled")]
            if len(existing) > 1:
                raise ValueError("平台存在多个标注，需裁决")
            # A request may have completed just before a local process stopped. Adopt
            # only the exact pending content, otherwise fail on unexpected revisions.
            if not existing:
                if revision:
                    raise ValueError("已有版本在平台中丢失")
                annotation = client.submit(task_id, encoded)
            else:
                previous = existing[0]
                if previous.get("result") == encoded:
                    annotation = previous
                elif state.get("result_sha") == annotation_hash(previous):
                    annotation = client.revise(previous["id"], encoded)
                else:
                    raise ValueError("平台结果与待修订版本不一致")
            if (
                annotation.get("was_cancelled")
                or not annotation.get("completed_by")
                or annotation["result"] != encoded
            ):
                raise ValueError("平台未按原文保存本次标注")
            new_rev = self._insert(db, state, "submitted", op, "", "", annotation)
            db.execute("DELETE FROM outbox WHERE uid=? AND revision=?", (uid, revision))
            return new_rev

    def review(self, uid, op, revision, accept, message):
        if type(accept) is not bool or not isinstance(message, str) or len(message) > 160:
            raise ValueError("复核请求格式错误")
        if not accept and not message.strip():
            raise ValueError("退回时请注明分歧原因")
        with self.db() as db:
            state, sample, task_id, client = self._edit(db, uid, op, revision, "review")
            task = self._platform_task(client, task_id, uid)
            receipt = self._proof(state, sample, task_id, client)
            receipt.update(reviewer=op, decision="approved")
            annotation = approved(task, receipt)
            if accept:
                truth(sample, decode(uid, annotation["result"], sample.width, sample.height))
            return self._insert(
                db,
                state,
                "approved" if accept else "returned",
                state["operator"],
                op,
                message.strip(),
                annotation,
            )

    def _proof(self, state, sample, task_id, client):
        return dict(
            image_id=sample.image_id,
            usage=sample.usage,
            split=self.split,
            task_id=task_id,
            project_id=client.project_id,
            annotation_id=state["annotation_id"],
            operator=state["operator"],
            reviewer=state["reviewer"],
            decision=state["state"],
            sha256=state["result_sha"],
            revision=state["revision"],
            stamp=state["stamp"],
        )

    def proofs(self, role):
        output = {}
        with self.db() as db:
            for uid, (sample, task_id) in self.jobs.items():
                if sample.usage != role:
                    continue
                state = self.state(uid, db)
                if state["state"] != "approved":
                    raise ValueError("仍有图片没有完成独立复核")
                output[task_id] = self._proof(state, sample, task_id, self.clients[role])
        return output
