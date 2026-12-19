"""Local event log + recoverable Label Studio HTTP outbox. Never access platform storage."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import requests
from PIL import Image

from nutri.data.intake import safe_id, store_bytes
from nutri.fields.types import Sample
from nutri.handoff.workflow import regions_for
from nutri.studio.client import annotation_hash, digest
from nutri.studio.codec import encode
from nutri.studio.reference import now, truth
from nutri.studio.service import _tasks
from scripts.assets import sha

SEVERITY = {
    "duplicate_box": 3,
    "cross_row": 4,
    "reference": 3,
    "basis": 5,
    "unit": 5,
    "decimal": 5,
    "missing_table": 4,
    "missing": 4,
    "row": 4,
    "text": 3,
    "box": 2,
    "other": 1,
}
TEMPORARY = (OSError, requests.RequestException, RuntimeError)


def json_text(d):
    return json.dumps(d, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


class FeedbackQueue:
    """Every request has a snapshot. Only error events create one ticket per image."""

    # Only the separate, synthetic integration fixture overrides these constants.
    upload_source = "live_unverified"
    review_actor = "01"

    def __init__(self, root, client, secret, media_port=8813):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.client = client
        self.secret = secret
        self.media_port = media_port
        self.mu = threading.RLock()
        with self.db() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS requests (
              rid TEXT PRIMARY KEY, uid TEXT, source TEXT, created TEXT, snapshot TEXT, proof TEXT);
            CREATE TABLE IF NOT EXISTS events (
              eid TEXT PRIMARY KEY, rid TEXT NOT NULL REFERENCES requests(rid), uid TEXT,
              created TEXT, correct INTEGER, category TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS tickets (
              uid TEXT PRIMARY KEY, first_request TEXT, state TEXT, project_id INTEGER,
              task_id INTEGER UNIQUE, first_time REAL, reports INTEGER, severity INTEGER,
              last_error TEXT, revision INTEGER DEFAULT 1);
            CREATE TABLE IF NOT EXISTS decisions (
              uid TEXT PRIMARY KEY, actor TEXT, stamp TEXT, revision INTEGER,
              intent TEXT, annotation_id INTEGER, result_sha TEXT);
            CREATE TABLE IF NOT EXISTS decision_log (
              uid TEXT, revision INTEGER, outcome TEXT, actor TEXT, stamp TEXT,
              intent TEXT, annotation_id INTEGER, result_sha TEXT, reason TEXT, reports INTEGER,
              PRIMARY KEY(uid,revision));
            INSERT OR IGNORE INTO decision_log
              SELECT d.uid,d.revision,'reviewed',d.actor,d.stamp,d.intent,d.annotation_id,
                     d.result_sha,'',t.reports
              FROM decisions d JOIN tickets t ON d.uid=t.uid WHERE d.result_sha IS NOT NULL;
            """)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.root / "events.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def image_path(self, uid):
        path = self.root / "images" / (safe_id(uid) + ".png")
        if not path.is_file() or sha(path) != uid:
            raise ValueError("脱敏原图不存在或已变化")
        return path

    def image_url(self, uid):
        safe_id(uid)
        sign = hmac.new(self.secret, uid.encode(), hashlib.sha256).hexdigest()
        return f"http://127.0.0.1:{self.media_port}/media/{uid}/{sign}"

    def record_prediction(self, data, result, *, source, original_digest=None):
        if source not in ("demo", self.upload_source):
            raise ValueError("来源不允许")
        if not result.get("deployment_id") or not result.get("model"):
            raise ValueError("缺少部署或模型记录")
        uid = hashlib.sha256(data).hexdigest()
        rid = uuid.uuid4().hex
        with Image.open(io.BytesIO(data)) as im:
            if im.format != "PNG":
                raise ValueError("必须是脱敏 PNG")
            width, height = im.size
        store_bytes(self.root / "images" / (uid + ".png"), data)
        snap = dict(**result)
        snap.update(
            request_id=rid,
            image_sha256=uid,
            source=source,
            created=now(),
            original_digest=original_digest or uid,
            width=width,
            height=height,
            image="/api/requests/" + rid + "/image",
            training_eligible=False,
        )
        body = json_text(snap)
        store_bytes(self.root / "predictions" / (rid + ".json"), body.encode())
        with self.db() as db:
            db.execute(
                "INSERT INTO requests VALUES(?,?,?,?,?,?)",
                (rid, uid, source, snap["created"], body, digest(snap)),
            )
        return snap

    def prediction(self, rid):
        with self.db() as db:
            row = db.execute("SELECT * FROM requests WHERE rid=?", (safe_id(rid),)).fetchone()
        if not row:
            raise ValueError("未找到识别记录")
        obj = json.loads(row["snapshot"])
        if digest(obj) != row["proof"] or row["uid"] != obj["image_sha256"]:
            raise ValueError("预测快照摘要不一致")
        return obj

    def recent(self, limit=12, *, query=""):
        if type(limit)!=int or not 1<=limit<=100 or not isinstance(query,str) or len(query)>100:
            raise ValueError("查询结果限 1 至 100 条")
        # Search identifiers, never free-text feedback or private filesystem paths.
        with self.db() as db:
            records = db.execute(
                """SELECT rid FROM requests WHERE instr(lower(
                  rid||' '||uid||' '||json_extract(snapshot,'$.model')||' '||
                  json_extract(snapshot,'$.deployment_id')||' '||
                  coalesce(json_extract(snapshot,'$.demo_id'),'')||' '||
                  coalesce(json_extract(snapshot,'$.supplement_id'),'')||' '||
                  coalesce(json_extract(snapshot,'$.profile_label'),'')
                ),?)>0 ORDER BY rowid DESC LIMIT ?""", (query.strip().lower(),limit)
            ).fetchall()
        return [
            {k:s.get(k) for k in ("request_id","image","source","created","model","deployment_id",
                    "demo_id","supplement_id","profile_label")}
            for row in records
            for s in [self.prediction(row["rid"])]
        ]

    def stats(self):
        with self.db() as db:
            n, ok = db.execute("SELECT COUNT(*),COALESCE(SUM(correct),0) FROM events").fetchone()
            by_state = dict(db.execute("SELECT state,COUNT(*) FROM tickets GROUP BY state"))
        return dict(
            events=n,
            correct=ok,
            errors=n - ok,
            unique_tasks=sum(by_state.values()),
            pending=by_state.get("pending", 0),
            submitted=by_state.get("submitted", 0),
            reviewed=by_state.get("reviewed", 0),
            excluded=by_state.get("excluded", 0),
            ingested=0,
        )

    def queue(self):
        with self.db() as db:
            items = []
            for r in db.execute("SELECT * FROM tickets"):
                detail = json.loads(
                    db.execute(
                        "SELECT body FROM events WHERE uid=? AND correct=0 ORDER BY rowid DESC LIMIT 1",
                        (r["uid"],),
                    ).fetchone()[0]
                )
                age = max(0, (time.time() - r["first_time"]) / 3600)
                score = r["severity"] * 10 + min(15, r["reports"] - 1) * 2 + min(48, age)
                items.append(
                    dict(
                        r,
                        priority=round(score, 2),
                        training_eligible=False,
                        error_type=detail["error_type"],
                        error_types=detail.get("error_types",[detail["error_type"]]),
                        nutrients=detail.get("nutrients",[]),
                        region_ids=detail.get("region_ids",[]),
                        correction=detail.get("correction", ""),
                        request_id=detail["request_id"],
                        image="/api/requests/" + r["first_request"] + "/image",
                    )
                )
        return sorted(
            items,
            key=lambda x: (x["state"] in ("reviewed", "excluded"), -x["priority"], x["first_time"]),
        )

    def ticket(self, uid):
        with self.db() as db:
            row = db.execute("SELECT * FROM tickets WHERE uid=?", (safe_id(uid),)).fetchone()
        if not row:
            raise ValueError("复核任务不存在")
        if row["project_id"] != self.client.project_id:
            raise ValueError("平台项目已变化")
        return dict(row)

    def record_feedback(self, event):
        with self.mu:
            return self._record(event)

    def _record(self, event):
        rid = safe_id(event.get("request_id"))
        eid = safe_id(event.get("event_id"))
        snap = self.prediction(rid)
        uid = snap["image_sha256"]
        correct = event.get("correct")
        category = event.get("error_type")
        correction = event.get("correction", "")
        region = event.get("region_id")
        # Keep the original one-region payload byte-compatible for old retries.
        extra = {}
        valid_regions = {r["region_id"] for r in snap["regions"]}
        choices = {"error_types": set(SEVERITY), "nutrients": {f["nutrient"] for f in snap["fields"]},
                   "region_ids": valid_regions}
        for key,allowed in choices.items():
            if key not in event:continue
            values=event[key]
            if (not isinstance(values,list) or len(values)>len(allowed)
                or any(not isinstance(v,str) or v not in allowed for v in values)
                or len(values)!=len(set(values)) or correct):
                raise ValueError("反馈只能引用本次识别中的字段和框")
            extra[key]=values
        kinds=extra.get("error_types",[category])
        if not correct and (not kinds or kinds[0]!=category):
            raise ValueError("请确认主要错误类型")
        if region is not None and "region_ids" in extra and region not in extra["region_ids"]:
            raise ValueError("所选区域与反馈框不一致")
        if (
            type(correct) is not bool
            or not isinstance(correction, str)
            or len(correction) > 250
            or (not correct and (not isinstance(category,str) or category not in SEVERITY))
            or (correct and (category or correction))
            or (region is not None and region not in [r["region_id"] for r in snap["regions"]])
        ):
            raise ValueError("请选择有效区域和错误类型，更正文字最多 250 字")
        text = json_text(
            dict(
                event_id=eid,
                request_id=rid,
                correct=correct,
                error_type=category,
                correction=correction.strip(),
                region_id=region,
                **extra,
            )
        )
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT body FROM events WHERE eid=?", (eid,)).fetchone()
            if old and old["body"] != text:
                raise ValueError("同一个事件编号被用于不同反馈")
            if not old:
                db.execute(
                    "INSERT INTO events VALUES(?,?,?,?,?,?,?)",
                    (eid, rid, uid, now(), int(correct), category, text),
                )
                if not correct:
                    db.execute(
                        """INSERT INTO tickets(uid,first_request,state,project_id,first_time,reports,severity)
                       VALUES(?,?,'pending',?,?,1,?) ON CONFLICT(uid) DO UPDATE SET
                       reports=tickets.reports+1,severity=MAX(tickets.severity,excluded.severity),
                       revision=tickets.revision+1,
                       state=CASE WHEN tickets.task_id IS NULL THEN 'pending' ELSE 'submitted' END""",
                        (uid, rid, self.client.project_id, time.time(), max(SEVERITY[t] for t in kinds)),
                    )
        if correct:
            return dict(state="correct", event_id=eid, duplicate=bool(old), stats=self.stats())
        ticket = self._send(uid)
        return dict(
            uid=uid,
            event_id=eid,
            task_id=ticket["task_id"],
            state=ticket["state"],
            reports=ticket["reports"],
            duplicate=bool(old),
            merged=ticket["reports"] > 1,
            stats=self.stats(),
        )

    def _send(self, uid):
        """Reconcile by image digest before POST, including a timeout after a remote commit."""
        with self.mu:
            row = self.ticket(uid)
            if row["state"] != "pending":
                return row
            snap = self.prediction(row["first_request"])
            self.image_path(uid)
            data = dict(
                image_id=uid,
                image=self.image_url(uid),
                source_digest=uid,
                snapshot_id=snap["request_id"],
                snapshot_digest=digest(snap),
                source=snap["source"],
                deployment=snap["deployment_id"],
                model=snap["model"],
            )
            try:
                remote = _tasks(self.client).get(uid)
                if not remote:
                    item = {"data": data}
                    if snap["editor"]:
                        rows = regions_for(uid, [dict(r, image_id=uid) for r in snap["editor"]])
                        item["predictions"] = [
                            dict(
                                model_version=snap["model"],
                                score=float(
                                    sum(
                                        r.get("detection_confidence") or 0.0 for r in snap["editor"]
                                    )
                                    / len(rows)
                                ),
                                result=encode(rows, snap["width"], snap["height"]),
                            )
                        ]
                    self.client.import_tasks([item])
                    remote = _tasks(self.client).get(uid)
                if not remote or remote["data"] != data:
                    raise RuntimeError("回流任务待核实")
                with self.db() as db:
                    db.execute(
                        "UPDATE tickets SET state='submitted',task_id=?,last_error=NULL WHERE uid=? AND state='pending'",
                        (remote["id"], uid),
                    )
            except TEMPORARY as exc:
                with self.db() as db:
                    db.execute(
                        "UPDATE tickets SET last_error=? WHERE uid=?", (type(exc).__name__, uid)
                    )
            return self.ticket(uid)

    def details(self, uid):
        row = self.ticket(uid)
        snap = self.prediction(row["first_request"])
        with self.db() as db:
            events = [
                json.loads(x["body"])
                for x in db.execute(
                    "SELECT body FROM events WHERE uid=? AND correct=0 ORDER BY rowid", (uid,)
                )
            ]
            history = [
                dict(r)
                for r in db.execute(
                    "SELECT revision,outcome,actor,stamp,annotation_id,result_sha,reason,reports FROM decision_log WHERE uid=? ORDER BY revision",
                    (uid,),
                )
            ]
        data = dict(
            ticket=row,
            events=events,
            original=snap,
            history=history,
            latest=self.prediction(events[-1]["request_id"]),
        )
        path = self.root / "suggestions" / (uid + ".json")
        if path.exists() and not history and len(events) == 1:
            item = json.loads(path.read_text())
            if (
                item.get("source_snapshot") != digest(snap)
                or item.get("actor") != "AI"
                or item.get("confirmed") is not False
            ):
                raise ValueError("修订稿与识别快照版本不符")
            data["suggestion"] = item["regions"]
        return data

    def suggest(self, uid, rows):
        """A separate draft for the reviewer; no platform annotation or review transition."""
        row = self.ticket(uid)
        if row["state"] != "submitted":
            raise ValueError("该任务不接受复核草稿")
        snap = self.prediction(row["first_request"])
        sample = Sample(
            uid,
            uid,
            snap["source"],
            "v1",
            "local",
            "zh",
            "package",
            "local",
            uid,
            uid,
            snap["width"],
            snap["height"],
            "feedback",
        )
        truth(sample, regions_for(uid, rows))
        item = dict(actor="AI", confirmed=False, regions=rows, source_snapshot=digest(snap))
        store_bytes(self.root / "suggestions" / (uid + ".json"), json_text(item).encode())

    def exclude(self, uid, body):
        """Close an unreadable/out-of-scope photo without inventing reference data."""
        reason = body.get("message")
        if (
            body.get("accept") is not False
            or not isinstance(reason, str)
            or not reason.strip()
            or len(reason) > 160
            or body.get("operator") != "01"
            or body.get("uid") != uid
            or type(body.get("revision")) is not int
        ):
            raise ValueError("请核实身份并说明无法确认的原因")
        with self.mu, self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM tickets WHERE uid=?", (uid,)).fetchone()
            if (
                not row
                or row["state"] != "submitted"
                or row["revision"] != body["revision"]
                or db.execute(
                    "SELECT 1 FROM decisions WHERE uid=? AND result_sha IS NULL", (uid,)
                ).fetchone()
            ):
                raise ValueError("任务已更新或有待同步修订，请刷新后再处理")
            db.execute(
                "INSERT INTO decision_log VALUES(?,?,?,?,?,NULL,NULL,NULL,?,?)",
                (uid, row["revision"], "excluded", "01", now(), reason.strip(), row["reports"]),
            )
            db.execute(
                "UPDATE tickets SET state='excluded',revision=revision+1 WHERE uid=?", (uid,)
            )
        return self.ticket(uid)

    def review(self, uid, body):
        with self.mu:
            return self._review(uid, body)

    def _review(self, uid, body):
        row = self.ticket(uid)
        snap = self.prediction(row["first_request"])
        if (
            row["state"] != "submitted"
            or body.get("operator") != self.review_actor
            or body.get("confirmed") is not True
            or body.get("uid") != uid
            or type(body.get("revision")) is not int
            or body["revision"] != row["revision"]
        ):
            raise ValueError("请核实任务版本、复核成员和勾选状态")
        regs = regions_for(uid, body["regions"])
        s = Sample(
            uid,
            uid,
            snap["source"],
            "v1",
            "local",
            "zh",
            "package",
            "local",
            uid,
            uid,
            snap["width"],
            snap["height"],
            "feedback",
        )
        truth(s, regs)
        intent = json_text(encode(regs, s.width, s.height))
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            live = db.execute("SELECT revision,state FROM tickets WHERE uid=?", (uid,)).fetchone()
            if live["revision"] != row["revision"] or live["state"] != "submitted":
                raise ValueError("有新的反馈，请刷新后确认")
            db.execute(
                """INSERT INTO decisions(uid,actor,stamp,revision,intent) VALUES(?,?,?,?,?)
                    ON CONFLICT(uid) DO UPDATE SET actor=excluded.actor,stamp=excluded.stamp,
                    revision=excluded.revision,intent=excluded.intent,annotation_id=NULL,result_sha=NULL
                    WHERE decisions.result_sha IS NOT NULL AND decisions.revision < excluded.revision""",
                (uid, self.review_actor, now(), row["revision"], intent),
            )
            pending = db.execute(
                "SELECT intent,revision FROM decisions WHERE uid=?", (uid,)
            ).fetchone()
            if pending["intent"] != intent or pending["revision"] != row["revision"]:
                raise ValueError("已有不同的修订，不能覆盖")
        self._resolve(uid)
        return self.ticket(uid)

    def _resolve(self, uid):
        with self.mu:
            row = self.ticket(uid)
            if row["state"] != "submitted":
                return
            with self.db() as db:
                decision = db.execute("SELECT * FROM decisions WHERE uid=?", (uid,)).fetchone()
                previous = db.execute(
                    "SELECT * FROM decision_log WHERE uid=? AND outcome='reviewed' ORDER BY revision DESC LIMIT 1",
                    (uid,),
                ).fetchone()
            if not decision or decision["result_sha"] is not None:
                return
            expected = json.loads(decision["intent"])

            def current():
                task = self.client.task(row["task_id"])
                if (
                    task["id"] != row["task_id"]
                    or task["project"] != self.client.project_id
                    or task["data"]["image_id"] != uid
                    or task["data"]["snapshot_digest"]
                    != digest(self.prediction(row["first_request"]))
                ):
                    raise ValueError("平台与原预测不一致")
                return [r for r in task["annotations"] if not r.get("was_cancelled")]

            remote = current()
            if not remote and previous:
                raise ValueError("先前人工标注已撤销，需核对任务")
            if not remote:
                self.client.submit(row["task_id"], expected)
            elif len(remote) == 1 and previous:
                if remote[0]["id"] != previous["annotation_id"]:
                    raise ValueError("平台标注编号已变化")
                if remote[0]["result"] != expected:
                    if annotation_hash(remote[0]) != previous["result_sha"]:
                        raise ValueError("平台已有新的修订，禁止覆盖")
                    self.client.revise(remote[0]["id"], expected)
            anns = current()
            if (
                len(anns) != 1
                or not anns[0].get("completed_by")
                or anns[0]["task"] != row["task_id"]
                or anns[0]["result"] != expected
            ):
                raise ValueError("人工复核与回读结果不一致")
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    """INSERT OR IGNORE INTO decision_log VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (
                        uid,
                        decision["revision"],
                        "reviewed",
                        decision["actor"],
                        decision["stamp"],
                        decision["intent"],
                        anns[0]["id"],
                        annotation_hash(anns[0]),
                        "",
                        row["reports"] - (row["revision"] - decision["revision"]),
                    ),
                )
                db.execute(
                    "UPDATE decisions SET annotation_id=?, result_sha=? WHERE uid=? AND revision=?",
                    (anns[0]["id"], annotation_hash(anns[0]), uid, decision["revision"]),
                )
                # A timeout may have left an old accepted intent to reconcile.
                # Only that revision is covered. Newer events still need review.
                db.execute(
                    "UPDATE tickets SET state='reviewed',revision=revision+1 WHERE uid=? AND state='submitted' AND revision=?",
                    (uid, decision["revision"]),
                )

    def sync_reviewed(self):
        for row in self.queue():
            if row["state"] == "pending":
                self._send(row["uid"])
            if row["state"] == "submitted":
                self._resolve(row["uid"])
        return self.stats()
