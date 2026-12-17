"""Manual screen with immutable events, optimistic concurrency and no automatic votes."""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from nutri.data.off import key_path
from nutri.train.window import SHANGHAI
from scripts.assets import HOME, ROOT, sha

CONDITIONS = ("clear", "small", "glare", "curve", "tilt", "dim", "other")
REASONS = ("crop", "foreign", "multiple", "missing", "blur", "duplicate", "private", "other")
MODELS = ("pending", "kept", "rejected", "later", "all")


def inventory(home=HOME):
    """Use the verified M1 manifest, not directory traversal or any OCR answer."""
    path = ROOT / "evidence/m1"
    hashes = json.loads((path / "milestones.json").read_text())["snapshot"]
    for file in ("screening.csv", "development-exclusions.csv"):
        if sha(path / file) != hashes[file]:
            raise ValueError("M1 筛查或隔离名单变动")
    with (path / "screening.csv").open(encoding="utf-8-sig") as f:
        screen = list(csv.DictReader(f))
    with (path / "development-exclusions.csv").open(encoding="utf-8-sig") as f:
        excluded = list(csv.DictReader(f))
    blocked = {
        k: {i[k] for i in excluded} for k in ("product_group", "uid", "sha256", "duplicate_group")
    }
    rows = {
        r["uid"]: r
        for r in json.loads((home / "audit/inventory.json").read_text())
        if r["source_id"] == "off-aws"
    }
    verified = []
    for item in screen:
        r = rows[item["uid"]]
        if (
            r["quarantined"]
            or r["official_holdout"]
            or r["audit_viewed"]
            or any(r[k] != item[k] or r[k] in ban for k, ban in blocked.items())
        ):
            raise ValueError(f"{item['uid']} 与隔离证据冲突")
        img = key_path(home / "data/sources/off-aws", r["ocr_key"].replace(".json.gz", ".jpg"))
        if not img.is_file() or sha(img) != r["sha256"]:
            raise ValueError("公开原图缺失或内容有变化")
        verified.append({**r, "path": img, "priority": item["priority"] == "True"})
    return verified


class Conflict(ValueError):
    pass


class Queue:
    def __init__(self, path, items, target=240):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.items = {r["uid"]: r for r in items}
        self.target = target
        if not self.items or len(self.items) != len(items):
            raise ValueError("空任务或编号冲突")
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS events(
              seq INTEGER PRIMARY KEY, uid TEXT NOT NULL, sha TEXT NOT NULL, at TEXT NOT NULL,
              operator TEXT NOT NULL, decision TEXT NOT NULL, condition TEXT NOT NULL,
              reason TEXT NOT NULL, turns INTEGER NOT NULL, masks TEXT NOT NULL, note TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS id_seq ON events(uid,seq);
            CREATE VIEW IF NOT EXISTS last_vote AS SELECT * FROM events
            WHERE seq IN (SELECT MAX(seq) FROM events GROUP BY uid);
            """)
            for r in db.execute("SELECT uid,sha FROM last_vote"):
                if self.items.get(r["uid"], {}).get("sha256") != r["sha"]:
                    raise ValueError("已有筛图记录与本次图像不符")

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def votes(self):
        with self.db() as db:
            return {
                r["uid"]: {**dict(r), "masks": json.loads(r["masks"])}
                for r in db.execute("SELECT * FROM last_vote")
            }

    def summary(self):
        with self.db() as db:
            stat = dict(
                db.execute("SELECT decision,COUNT(*) FROM last_vote GROUP BY decision").fetchall()
            )
            events = db.execute("SELECT count(*) FROM events").fetchone()[0]
        return dict(
            total=len(self.items),
            target=self.target,
            events=events,
            kept=stat.get("keep", 0),
            rejected=stat.get("reject", 0),
            later=stat.get("later", 0),
            remaining=len(self.items) - sum(v for k, v in stat.items() if k != "pending"),
            frozen=self.frozen(),
        )

    def frozen(self):
        return (self.path.parent / "frozen" / "manifest.json").is_file()

    def page(self, mode, offset, limit, search=""):
        if mode not in MODELS or offset < 0 or limit not in range(1, 601):
            raise ValueError("筛选条件无效")
        votes = self.votes()
        rows = []
        for uid, item in self.items.items():
            decision = votes.get(uid, {})
            state = decision.get("decision", "pending")
            if search and search.upper().strip() not in uid:
                continue
            if mode != "all" and state != {"kept": "keep", "rejected": "reject"}.get(mode, mode):
                continue
            rows.append(
                dict(
                    uid=uid,
                    priority=item["priority"],
                    width=item["width"],
                    height=item["height"],
                    decision=state,
                    revision=decision.get("seq", 0),
                    condition=decision.get("condition", "clear"),
                    turns=decision.get("turns", 0),
                    note=decision.get("note", ""),
                    reason=decision.get("reason", ""),
                    masks=decision.get("masks", []),
                    operator=decision.get("operator", ""),
                )
            )
        return {
            "items": rows[offset : offset + limit],
            "total": len(rows),
            "summary": self.summary(),
        }

    def record(self, uid, body):
        if uid not in self.items:
            raise ValueError("未知商品")
        item = self.items[uid]
        required = {
            "operator",
            "decision",
            "condition",
            "reason",
            "revision",
            "masks",
            "turns",
            "note",
        }
        if not isinstance(body, dict) or set(body) != required:
            raise ValueError("请完成必填项")
        op, action = body["operator"], body["decision"]
        if op not in ("01", "02", "03") or action not in ("keep", "reject", "later", "pending"):
            raise ValueError("成员编号或处理状态不正确")
        if body["condition"] not in CONDITIONS:
            raise ValueError("需选择实际拍摄条件")
        if action == "reject" and body["reason"] not in REASONS:
            raise ValueError("需要选择不合格原因")
        if (
            type(body["revision"]) is not int
            or type(body["turns"]) is not int
            or body["turns"] not in range(4)
        ):
            raise ValueError("方向或版本不正确")
        if not isinstance(body["note"], str) or len(body["note"]) > 100:
            raise ValueError("备注过长")
        masks = body["masks"]
        if not isinstance(masks, list) or len(masks) > 12:
            raise ValueError("遮挡区域过多")
        for box in masks:
            if not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box):
                raise ValueError("遮挡框格式错误")
            x, y, a, b = box
            if not (0 <= x < a <= item["width"] and 0 <= y < b <= item["height"]):
                raise ValueError("遮挡超出图片")
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if self.frozen():
                raise Conflict("分区已冻结，停止修改")
            seq = db.execute(
                "SELECT COALESCE(MAX(seq),0) FROM events WHERE uid=?", (uid,)
            ).fetchone()[0]
            if seq != body["revision"]:
                raise Conflict("其他人已修改，请刷新后查看最新结果")
            edit = db.execute(
                """INSERT INTO events(uid,sha,at,operator,decision,condition,reason,turns,masks,note)
                 VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    uid,
                    item["sha256"],
                    datetime.now(SHANGHAI).isoformat(),
                    op,
                    action,
                    body["condition"],
                    body["reason"] if action == "reject" else "",
                    body["turns"],
                    json.dumps(masks),
                    body["note"].strip(),
                ),
            )
            return edit.lastrowid

    def approved(self):
        votes = self.votes()
        return [
            dict(
                row,
                vote=votes[uid],
                condition=votes[uid]["condition"],
                turns=votes[uid]["turns"],
                masks=votes[uid]["masks"],
                screened=True,
                scope="package",
                language="zh",
                is_crop=False,
                reviewed=False,
                handoff="cc-by-sa-3.0-conditional",
            )
            for uid, row in self.items.items()
            if votes.get(uid, {}).get("decision") == "keep"
        ]


def live_queue(home=HOME):
    return Queue(home / "m2/private/screen.db", inventory(home))
