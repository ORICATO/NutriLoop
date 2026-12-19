"""Explicitly register reviewed new products, reserve one immutable set and queue it exactly once.

The operator-facing data are local. Live Label Studio decisions are checked only via public APIs.
A queue entry by itself never starts training, even in automatic threshold mode.
"""

from __future__ import annotations

import fcntl
import json
import sqlite3
import threading
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from nutri.data.freeze import check_frozen, part
from nutri.data.intake import safe_id
from nutri.data.inventory import describe
from nutri.data.sources import product_hash
from nutri.experiment.rounds import read
from nutri.service.fixture_guard import reject_fixture
from nutri.service.queue import TEMPORARY
from nutri.studio.client import annotation_hash, digest
from nutri.studio.reference import now
from scripts.assets import HOME, ROOT, sha

FINAL = ("rejected", "candidate", "published")
DEFAULTS = dict(auto_queue=False, threshold=10, auto_publish=False)


@dataclass
class Protection:
    products: set[str]
    digests: set[str]
    phashes: set[int]

    @classmethod
    def frozen(cls, home=HOME):
        # Only identity metadata and fingerprints are read, never test images/answers.
        frozen = home / "m2/private/frozen"
        meta = check_frozen(frozen, verify_files=False)
        rows = [
            r
            for role in ("cold", "pool", "validation", "test", "timing", "demo")
            for r in part(frozen, role)
        ]
        ids = {r["image_id"] for r in rows}
        if len(ids) != meta["groups"]:
            raise ValueError("保留分区身份不完整")
        inventory = home / "audit/inventory.json"
        official = ROOT / "evidence/m1/official-exclusions.json"
        if (
            sha(inventory) != "c9459e5b2da12a6bc77f4c9cc92e5e17b9f65a275a50578affd56f2e56037f32"
            or sha(official) != "44d1d1868582fcc521c5206e0162b4910539cbf8d9454b87790e75305c39994d"
        ):
            raise ValueError("M1 商品与排除清单发生变化，需核对后再登记")
        return cls.from_inventory(rows, read(inventory), set(read(official)["blocked_sha256"]))

    @classmethod
    def from_inventory(cls, rows, inventory, official):
        """Include every member of a reserved component, including transitive matches."""
        by_id = {r["uid"]: r for r in inventory}
        if len(by_id) != len(inventory) or any(
            (item := by_id.get(r["image_id"])) is None
            or any(
                item[k] != r[k]
                for k in ("product_group", "sha256", "pixel_sha256", "duplicate_group")
            )
            for r in rows
        ):
            raise ValueError("冻结代表图和原商品清单不一致")
        groups = {r["duplicate_group"] for r in rows}
        groups.update(
            r["duplicate_group"]
            for r in inventory
            if r.get("official_holdout")
            or r.get("quarantined")
            or r.get("audit_viewed")
            or product_hash(r["product_group"]) in official
        )
        guard = [r for r in inventory if r["duplicate_group"] in groups]
        return cls(
            {product_hash(r["product_group"]) for r in guard} | set(official),
            {r[k] for r in guard for k in ("sha256", "pixel_sha256")}
            | {r["sanitized_sha256"] for r in rows},
            {int(r["phash"], 16) for r in guard},
        )

    def check(self, group, uid, raw_digest, info):
        if (
            group in self.products
            or {uid, raw_digest, info["pixel_sha256"], info["sha256"]} & self.digests
            or any((int(info["phash"], 16) ^ p).bit_count() <= 6 for p in self.phashes)
        ):
            raise ValueError("该商品或图片与已有实验分区重复或高度相似，不能入库")


def encode(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Iterations:
    def __init__(self, queue, model, root, protected, *, isolated=False):
        self.queue = queue
        self.model = model
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.protected = protected
        self.isolated = isolated
        self.local = threading.Lock()
        self.handler = None
        self.rehearsal = None
        with self.db() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY,policy TEXT);
                CREATE TABLE IF NOT EXISTS reviews(rid TEXT PRIMARY KEY, uid TEXT UNIQUE, product TEXT UNIQUE,
                    phash TEXT,revision INTEGER,proof TEXT, job TEXT,consumed INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS journal(seq INTEGER PRIMARY KEY, job TEXT,state TEXT,entry TEXT);
            """)
            conn.execute("INSERT OR IGNORE INTO settings VALUES(1,?)", (encode(DEFAULTS),))
        self.reconcile_publications()

    def reconcile_publications(self):
        """The deployment log is authoritative, even if the app stopped before updating jobs."""
        if self.isolated or not hasattr(self.model, "catalog"):
            return
        history = self.model.catalog()["history"]
        first = {}
        for op in history:
            if op["action"] == "promote" and op["gate"]["passed"]:
                first.setdefault(op["model"], op["id"])
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            for row in db.execute("SELECT payload FROM jobs").fetchall():
                j = json.loads(row[0])
                if j["state"] != "candidate" or j["isolated"]:
                    continue
                outcome = j["result"]
                deployed = first.get(j.get("trained"))
                if deployed and outcome["model"] == j["trained"] and outcome["gate"]["passed"]:
                    j.update(state="published", installed=deployed)
                    self._save(db, j)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.root / "iterations.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def options(self):
        with self.db() as db:
            return json.loads(db.execute("SELECT policy FROM settings WHERE id=1").fetchone()[0])

    def configure(self, *, auto_queue, threshold, auto_publish):
        if (
            type(auto_queue) is not bool
            or type(auto_publish) is not bool
            or type(threshold) is not int
            or not 1 <= threshold <= 1000
            or self.isolated
            and auto_publish
        ):
            raise ValueError("阈值应为 1 至 1000 个新商品，隔离自检禁止自动上线")
        opt = dict(auto_queue=auto_queue, threshold=threshold, auto_publish=auto_publish)
        with self.db() as db:
            db.execute("UPDATE settings SET policy=? WHERE id=1", (encode(opt),))
        return opt

    def _verified(self, uid, revision, product):
        """Recheck the latest event, camera image, decision and annotation, even on a retry."""
        details = self.queue.details(uid)
        row = details["ticket"]
        snap = details["original"]
        actor = "fixture-review" if self.isolated else "01"
        source = "synthetic_fixture" if self.isolated else "live_unverified"
        if (
            type(revision) is not int
            or row["state"] != "reviewed"
            or revision != row["revision"]
            or snap["source"] != source
            or details["latest"]["source"] != source
            or not details["history"]
            or not details["events"]
            or len(details["events"]) != row["reports"]
        ):
            raise ValueError("仅限已复核的本机新商品，不能使用演示图、未核准或过期任务")
        d = details["history"][-1]
        if (
            d["outcome"] != "reviewed"
            or d["revision"] + 1 != revision
            or d["actor"] != actor
            or d["reports"] != row["reports"]
        ):
            raise ValueError("复核版本未覆盖全部反馈")
        task = self.queue.client.task(row["task_id"])
        ann = [r for r in task["annotations"] if not r.get("was_cancelled")]
        if (
            task["project"] != row["project_id"]
            or task["id"] != row["task_id"]
            or task["data"]["source"] != source
            or task["data"]["image_id"] != uid
            or task["data"]["source_digest"] != uid
            or task["data"]["snapshot_digest"] != digest(snap)
            or len(ann) != 1
            or not ann[0].get("completed_by")
            or ann[0]["task"] != row["task_id"]
            or ann[0]["id"] != d["annotation_id"]
            or annotation_hash(ann[0]) != d["result_sha"]
        ):
            raise ValueError("标注平台没有对应的有效核准记录")
        info = describe(self.queue.image_path(uid).read_bytes())
        if not self.isolated:
            reject_fixture(snap["original_digest"], info["pixel_sha256"], info["phash"])
        self.protected.check(product, uid, snap["original_digest"], info)
        proof = dict(
            uid=uid,
            product=product,
            phash=info["phash"],
            revision=revision,
            task=row["task_id"],
            project=row["project_id"],
            source=source,
            actor=actor,
            reports=row["reports"],
            approval=d["revision"],
            annotation=d["annotation_id"],
            result_sha=d["result_sha"],
            snapshot=digest(snap),
            width=info["width"],
            height=info["height"],
            original_digest=snap["original_digest"],
            pixel_digest=info["pixel_sha256"],
        )
        return dict(**proof, review_id=digest(proof)), ann[0]["result"]

    def register(self, uid, revision, product, confirmed):
        if (
            confirmed is not True
            or not isinstance(product, str)
            or not product.strip()
            or len(product) > 64
            or any(ord(c) < 32 for c in product)
        ):
            raise ValueError("核实这是经授权的新商品，并填写条码或唯一商品编号")
        code = "".join(unicodedata.normalize("NFKC", product).upper().split())
        if code.replace("-", "").isdecimal():
            code = code.replace("-", "")
        group = product_hash(code)
        # Named supplemental images bind to the product group reserved before
        # inference. An operator cannot bypass this by choosing a new SKU.
        groups = getattr(self,"known_groups",{})
        if groups:
            original = self.queue.details(safe_id(uid))["original"]["original_digest"]
            preset=groups.get(uid) or groups.get(original)
            if preset:
                alias,expected=preset
                if code!=alias and group!=expected:
                    raise ValueError("该补拍图已分组，请使用登记编号 "+alias)
                group=expected
        with self.queue.mu:
            info, _ = self._verified(safe_id(uid), revision, group)
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                for existing in db.execute("SELECT * FROM reviews").fetchall():
                    if existing["uid"] == uid:
                        if existing["rid"] == info["review_id"]:
                            return info
                        if (
                            existing["job"]
                            or existing["consumed"]
                            or existing["revision"] >= revision
                        ):
                            raise ValueError("已登记、已入库或已有任务占用该图")
                    elif (
                        existing["product"] == group
                        or json.loads(existing["proof"])["original_digest"]
                        == info["original_digest"]
                        or (int(existing["phash"], 16) ^ int(info["phash"], 16)).bit_count() <= 6
                    ):
                        raise ValueError("已登记同一商品或近重复图片")
                db.execute("DELETE FROM reviews WHERE uid=? AND job IS NULL AND consumed=0", (uid,))
                db.execute(
                    "INSERT INTO reviews(rid,uid,product,phash,revision,proof) VALUES(?,?,?,?,?,?)",
                    (info["review_id"], uid, group, info["phash"], revision, encode(info)),
                )
        return info

    def _free(self):
        with self.db() as db:
            return db.execute(
                "SELECT * FROM reviews WHERE job IS NULL AND consumed=0 ORDER BY rowid"
            ).fetchall()

    def availability(self):
        """Read jobs locally during an outage. Only writers can authorize training.

        Polling performs at most one short project probe, never one network call per
        task under the feedback mutex. Building a job still verifies each remote result.
        """
        records = self._free()
        if not records:
            return [], True
        try:
            if not hasattr(self.queue.client, "project_ready"):
                return self.available(), True
            if not self.queue.client.project_ready():
                return [], False
        except TEMPORARY:
            return [], False
        ready = []
        for r in records:
            ticket = self.queue.ticket(r["uid"])
            if ticket["state"] == "reviewed" and ticket["revision"] == r["revision"]:
                ready.append(json.loads(r["proof"]))
        return ready, True

    def available(self):
        ready = []
        for r in self._free():
            try:
                info, _ = self._verified(r["uid"], r["revision"], r["product"])
                if info == json.loads(r["proof"]):
                    ready.append(info)
            except ValueError:
                continue
        return ready

    def ingested(self):
        with self.db() as db:
            return db.execute("SELECT COUNT(*) FROM reviews WHERE consumed=1").fetchone()[0]

    def registrations(self):
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT rid,uid,revision,job,consumed FROM reviews ORDER BY rowid"
                )
            ]

    def describe_job(self, job):
        """Report only durable steps, not a guess based on elapsed time."""
        root = self.root / "runs" / safe_id(job["id"])
        progress = []
        if (root / "contract.json").exists():
            identity = read(root / "contract.json")["identity"]
            binding = digest(identity)
            lease = root / "audit/m4-training-window.json"
            job = dict(job, gpu_started=lease.is_file() and read(lease)["binding"] == binding)
            for k in ("det", "rec"):
                path = root / "runs/m3" / binding / k
                step = 0
                if (path / "latest.json").is_file():
                    pointer = read(path / "latest.json")
                    if pointer["binding"] != binding:
                        raise ValueError("进度指向其他模型")
                    step = pointer["step"]
                progress.append(
                    dict(
                        component=k,
                        step=step,
                        total=identity["recipe"][k]["baseline_steps"],
                        exported=(path / "done.json").is_file(),
                    )
                )
        return dict(job, progress=progress)

    def list(self):
        with self.db() as db:
            return [
                self.describe_job(json.loads(r[0]))
                for r in db.execute("SELECT payload FROM jobs ORDER BY rowid DESC")
            ]

    def get(self, key):
        with self.db() as db:
            return self.describe_job(self._get(db, key))

    def _get(self, db, key):
        r = db.execute("SELECT payload FROM jobs WHERE id=?", (safe_id(key),)).fetchone()
        if not r:
            raise ValueError("没有该训练任务")
        return json.loads(r[0])

    def _save(self, db, job):
        job["updated"] = now()
        db.execute(
            "INSERT INTO jobs VALUES(?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
            (job["id"], encode(job)),
        )
        db.execute(
            "INSERT INTO journal(job,state,entry) VALUES(?,?,?)",
            (job["id"], job["state"], encode(job)),
        )

    def start_iteration(self, review_ids, auto_publish=False, *, trigger="manual"):
        if (
            not isinstance(review_ids, list)
            or not review_ids
            or not all(isinstance(k, str) for k in review_ids)
            or len(set(review_ids)) != len(review_ids)
            or type(auto_publish) is not bool
        ):
            raise ValueError("需提供一组无重复的核准记录")
        opt = self.options()
        if auto_publish and (not opt["auto_publish"] or self.isolated):
            raise ValueError("自动发布默认关闭")
        requested = sorted(review_ids)
        with self.queue.mu:
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                active = self.model.state()
                proof = []
                for key in requested:
                    r = db.execute("SELECT * FROM reviews WHERE rid=?", (safe_id(key),)).fetchone()
                    if not r or r["consumed"]:
                        raise ValueError("尚未登记、版本失效或已经入库")
                    if r["job"]:
                        old = self._get(db, r["job"])
                        if old["reviews"] == requested and old["auto_publish"] == auto_publish:
                            return old["id"]
                        raise ValueError("已有任务占用这份复核记录")
                    x, _ = self._verified(r["uid"], r["revision"], r["product"])
                    if x != json.loads(r["proof"]):
                        raise ValueError("复核记录不一致")
                    proof.append(x)
                key = uuid.uuid4().hex
                job = dict(
                    id=key,
                    state="queued",
                    created=now(),
                    reviews=requested,
                    count=len(requested),
                    receipt=digest(proof),
                    parent=active["model"],
                    deployment=active["id"],
                    trigger=trigger,
                    gpu_started=False,
                    auto_publish=auto_publish,
                    isolated=self.isolated,
                    reason="",
                    attempts=0,
                )
                self._save(db, job)
                db.executemany(
                    "UPDATE reviews SET job=? WHERE rid=?", [(key, r) for r in requested]
                )
        return key

    def inherited_review(self, uid, product):
        """Read the current decision for a previously ingested product. Never rewrite its old proof."""
        with self.db() as db:
            prior = db.execute(
                "SELECT proof,revision FROM reviews WHERE uid=? AND product=? AND consumed=1",
                (uid, product),
            ).fetchone()
        if self.isolated or not prior:
            raise ValueError("父版本回流商品缺少真实入库凭据")
        data = self.queue.details(uid)
        t = data["ticket"]
        rev = t["revision"]
        if rev < prior["revision"] or not data["history"]:
            raise ValueError("继承商品的复核版本异常")
        if t["state"] == "excluded":
            last = data["history"][-1]
            if not (
                last["actor"] == "01"
                and last["outcome"] == "excluded"
                and last["revision"] + 1 == rev
                and t["reports"] == last["reports"]
                and rev > prior["revision"]
            ):
                raise ValueError("继承商品没有有效的排除决定")
            return dict(
                uid=uid, product=product, revision=rev, excluded=True, decision=digest(last)
            ), None
        if t["state"] != "reviewed":
            raise ValueError("父版本回流商品有新反馈，请先核准或排除后再建任务")
        info, label = self._verified(uid, rev, product)
        saved = json.loads(prior["proof"])
        if (rev == prior["revision"] and info != saved) or any(
            info[k] != saved[k]
            for k in ("task", "project", "snapshot", "original_digest", "pixel_digest", "product")
        ):
            raise ValueError("继承商品或原始核准记录不匹配")
        return info, label

    def confirm(self, key, *, with_results=False):
        job = self.get(key)
        result = []
        with self.queue.mu, self.db() as db:
            for rid in job["reviews"]:
                r = db.execute(
                    "SELECT * FROM reviews WHERE rid=? AND job=? AND consumed=0", (rid, key)
                ).fetchone()
                if not r:
                    raise ValueError("任务没有唯一预留这份核准记录")
                record, label = self._verified(r["uid"], r["revision"], r["product"])
                if record != json.loads(r["proof"]):
                    raise ValueError("登记内容已更新")
                result.append((record, label))
        if digest([v[0] for v in result]) != job["receipt"]:
            raise ValueError("任务绑定的输入发生变化")
        for saved in job.get("budget", {}).get("inherited", []):
            latest, _ = self.inherited_review(saved["uid"], saved["product"])
            if latest != saved:
                raise ValueError("训练期间父集商品的核准决定有变更，请重新建任务")
        return result if with_results else [v[0] for v in result]

    def on_sync(self):
        opt = self.options()
        if not opt["auto_queue"]:
            return None
        ready = self.available()
        if len(ready) < opt["threshold"]:
            return None
        return self.start_iteration(
            [r["review_id"] for r in ready], opt["auto_publish"], trigger="threshold"
        )

    def transition(self, key, state, **values):
        allowed = {
            "queued": {"building", "cancelled"},
            "building": {"training", "paused", "invalid"},
            "training": {"validating", "paused", "invalid"},
            "validating": {"paused", "invalid"},
            "paused": {"building", "cancelled"},
            "invalid": {"cancelled"},
            "candidate": {"published"},
        }
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            job = self._get(db, key)
            if state not in allowed.get(job["state"], set()):
                raise ValueError("任务状态已变化")
            if state == "building":
                job["attempts"] += 1
            job.update(state=state, **values)
            self._save(db, job)
            if state == "cancelled":
                db.execute("UPDATE reviews SET job=NULL WHERE job=? AND consumed=0", (key,))
        return job

    def finish(self, key, outcome):
        with self.queue.mu:
            self.confirm(key)
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                job = self._get(db, key)
                if job["state"] != "validating":
                    raise ValueError("仅可在验证结束后收录")
                gate = outcome["gate"]
                job.update(
                    state="candidate" if gate["passed"] else "rejected",
                    reason="、".join(gate["reasons"]),
                    result=outcome,
                )
                count = db.execute(
                    "UPDATE reviews SET consumed=1 WHERE job=? AND consumed=0", (key,)
                ).rowcount
                if count != job["count"]:
                    raise ValueError("入库数与选定记录不符")
                self._save(db, job)
        return job

    def run(self, key):
        """Called only by explicit foreground action. Nothing here is scheduled on startup."""
        if not self.handler:
            raise ValueError("当前工作台没有训练执行器")
        with (self.root / "iteration.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("已经有训练任务在运行") from None
            job = self.get(key)
            if job["state"] in {"building", "training", "validating"}:
                self.transition(key, "paused", reason="上次运行已结束，核实断点后恢复")
            job = self.transition(key, "building", reason="")
            try:
                self.confirm(key)
                return self.handler(self, job)
            except Exception as e:
                current = self.get(key)
                if current["state"] in {"building", "training", "validating"}:
                    why = (
                        str(e)[:150]
                        if isinstance(e, ValueError)
                        else "运行中断，可从已保存的进度重试"
                    )
                    self.transition(
                        key, "invalid" if isinstance(e, ValueError) else "paused", reason=why
                    )
                raise


def start_iteration(review_ids, auto_publish=False):
    from nutri.release.deploy import _request

    return _request("iterations", dict(review_ids=review_ids, auto_publish=auto_publish))["id"]
