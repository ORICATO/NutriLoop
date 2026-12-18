"""M4 independent review of the pooled selections and six exact cumulative snapshots."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict

from nutri.data.freeze import sample_from
from nutri.data.snapshot import Reviewed, build_snapshot, verify_snapshot
from nutri.experiment.rounds import (
    ARMS,
    SEEDS,
    cohort,
    cumulative,
    directory,
    freeze_json,
    lock_selection,
    path_for,
    previous_round,
    read,
    selection,
    tag,
)
from nutri.experiment.signals import prediction_files
from nutri.handoff.review import verify_live
from nutri.handoff.workflow import regions_for
from nutri.studio.backend import serve
from nutri.studio.client import digest
from nutri.studio.codec import decode, encode
from nutri.studio.cold import ColdBook, active_split, import_drafts
from nutri.studio.cold_ui import cold_app
from nutri.studio.reference import Book, truth
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, _tasks, credentials
from scripts.assets import HOME
from scripts.cold_stage import load_reviewed

_review_ms = ContextVar("active_review_ms", default=None)


class RoundBook(ColdBook):
    """Reuse the immutable Book and the exact same public API commit/retry rules."""

    def __init__(self, root, split, clients, jobs, n, allowed):
        self.round_id = n
        self.stage = tag(n)
        self.title = self.stage + " · 入选图复核"
        if (
            not jobs
            or set(jobs) != set(allowed)
            or set(clients) != {"pool"}
            or any(
                s.image_id != uid or s.usage != "pool" or s.batch != self.stage or s.is_crop
                for uid, (s, _) in jobs.items()
            )
        ):
            raise ValueError("复核范围必须来自本轮已固定的入选并集")
        Book.__init__(self, root, split, clients, jobs)
        self.roster = {"authors": dict.fromkeys(jobs, "AI"), "reviewers": dict.fromkeys(jobs, "01")}
        with self.db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS costs(uid TEXT,revision INT,actor TEXT,active_ms INT,PRIMARY KEY(uid,revision))"
            )

    def confirm(self, body):
        ms = body.get("active_ms")
        if type(ms) is not int or not 0 < ms < 24 * 3600000:
            raise ValueError("请在当前复核页面提交有效计时")
        token = _review_ms.set(ms)
        try:
            return super().confirm(body)
        finally:
            _review_ms.reset(token)

    def _insert(self, db, s, state, operator, reviewer, message, annotation):
        rev = super()._insert(db, s, state, operator, reviewer, message, annotation)
        if reviewer:
            ms = _review_ms.get()
            if not ms:
                raise ValueError("缺少人工操作时间")
            db.execute("INSERT INTO costs VALUES(?,?,?,?)", (s["uid"], rev, reviewer, ms))
        return rev

    def durations(self):
        with self.db() as db:
            return dict(db.execute("SELECT uid,SUM(active_ms) FROM costs GROUP BY uid"))


def batch_entries(n, home=HOME):
    # Fixed reference prefill from the first seed for both arms. Never send
    # sampling strategy, ranking, votes or membership to the human editor.
    locked = selection(n, home)
    loc = directory(n, home)
    source = cohort(n, home)
    samples = {}
    entries = {}
    model = read(loc / "plan.json")["parent_models"]["17"]
    for u in locked["union"]:
        s = sample_from(source[u])
        samples[u] = s
        record = prediction_files(loc, u)[0]["17"]
        if record["model"] != model or record["image_sha256"] != s.sanitized_sha256:
            raise ValueError("初始模型或来源不符")
        suggested = record["snapshot"]["editor"]
        regs = regions_for(u, suggested) if suggested else []
        score = sum(r.get("detection_confidence", 0.0) or 0 for r in suggested) / max(1, len(regs))
        entries[u] = (path_for(source[u], home), regs, score)
    return samples, entries, model


@contextmanager
def platform(n, home=HOME, port=8823):
    lock_selection(n, home)
    loc = directory(n, home)
    locked = selection(n, home)
    samples, entries, model = batch_entries(n, home)
    version = active_split(home)
    root = loc.parent / "studio"
    auth = credentials(root)
    secret = bytes.fromhex(auth["media"])
    with local_studio(
        root / "local-instance", 8822, credentials=(auth["token"], auth["password"])
    ) as client:
        _find_project(client, f"NutriLoop M4 {version[:12]} {tag(n)}")
        existing = _tasks(client)
        if set(existing) - set(samples):
            raise ValueError("项目包含并集外样本")
        missing = []
        for uid, (path, regs, score) in entries.items():
            signature = hmac.new(secret, uid.encode(), hashlib.sha256).hexdigest()
            s = samples[uid]
            data = dict(
                image_id=uid,
                image=f"http://127.0.0.1:{port}/media/{uid}/{signature}",
                dataset=version,
                source_digest=s.sanitized_sha256,
                batch=tag(n),
                scope="pool",
                allocation=locked["signature"],
            )
            if uid in existing:
                if existing[uid]["data"] != data:
                    raise ValueError("同名任务与分区不一致")
                continue
            item = {"data": data}
            if regs:
                item["predictions"] = [
                    dict(model_version=model, score=score, result=encode(regs, s.width, s.height))
                ]
            missing.append(item)
        if missing:
            client.import_tasks(missing)
        active = _tasks(client)
        if set(active) != set(samples):
            raise ValueError("输入平台任务不完整")
        jobs = {u: (s, active[u]["id"]) for u, s in samples.items()}
        freeze_json(
            loc / "task-map.json",
            dict(
                split=version,
                project=client.project_id,
                model=model,
                allocation=locked["signature"],
                tasks={u: t for u, (_, t) in jobs.items()},
            ),
        )
        book = RoundBook(loc / "actions", version, {"pool": client}, jobs, n, locked["union"])
        yield book, entries, secret, model


def export_round(n, book, home=HOME):
    loc = directory(n, home)
    locked = selection(n, home)
    client = book.clients["pool"]
    client.reviews = book.proofs("pool")
    data = client.export_reviewed(client.project_id)
    ms = book.durations()
    if (
        set(book.jobs) != set(locked["union"])
        or len(data) != len(book.jobs)
        or set(ms) != set(book.jobs)
        or {r["data"]["image_id"] for r in data} != set(book.jobs)
    ):
        raise ValueError("复核范围或时间记录不符")
    reviewed = []
    for r in data:
        uid = r["data"]["image_id"]
        s, tid = book.jobs[uid]
        if r["task_id"] != tid or r["data"]["allocation"] != locked["signature"]:
            raise ValueError("标注批次被修改")
        verify_live(book, uid)
        regs = tuple(
            sorted(
                decode(uid, r["annotation"]["result"], s.width, s.height), key=lambda x: x.region_id
            )
        )
        truth(s, regs)
        proof = dict(
            r["proof"],
            allocation=locked["signature"],
            regions_sha256=digest([asdict(x) for x in regs]),
        )
        if proof["reviewer"] not in {"01", "02", "03"} or proof["operator"] != "AI":
            raise ValueError("缺少独立人工复核")
        reviewed.append(Reviewed(s, regs, proof))
    for row in reviewed:
        freeze_json(
            home / "m2/private/approvals" / book.split / (row.sample.image_id + ".json"),
            row.approval,
        )
    body = dict(
        split=book.split,
        allocation=locked["signature"],
        project=client.project_id,
        items=[asdict(x) for x in sorted(reviewed, key=lambda x: x.sample.image_id)],
        active_ms=ms,
    )
    freeze_json(loc / "approved.json", dict(body, signature=digest(body)))
    print(tag(n), "verified through public API", len(data), "approvals", flush=True)


def submit_returned(book, proposals):
    """Accept only a correction bound to an explicit rejection. Cannot publish a human decision."""
    if not isinstance(proposals, list) or not proposals:
        raise ValueError("没有待修订的初稿")
    ready = {}
    for entry in proposals:
        if not isinstance(entry, dict) or set(entry) != {
            "uid",
            "image_sha256",
            "prior_revision",
            "regions",
        }:
            raise ValueError("修订稿字段不完整或混入复核决定")
        uid = entry["uid"]
        if not isinstance(uid, str) or uid not in book.jobs or uid in ready:
            raise ValueError("重复或非本批任务")
        s, _ = book.jobs[uid]
        state = book.state(uid)
        if (
            state["state"] != "returned"
            or state["reviewer"] != "01"
            or type(entry["prior_revision"]) is not int
            or entry["prior_revision"] != state["revision"]
            or entry["image_sha256"] != s.sanitized_sha256
        ):
            raise ValueError("仅可修订被退回的当前版本")
        regs = regions_for(uid, entry["regions"])
        truth(s, regs)
        verify_live(book, uid)
        if digest(encode(regs, s.width, s.height)) == digest(json.loads(state["payload"])):
            raise ValueError("退回后须根据意见修正初稿")
        ready[uid] = (entry["prior_revision"], regs)
    for uid, (rev, rows) in ready.items():
        book._queue_label(uid, "AI", rev, rows)
        verify_live(book, uid)
    return list(ready)


def revise(n, home=HOME):
    """Connect to the already running local project without restarting the reviewer UI."""
    from nutri.studio.client import Studio
    from scripts.assets import ROOT

    loc = directory(n, home)
    if (loc / "approved.json").exists():
        raise ValueError("本轮已导出，不可改写")
    locked = selection(n, home)
    split = active_split(home)
    tasks = read(loc / "task-map.json")
    auth = credentials(loc.parent / "studio")
    client = Studio("http://127.0.0.1:8822", auth["token"], tasks["project"])
    active = _tasks(client)
    if (
        tasks["split"] != split
        or tasks["allocation"] != locked["signature"]
        or tasks["tasks"] != {uid: row["id"] for uid, row in active.items()}
        or any(row["data"]["allocation"] != locked["signature"] for row in active.values())
    ):
        raise ValueError("活动的标注项目与本轮不符")
    samples = cohort(n, home)
    jobs = {uid: (sample_from(samples[uid]), tid) for uid, tid in tasks["tasks"].items()}
    book = RoundBook(loc / "actions", split, {"pool": client}, jobs, n, locked["union"])
    drafts = read(ROOT / "outputs/m4" / tag(n) / "annotate/revisions.json")
    return dict(round=n, resubmitted=submit_returned(book, drafts))


def serve_drafts(n, home=HOME):
    with platform(n, home) as (book, entries, secret, model):
        new = import_drafts(book, directory(n, home) / "drafts", new_only=True)
        print("AI 初稿已写入", new, book.counts(), flush=True)
        if book.counts()["approved"] != len(book.jobs):
            with serve(cold_app(book, entries, secret, model, 8823), 8823):
                print(tag(n), "http://127.0.0.1:8823/", flush=True)
                while book.counts()["approved"] < len(book.jobs):
                    time.sleep(2)
                time.sleep(3)
        export_round(n, book, home)


def all_reviewed(n, home=HOME):
    records = {
        x.sample.image_id: x for stage in ("start", "prefill") for x in load_reviewed(home, stage)
    }
    for i in range(1, n + 1):
        locked = selection(i, home)
        path = directory(i, home) / "approved.json"
        if not path.is_file():
            raise ValueError(f"R{i} 尚未完成全部真人复核")
        batch = read(path)
        if (
            batch["signature"] != digest({k: v for k, v in batch.items() if k != "signature"})
            or batch["allocation"] != locked["signature"]
            or sorted(x["sample"]["image_id"] for x in batch["items"]) != locked["union"]
        ):
            raise ValueError("复核内容或选样版本被修改")
        allowed = cohort(i, home)
        for item in batch["items"]:
            s = sample_from(item["sample"])
            uid = s.image_id
            if s != sample_from(allowed[uid]) or uid in records:
                raise ValueError("跨批次或同图重复")
            regs = tuple(regions_for(uid, item["regions"]))
            proof = item["approval"]
            if (
                proof["allocation"] != locked["signature"]
                or proof["regions_sha256"] != digest(item["regions"])
                or proof["decision"] != "approved"
                or proof["operator"] == proof["reviewer"]
            ):
                raise ValueError("复核证据缺失")
            records[uid] = Reviewed(s, regs, proof)
    return records


def compose(old, extra, eligible, n):
    ids = cumulative(old, extra, n)
    if not set(ids) <= set(eligible):
        raise ValueError("未获批准的样本")
    return [eligible[uid] for uid in ids]


def previous_version(n, seed, arm, home=HOME):
    if n == 1:
        return read(home / "audit/m3/prefill.json")["dataset"]
    return previous_round(n - 1, home)["arms"][str(seed)][arm]["dataset"]


def versions(n, home=HOME):
    lock_selection(n, home)
    loc = directory(n, home)
    decision = selection(n, home)
    approved = read(loc / "approved.json")
    eligible = all_reviewed(n, home)
    result = {}
    for seed in SEEDS:
        result[str(seed)] = {}
        for a in ARMS:
            ids = decision["draws"][str(seed)][a]["selected"]
            parent = previous_version(n, seed, a, home)
            before = verify_snapshot(home / "data/versions" / parent)
            merged = compose(before["ids"], ids, eligible, n)
            snap = build_snapshot(parent, merged, [r.sample.image_id for r in merged], home=home)
            result[str(seed)][a] = dict(
                dataset=snap.version,
                parent=parent,
                additional=sorted(ids),
                stats=snap.stats,
                review_ms=sum(approved["active_ms"][u] for u in ids),
                added_boxes=sum(len(eligible[u].regions) for u in ids),
                added_texts=sum(
                    sum(
                        t.kind != "table" and t.readability == "readable"
                        for t in eligible[u].regions
                    )
                    for u in ids
                ),
            )
            print(tag(n), seed, a, snap.version[:12], snap.stats["images"], flush=True)
    payload = dict(
        round=n, allocation=decision["signature"], approved=approved["signature"], sets=result
    )
    freeze_json(loc / "versions.json", dict(payload, signature=digest(payload)))
    return {
        "round": n,
        "selected_union": len(approved["items"]),
        "snapshots": 6,
        "per_dataset": 30 + 20 * n,
    }
