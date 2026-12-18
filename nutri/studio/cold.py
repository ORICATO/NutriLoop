"""M3 batches. A draft or a prediction alone never authorizes training."""

from __future__ import annotations

import hashlib
import hmac
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from nutri.data.freeze import check_frozen, part, sample_from
from nutri.data.intake import media_path, store_bytes
from nutri.data.snapshot import Reviewed
from nutri.handoff.review import verify_live
from nutri.handoff.revisions import commit_revision
from nutri.handoff.workflow import regions_for
from nutri.studio.client import Studio, digest
from nutri.studio.codec import decode, encode
from nutri.studio.hints import VERSION, propose, words_from
from nutri.studio.reference import Book, truth
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, _tasks, credentials
from scripts.assets import HOME, sha

STAGES = {"start": ("cold", 10), "prefill": ("cold", 20), "timing": ("timing", 12)}
TITLES = {"start": "首批 10 张", "prefill": "预标注 20 张", "timing": "计时参考 12 张"}


def active_split(home=HOME):
    # After M2 only the isolation metadata is needed. Never read test annotations.
    m = json.loads((home / "audit/m2/milestone.json").read_text())
    frozen = check_frozen(home / "m2/private/frozen", verify_files=False)
    if not (
        m["state"] == "verified"
        and m["sealed"]
        and m["completed"]
        and m["assignments"]["version"] == frozen["version"]
    ):
        raise ValueError("请先完成 M2 并核对分区")
    return frozen["version"]


def assigned(home, stage):
    if stage not in STAGES:
        raise ValueError("未知批次")
    role, count = STAGES[stage]
    active_split(home)
    frozen = home / "m2/private/frozen"
    rows = {r["image_id"]: r for r in part(frozen, role) if role == "timing" or r["batch"] == stage}
    if len(rows) != count or any(
        r["usage"] != role or r["is_crop"] or r["scope"] != "package" for r in rows.values()
    ):
        raise ValueError("批次范围不一致")
    return rows


def stage_dir(home, stage):
    if stage not in STAGES:
        raise ValueError("未知批次")
    return home / "m3/private" / active_split(home) / stage


def entries_for(home, stage):
    records = assigned(home, stage)
    samples = {uid: sample_from(r) for uid, r in records.items()}
    model = VERSION
    if stage == "prefill":
        raw = json.loads((stage_dir(home, stage) / "predictions.json").read_text())
        if (
            raw["split"] != active_split(home)
            or set(raw["predictions"]) != set(samples)
            or not raw["model"]
        ):
            raise ValueError("20 张预测身份不一致")
        model = raw["model"]
    else:
        inv = {
            r["uid"]: r
            for r in json.loads((home / "audit/inventory.json").read_text())
            if r["source_id"] == "off-aws" and r["uid"] in records
        }
    entries = {}
    for uid, s in samples.items():
        path = media_path(home / "m2/private/frozen" / s.usage, s)
        if sha(path) != s.sanitized_sha256:
            raise ValueError("冻结图像变化")
        if stage == "prefill":
            rec = raw["predictions"][uid]
            if rec["sha256"] != s.sanitized_sha256:
                raise ValueError("预测与图像不一致")
            regions = decode(uid, rec["result"], s.width, s.height)
            score = rec["score"]
        else:
            words = words_from(records[uid], inv[uid], home)
            regions = propose(uid, s.width, s.height, words)
            score = min(len(regions) / 17, 1)
        entries[uid] = (path, regions, score)
    return samples, entries, model


class ColdBook(Book):
    """Record a separate AI draft followed by an editable approval from member 01."""

    def __init__(self, root, split, clients, jobs, *, stage):
        if stage not in STAGES or not jobs:
            raise ValueError("无效批次")
        role = STAGES[stage][0]
        for uid, (s, _) in jobs.items():
            if s.image_id != uid or s.usage != role or (role == "cold" and s.batch != stage):
                raise ValueError("禁止跨用途或批次提交")
        self.stage = stage
        super().__init__(root, split, clients, jobs)
        self.roster = {"authors": dict.fromkeys(jobs, "AI"), "reviewers": dict.fromkeys(jobs, "01")}

    def _allowed(self, state, op, mode):
        if mode == "label":
            return (
                op == "AI"
                and state["state"] in ("new", "returned")
                and state.get("pending_op", "AI") == "AI"
            )
        return (
            mode == "review"
            and op == "01"
            and state["state"] == "submitted"
            and state["operator"] == "AI"
            and not state.get("pending_op")
        )

    def _edit(self, db, uid, op, revision, mode):
        # Only the scoped draft command calls this path. The web endpoint calls confirm().
        if mode != "label" or op != "AI":
            raise ValueError("请通过本人确认的复核入口提交")
        db.execute("BEGIN IMMEDIATE")
        s = self.state(uid, db)
        if type(revision) is not int or revision != s["revision"] or not self._allowed(s, op, mode):
            raise ValueError("已提交的稿件不能覆盖")
        sample, tid = self.jobs[uid]
        return s, sample, tid, self.clients[sample.usage]

    def draft(self, uid, regions):
        return self._queue_label(uid, "AI", self.state(uid)["revision"], regions)

    def confirm(self, body):
        uid = body["uid"]
        if (
            body.get("operator") != "01"
            or type(body.get("revision")) is not int
            or type(body.get("accept")) is not bool
            or not isinstance(body.get("message"), str)
            or len(body["message"]) > 160
        ):
            raise ValueError("成员、版本或复核意见不正确")
        sample, _ = self.jobs[uid]
        result = None
        if body["accept"]:
            if body.get("confirmed") is not True:
                raise ValueError("请逐项核对并勾选确认")
            rows = regions_for(uid, body.get("regions"))
            truth(sample, rows)
            result = encode(rows, sample.width, sample.height)
        elif "regions" in body or not body["message"].strip():
            raise ValueError("退回需注明问题，退回不采用编辑内容")
        commit_revision(self, "01", body, result, {"id": self.stage + "-" + self.split[:12]})
        return self.state(uid)["revision"]


@contextmanager
def provision_batch(stage, home=HOME, ls_port=8812, port=8813, *, start_server=True):
    version = active_split(home)
    root = stage_dir(home, stage)
    shared = root.parent / "studio"
    auth = credentials(shared)
    secret = bytes.fromhex(auth["media"])
    from contextlib import nullcontext

    server = (
        local_studio(
            shared / "local-instance", ls_port, credentials=(auth["token"], auth["password"])
        )
        if start_server
        else nullcontext()
    )
    samples, entries, model = entries_for(home, stage)
    with server:
        client = Studio(f"http://127.0.0.1:{ls_port}", auth["token"])
        try:
            role = STAGES[stage][0]
            _find_project(client, f"NutriLoop M3 {version[:12]} {stage}")
            active = _tasks(client)
            if set(active) - set(entries):
                raise ValueError("项目含意外任务")
            missing = []
            for uid, (path, regs, score) in entries.items():
                s = samples[uid]
                sign = hmac.new(secret, uid.encode(), hashlib.sha256).hexdigest()
                data = dict(
                    image_id=uid,
                    image=f"http://127.0.0.1:{port}/media/{uid}/{sign}",
                    source_digest=s.sanitized_sha256,
                    dataset=version,
                    stage=stage,
                )
                if uid in active:
                    if active[uid]["data"] != data:
                        raise ValueError("已有任务身份不一致")
                    continue
                item = {"data": data}
                if regs:
                    item["predictions"] = [
                        dict(
                            model_version=model, score=score, result=encode(regs, s.width, s.height)
                        )
                    ]
                missing.append(item)
            if missing:
                client.import_tasks(missing)
            active = _tasks(client)
            if set(active) != set(entries):
                raise ValueError("批量导入不完整")
            jobs = {uid: (s, active[uid]["id"]) for uid, s in samples.items()}
            registry = dict(
                version=version,
                model=model,
                stage=stage,
                project_id=client.project_id,
                tasks={u: t for u, (_, t) in jobs.items()},
            )
            store_bytes(root / "task-map.json", json.dumps(registry, sort_keys=True).encode())
            book = ColdBook(root / "actions", version, {role: client}, jobs, stage=stage)
            yield book, entries, secret, model
        finally:
            client.http.close()


def import_drafts(book, folder, *, new_only=False):
    """Prevalidate the whole batch before publishing. Never import any review decision."""
    work = []
    for uid, (s, _) in book.jobs.items():
        state = book.state(uid)
        if state["state"] not in ({"new"} if new_only else {"new", "returned"}):
            continue
        data = json.loads((Path(folder) / (uid + ".json")).read_text())
        if (
            data["uid"] != uid
            or data["image_sha256"] != s.sanitized_sha256
            or data["prior_revision"] != state["revision"]
        ):
            raise ValueError(f"{uid} 初稿范围或修订版本有误")
        rows = regions_for(uid, data["regions"])
        truth(s, rows)
        work.append((uid, rows))
    for uid, rows in work:
        book.draft(uid, rows)
        verify_live(book, uid)
    return len(work)


def export_approved(book, home=HOME):
    """Link a verified public API annotation to the exact assented region list."""
    role = STAGES[book.stage][0]
    client = book.clients[role]
    if book.counts()["approved"] != len(book.jobs):
        raise ValueError("尚未全部由 01 复核通过")
    client.reviews = book.proofs(role)
    records = client.export_reviewed(client.project_id)
    if {r["data"]["image_id"] for r in records} != set(book.jobs) or len(records) != len(book.jobs):
        raise ValueError("平台导出不完整")
    reviewed = []
    for record in records:
        uid = record["data"]["image_id"]
        s, task = book.jobs[uid]
        if (
            record["task_id"] != task
            or record["data"]["source_digest"] != s.sanitized_sha256
            or record["data"]["dataset"] != book.split
        ):
            raise ValueError("复核与图片身份不符")
        verify_live(book, uid)
        regions = tuple(
            sorted(
                decode(uid, record["annotation"]["result"], s.width, s.height),
                key=lambda r: r.region_id,
            )
        )
        truth(s, regions)
        proof = dict(record["proof"], regions_sha256=digest([asdict(r) for r in regions]))
        if proof["reviewer"] != "01" or proof["operator"] != "AI":
            raise ValueError("复核来源有误")
        reviewed.append(Reviewed(s, regions, proof))
    for rec in reviewed:
        if role == "cold":
            dest = home / "m2/private/approvals" / book.split / (rec.sample.image_id + ".json")
            store_bytes(dest, json.dumps(rec.approval, sort_keys=True).encode())
    path = book.root.parent / "reviewed.json"
    store_bytes(
        path,
        json.dumps(
            [asdict(r) for r in sorted(reviewed, key=lambda t: t.sample.image_id)],
            ensure_ascii=False,
            sort_keys=True,
        ).encode(),
    )
    return reviewed
