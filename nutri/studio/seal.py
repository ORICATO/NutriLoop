"""Independent, immutable exports. Nothing under evaluation/locked is training input."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from nutri.data.intake import safe_id
from nutri.fields.types import Sample
from nutri.studio.client import approved, digest
from nutri.studio.codec import decode
from nutri.studio.reference import truth
from nutri.train.supervise import atomic_json
from scripts.assets import sha


@dataclass(frozen=True)
class Reference:
    sample: Sample
    photo: Path
    proof: dict
    annotation: dict


def verify_reference(folder):
    """Only integrity checks. Do not deserialize text fields to select a release."""
    root = Path(folder)
    path = root / "manifest.json"
    if not path.is_file():
        raise ValueError("参考清单不存在")
    data = json.loads(path.read_text())
    body = {k: v for k, v in data.items() if k != "version"}
    if (
        data["version"] != digest(body)
        or data["training_eligible"]
        or data["role"] not in {"validation", "test"}
    ):
        raise ValueError("参考版本或用途异常")
    actual = {
        p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file() and p != path
    }
    if not actual or actual != data["files"]:
        raise ValueError("参考文件不完整或已改变")
    return data


def write_reference(dest, split, role, items, allowed):
    """Verify every platform revision and independent proof before committing a sealed tree."""
    if role not in {"test", "validation"} or not split or not items:
        raise ValueError("用途或版本无效")
    ids = [r.sample.image_id for r in items]
    if len(set(ids)) != len(ids) or set(ids) != set(allowed):
        raise ValueError("参考集合不一致")
    ordered = sorted(items, key=lambda r: r.sample.image_id)
    tasks = set()
    projects = set()
    fields = []
    annotations = []
    for ref in ordered:
        s, a, p = ref.sample, ref.annotation, ref.proof
        uid = safe_id(s.image_id)
        if (
            allowed[uid] != s
            or s.usage != role
            or p["image_id"] != uid
            or p["usage"] != role
            or p["split"] != split
            or sha(ref.photo) != s.sanitized_sha256
        ):
            raise ValueError("样本身份、图片、分区或复核版本不一致")
        task = p["task_id"]
        approved({"id": task, "project": p["project_id"], "annotations": [a]}, p)
        if task in tasks:
            raise ValueError("参考任务重复")
        tasks.add(task)
        projects.add(p["project_id"])
        regions = decode(uid, a["result"], s.width, s.height)
        values = truth(s, regions)
        fields.extend(v.as_record() for v in values)
        # Keep raw public-API results, but not account data, signed URLs or server secrets.
        annotations.append(dict(sample=asdict(s), approval=p, result=a["result"]))
    if len(projects) != 1:
        raise ValueError("同一保留区出现混合项目")
    dest = Path(dest)
    source_digest = digest(annotations)
    if dest.exists():
        existing = verify_reference(dest)
        if (
            existing["source_digest"] != source_digest
            or existing["role"] != role
            or existing["split"] != split
        ):
            raise ValueError("已存在不同的封存版本，禁止原地覆盖")
        return existing
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "build"
        (folder / "images").mkdir(parents=True)
        for ref in ordered:
            (folder / "images" / (ref.sample.image_id + ".png")).write_bytes(ref.photo.read_bytes())
        for name, rows in [("fields", fields), ("annotations", annotations)]:
            (folder / (name + ".jsonl")).write_text(
                "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
            )
        body = dict(
            split=split,
            role=role,
            training_eligible=False,
            count=len(items),
            fields=len(fields),
            source_digest=source_digest,
            project_id=next(iter(projects)),
            files={
                p.relative_to(folder).as_posix(): sha(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file()
            },
        )
        atomic_json(folder / "manifest.json", {**body, "version": digest(body)})
        verify_reference(folder)
        for f in folder.rglob("*"):
            if f.is_file():
                f.chmod(0o400)
        os.rename(folder, dest)
    return verify_reference(dest)


def seal_book(book, home):
    if book.counts()["approved"] != len(book.jobs):
        raise ValueError("仍有未标注或未独立复核的任务")
    if (
        set(book.clients) != {"validation", "test"}
        or len({c.project_id for c in book.clients.values()}) != 2
    ):
        raise ValueError("验证和测试必须分设不同项目")
    prepared = {}
    for role, client in book.clients.items():
        client.reviews = book.proofs(role)
        rows = client.export_reviewed(client.project_id)
        allowed = {s.image_id: s for s, _ in book.jobs.values() if s.usage == role}
        references = []
        for r in rows:
            uid = r["data"]["image_id"]
            s = allowed[uid]
            if book.jobs[uid][1] != r["task_id"]:
                raise ValueError("导出任务与原分配不符")
            references.append(Reference(s, book.paths[uid], r["proof"], r["annotation"]))
        prepared[role] = (references, allowed)
    result = {}
    for role, (refs, allowed) in prepared.items():
        dest = home / ("evaluation/locked" if role == "test" else "data/validation") / book.split
        info = write_reference(dest, book.split, role, refs, allowed)
        result[role] = {key: info[key] for key in ("count", "fields", "version", "project_id")}
    summary = dict(split=book.split, independent_review=True, training_eligible=False, roles=result)
    atomic_json(home / "audit/m2/reference-receipt.json", summary)
    return summary
