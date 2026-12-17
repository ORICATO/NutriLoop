"""Import only the assigned, confirmed revisions, using the very same Book and public API."""

from __future__ import annotations

import json
from contextlib import contextmanager

from nutri.fields.types import Region
from nutri.handoff.roster import persist
from nutri.studio.client import Studio
from nutri.studio.codec import encode
from nutri.studio.reference import Book, truth
from nutri.studio.service import credentials, prepare_context
from scripts.assets import HOME


@contextmanager
def connected(home=HOME, *, allocate=False, port=8812):
    version, samples, entries = prepare_context(home)
    root = home / "m2/private/labeling" / version
    mapping = json.loads((root / "task-map.json").read_text())
    if mapping["version"] != version or set(mapping["tasks"]) != set(samples):
        raise ValueError("导入的项目与冻结名单不一致")
    jobs = {uid: (s, mapping["tasks"][uid]) for uid, s in samples.items()}
    auth = credentials(root)
    clients = {
        role: Studio(f"http://127.0.0.1:{port}", auth["token"], pid)
        for role, pid in mapping["projects"].items()
    }
    try:
        if allocate:
            persist(root / "actions", version, list(jobs))
        book = Book(root / "actions", version, clients, jobs)
        if not book.roster:
            raise ValueError("先由组长确认正式分工")
        yield book, entries, root / "offline"
    finally:
        for client in clients.values():
            client.http.close()


def regions_for(uid, rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 180:
        raise ValueError("框数量错误")
    result = []
    for r in rows:
        if (
            r.get("image_id", uid) != uid
            or not isinstance(r.get("text"), str)
            or len(r["text"]) > 130
            or len(r.get("box", [])) != 4
        ):
            raise ValueError("区域身份、文字或坐标错误")
        result.append(
            Region(
                uid,
                r["region_id"],
                r["kind"],
                tuple(r["box"]),
                r["text"],
                r["readability"],
                r.get("row_id"),
                r.get("basis_id"),
            )
        )
    return result


def same_action(db, uid, actor, mode, item, expected):
    """The same cumulative backup can be delivered many times, even after review."""
    previous = db.execute(
        "SELECT * FROM actions WHERE uid=? AND revision=?", (uid, item["revision"] + 1)
    ).fetchone()
    if not previous:
        return False
    if mode == "label":
        return (
            previous["operator"] == actor
            and previous["state"] == "submitted"
            and json.loads(previous["payload"]) == expected
        )
    return (
        previous["reviewer"] == actor
        and previous["state"] == ("approved" if item["accept"] else "returned")
        and previous["message"] == item["message"].strip()
    )


def apply_return(book, batch, reply, *, dry_run=False):
    if not book.roster or batch["split"] != book.split or batch["mode"] not in {"label", "review"}:
        raise ValueError("回传批次或版本无效")
    if any(reply.get(k) != batch[k] for k in ("split", "actor", "mode", "id")):
        raise ValueError("成员、用途、分区或批次不匹配")
    actor, mode = batch["actor"], batch["mode"]
    review_only = book.roster.get("purpose") == "review_only"
    if review_only and (mode != "review" or batch.get("roster") != book.roster["version"]):
        raise ValueError("复核分工与回传批次不一致")
    if actor not in ("02", "03"):
        raise ValueError("本机编号不接受离线回传")
    if not isinstance(reply.get("items"), list) or not 1 <= len(reply["items"]) <= len(
        batch["jobs"]
    ):
        raise ValueError("回传为空或超出分工数量")
    seen = set()
    todo = []
    with book.db() as db:
        for item in reply["items"]:
            uid = item["uid"]
            if (
                uid in seen
                or uid not in batch["jobs"]
                or uid not in book.jobs
                or type(item.get("revision")) is not int
                or item["revision"] != batch["jobs"][uid]
                or book.roster["authors" if mode == "label" else "reviewers"][uid] != actor
            ):
                raise ValueError("存在重复、越权或过期任务")
            seen.add(uid)
            if review_only and (item.get("operator") != actor or uid not in book.roster["open"]):
                raise ValueError("当前组员不能处理该任务")
            sample = book.jobs[uid][0]
            rows = None
            expected = None
            if mode == "label":
                if item.get("confirmed") is not True:
                    raise ValueError("缺少本人确认")
                rows = regions_for(uid, item["regions"])
                try:
                    truth(sample, rows)
                except ValueError as exc:
                    raise ValueError(f"{uid} 请原成员修订后重新导出。{exc}") from exc
                expected = encode(rows, sample.width, sample.height)
            elif (
                type(item.get("accept")) is not bool
                or not isinstance(item.get("message"), str)
                or len(item["message"]) > 160
                or (not item["accept"] and not item["message"].strip())
            ):
                raise ValueError("复核决定不完整")
            if review_only:
                allowed = {"uid", "operator", "revision", "accept", "message"}
                if item["accept"] and batch.get("edit_review"):
                    allowed.update(("regions", "confirmed"))
                    if item.get("confirmed") is not True:
                        raise ValueError("未勾选本人核对声明")
                    rows = regions_for(uid, item.get("regions"))
                    try:
                        truth(sample, rows)
                    except ValueError as exc:
                        raise ValueError(f"{uid} 需要修正。{exc}") from exc
                    expected = encode(rows, sample.width, sample.height)
                if set(item) != allowed:
                    raise ValueError("回传内容超出本批权限")
            if same_action(db, uid, actor, mode, item, expected):
                if review_only and expected is not None:
                    from nutri.handoff.revisions import difference

                    prior = db.execute(
                        "SELECT payload FROM actions WHERE uid=? AND revision=?",
                        (uid, item["revision"] + 1),
                    ).fetchone()[0]
                    if difference(uid, sample, json.loads(prior), expected):
                        raise ValueError(f"{uid} 已合并不同的修订，不能覆盖")
                continue
            state = book.state(uid, db)
            if state["revision"] != item["revision"] or not book._allowed(state, actor, mode):
                raise ValueError(f"{uid} 已有不同版本，禁止覆盖")
            if review_only and batch.get("edit_review"):
                from nutri.handoff.revisions import check_revision

                check_revision(book, db, actor, item, expected, batch)
            todo.append((uid, item, rows, expected))
    # All local checks before the first platform write. A subsequent connection
    # error is retry-safe because Book reconciles its durable outbox.
    if not dry_run:
        for uid, item, rows, expected in todo:
            if mode == "label":
                book.label(uid, actor, item["revision"], rows, True)
            elif review_only and batch.get("edit_review"):
                from nutri.handoff.revisions import commit_revision

                commit_revision(book, actor, item, expected, batch)
            else:
                book.review(uid, actor, item["revision"], item["accept"], item["message"])
    return dict(applied=len(todo), already_applied=len(seen) - len(todo))
