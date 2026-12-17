"""Manual issue/import commands. Does not send files, start networking or transfer answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

from nutri.handoff.archive import inspect_zip, issue, member_key
from nutri.handoff.crypto import read_return
from nutri.handoff.workflow import apply_return, connected
from nutri.studio.client import digest
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT

DESK = ROOT / "outputs/小组离线标注"


def setup_folders(desk):
    for name in ("待分发", "仅组长保留", "回传放这里"):
        (desk / name).mkdir(parents=True, exist_ok=True)
    for name, action in (
        ("核对回传", "check"),
        ("合并回传", "import"),
        ("生成复核包", "review"),
        ("生成退回修订包", "label"),
        ("查看分工进度", "status"),
    ):
        path = desk / (name + ".cmd")
        body = (
            '@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0..\\.."\r\n'
            f"wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh handoff {action}\r\n"
            "if errorlevel 1 echo The operation did not complete. Please check the message above.\r\n"
            "pause\r\n"
        )
        if not path.exists():
            path.write_bytes(body.encode("ascii"))
    note = ROOT / "docs/M2-离线协作.md"
    if note.is_file():
        (desk / "组长操作.md").write_bytes(note.read_bytes())


def export_key_file(private, actor, desk):
    """The owner hands this code to that one member through a separate channel."""
    file = desk / "仅组长保留" / f"成员{actor}_单独发送的口令.txt"
    secret = member_key(private, actor)
    if file.exists() and file.read_text(encoding="utf-8").strip() != secret:
        raise ValueError(f"{actor} 的原口令文件内容变化，禁止覆盖")
    if not file.exists():
        with file.open("x", encoding="utf8") as out:
            out.write(secret + "\n")


def verify_delivery(book, private, info):
    region_ids = set()
    meta = inspect_zip(info["archive"], member_key(private, info["actor"]))
    if meta["split"] != book.split or meta["id"] != info["id"] or meta["mode"] != info["mode"]:
        raise ValueError("包内版本不一致")
    responsible = book.roster["authors" if meta["mode"] == "label" else "reviewers"]
    for row in meta["tasks"]:
        uid = row["uid"]
        if responsible[uid] != info["actor"] or uid in region_ids:
            raise ValueError("越权或重复图片")
        if book.jobs[uid][0].sanitized_sha256 != row["asset_sha256"]:
            raise ValueError("不是脱敏副本")
        region_ids.add(uid)
    return region_ids


def report(book):
    stats = {}
    for op in ("01", "02", "03"):
        stats[op] = dict(
            allocated=sum(v == op for v in book.roster["authors"].values()),
            unsubmitted=len(book.pending(op, "label")),
            awaiting_review=len(book.pending(op, "review")),
        )
    return dict(
        split=book.split, roster=book.roster["version"], by_member=stats, overall=book.counts()
    )


def make_packages(book, entries, private, desk, mode, *, initial=False):
    outputs = []
    pool = set()
    for op in ("02", "03"):
        entry = issue(book, entries, private, desk, op, mode)
        if entry is None:
            print("成员", op, "当前没有待发任务。")
            continue
        if initial and entry["count"] != 23:
            raise ValueError("首批未达每人 23 张，请核对现有记录")
        ids = verify_delivery(book, private, entry)
        if ids & pool:
            raise ValueError("离线包之间出现交叉")
        pool.update(ids)
        export_key_file(private, op, desk)
        summary = dict(
            actor=op,
            file=entry["archive"].name,
            items=entry["count"],
            kind=mode,
            id=entry["id"],
            bytes=entry["size"],
            sha256=entry["sha256"],
        )
        outputs.append(summary)
        print("已校验", op, summary["file"], summary["items"], "张，ZIP 字节", summary["bytes"])
    if initial and len(pool) != 46:
        raise ValueError("首批离线任务集合不符")
    if outputs:
        delivery = dict(**report(book), batches=outputs, overlap=0, photos_verified=len(pool))
        stamp = digest(outputs)[:12]
        atomic_json(private / "delivery" / (stamp + ".json"), delivery)
        atomic_json(desk / "仅组长保留" / ("分发记录_" + stamp + ".json"), delivery)
        if initial:
            atomic_json(HOME / "audit/m2/handoff.json", delivery)
    return outputs


def apply_file(book, private, path, dry_run, *, expected_sha=None):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 12 * 1024 * 1024:
        raise ValueError("回传文件大小或路径有误")
    data = path.read_bytes()
    file_sha = hashlib.sha256(data).hexdigest()
    if expected_sha is not None and file_sha != expected_sha:
        raise ValueError("回传文件在核对后已变化，请重新核对")
    if data[6:8] not in {b"02", b"03"}:
        raise ValueError("成员编号不符")
    actor = data[6:8].decode("ascii")
    if not (private / (actor + ".key")).is_file():
        raise ValueError("缺少原始发包口令，请找回原始记录")
    reply = read_return(member_key(private, actor), data)
    if not re.fullmatch(r"[a-f0-9]{24}", reply.get("id", "")):
        raise ValueError("批次编号有误")
    reg = private / "batches" / (reply["id"] + ".json")
    if not reg.is_file():
        raise ValueError("未查到原始发包记录")
    batch = json.loads(reg.read_text())
    if batch.get("roster") != book.roster["version"]:
        raise ValueError("原始分工不一致")
    if book.roster.get("purpose") == "review_only" and batch.get("edit_review") is not True:
        raise ValueError("该文件不属于本次可编辑复核")
    stats = apply_return(book, batch, reply, dry_run=dry_run)
    receipt = dict(
        file_sha256=file_sha,
        actor=actor,
        batch=batch["id"],
        mode=batch["mode"],
        dry_run=dry_run,
        **stats,
    )
    if batch["mode"] == "review":
        approved = sum(row["accept"] for row in reply["items"])
        receipt["outcomes"] = dict(
            approved=approved, returned=len(reply["items"]) - approved, assigned=len(batch["jobs"])
        )
    if not dry_run:
        record = private / "receipts" / (receipt["file_sha256"] + ".json")
        if not record.exists():
            atomic_json(record, receipt)
    return receipt


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("allocate", "status", "label", "review", "import", "check")
    )
    args = parser.parse_args()
    setup_folders(DESK)
    with connected(allocate=args.action == "allocate") as (book, entries, private):
        if args.action == "status":
            print(json.dumps(report(book), ensure_ascii=False, indent=2))
        elif args.action in {"allocate", "label", "review"}:
            make_packages(
                book,
                entries,
                private,
                DESK,
                "review" if args.action == "review" else "label",
                initial=args.action == "allocate",
            )
        else:
            files = sorted((DESK / "回传放这里").glob("*.nlreturn"))
            if not files:
                raise SystemExit("请把组员发回的 .nlreturn 文件放到「回传放这里」目录")
            fail = 0
            for file in files:
                try:
                    r = apply_file(book, private, file, args.action == "check")
                    print(
                        file.name,
                        "待合并" if r["dry_run"] else "已合并",
                        r["applied"],
                        "重复跳过",
                        r["already_applied"],
                    )
                except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                    fail += 1
                    print(file.name, "未通过，请确认后重试", str(exc)[:155])
            if fail:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
