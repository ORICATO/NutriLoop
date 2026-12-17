"""Issue existing drafts or receive independent editable reviews on the owner's machine."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from contextlib import contextmanager, nullcontext
from dataclasses import asdict

from nutri.data.freeze import check_frozen, part, sample_from
from nutri.data.intake import media_path, store_bytes
from nutri.handoff.archive import inspect_zip, issue, member_key
from nutri.handoff.history import history_page
from nutri.handoff.review import collect_plan, eligible, validate_reviews, verify_live
from nutri.studio.client import Studio
from nutri.studio.codec import decode
from nutri.studio.reference import Book
from nutri.studio.server import local_studio
from nutri.studio.service import ROLES, credentials
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.doctor import available
from scripts.handoff import apply_file, export_key_file

DESK = ROOT / "outputs/小组离线复核"
ACTORS = ("02", "03")


def setup(desk):
    for name in ("仅组长保留", "待分发", "回传放这里"):
        (desk / name).mkdir(parents=True, exist_ok=True)
    for name, action in (
        ("01_核对回传", "check"),
        ("02_合并回传", "import"),
        ("03_查看进度", "status"),
        ("04_查看修改记录", "history"),
    ):
        path = desk / (name + ".cmd")
        body = (
            '@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0..\\.." || exit /b 1\r\n'
            f"wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh review-packets {action}\r\n"
            "if errorlevel 1 (\r\n  echo Operation incomplete. Please check the message above.\r\n  pause\r\n  exit /b 1\r\n)\r\n"
        )
        if action == "history":
            body += 'start "" "%~dp0仅组长保留\\复核修改记录.html"\r\n'
        else:
            body += "pause\r\n"
        path.write_bytes(body.encode("utf-8"))
    note = ROOT / "docs/M2-离线复核交接.md"
    if note.is_file():
        (desk / "组长操作.txt").write_text(note.read_text(), encoding="utf-8-sig", newline="\r\n")


def require_clean(root):
    # The workbench owns this database. Platform data is only read through Studio.
    path = root / "workflow.db"
    if not path.is_file():
        raise ValueError("缺少本机初标账本")
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT 1 FROM outbox").fetchone():
            raise ValueError("尚未完成的初标写入，请先对账")


@contextmanager
def session(action, home=HOME, port=8812):
    if (home / "audit/m2/reference-receipt.json").exists() and action not in ("status", "history"):
        raise ValueError("已经封存，不能再更改复核结果")
    frozen = home / "m2/private/frozen"
    split = check_frozen(frozen, verify_files=action in ("issue", "import"))
    version = split["version"]
    root = home / "m2/private/labeling" / version
    private = root / "offline-review"
    mapping = json.loads((root / "task-map.json").read_text())
    samples = {}
    entries = {}
    for role in ROLES:
        for record in part(frozen, role):
            s = sample_from(record)
            samples[s.image_id] = s
            # Deliberately omit the original OCR suggestions. Only the submitted draft is issued.
            entries[s.image_id] = (media_path(frozen / role, s), [], 0.0)
    if (
        mapping["version"] != version
        or set(samples) != set(mapping["tasks"])
        or len(samples) != sum(split["counts"][role] for role in ROLES)
        or set(mapping["projects"]) != set(ROLES)
        or len(set(mapping["projects"].values())) != len(ROLES)
    ):
        raise ValueError("已导入的项目与冻结名单不一致")
    jobs = {uid: (s, mapping["tasks"][uid]) for uid, s in samples.items()}
    plan = private / "plan.json"
    if not plan.is_file() and action != "issue":
        raise ValueError("本机没有本批分发记录")
    roster = (
        validate_reviews(json.loads(plan.read_text()), version, jobs) if plan.is_file() else None
    )
    if not (root / "local-auth.json").is_file() or not (root / "local-instance").is_dir():
        raise ValueError("本机标注项目不完整")
    require_clean(root / "actions")
    auth = credentials(root)
    clients = {
        role: Studio(f"http://127.0.0.1:{port}", auth["token"], pid)
        for role, pid in mapping["projects"].items()
    }
    server = nullcontext()
    if action not in ("status", "history") and available(port):
        server = local_studio(
            root / "local-instance", port, credentials=(auth["token"], auth["password"])
        )
    try:
        # Never change which jobs the running workstation serves. Restrict this session to
        # the frozen distribution plan and reject any conflicting work at import.
        with server:
            book = Book(root / "actions", version, clients, jobs, roster=roster)
            if book.roster and book.roster.get("purpose") != "review_only":
                raise ValueError("另有初标分工生效，请核对后继续")
            if action == "issue":
                current = collect_plan(book, entries)
                if roster and current != roster:
                    raise ValueError("已有新的复核状态，不能覆盖发包清单")
                for uid in sorted(jobs):
                    verify_live(book, uid)
                if not roster:
                    store_bytes(plan, json.dumps(current, sort_keys=True).encode())
                    book.roster = current
            yield book, entries, private
    finally:
        for client in clients.values():
            client.http.close()


def verify_packet(book, private, info):
    actor = info["actor"]
    key = member_key(private, actor)
    header = inspect_zip(info["archive"], key)
    if (
        header["actor"] != actor
        or header["mode"] != "review"
        or header["id"] != info["id"]
        or header["split"] != book.split
        or header.get("edit_review") is not True
        or sha(info["archive"]) != info["sha256"]
        or len(header["tasks"]) != info["count"]
    ):
        raise ValueError("复核包身份或版本不一致")
    ids = set()
    for t in header["tasks"]:
        uid = t["uid"]
        if not eligible(book, uid, actor) or uid in ids:
            raise ValueError("复核包有重复、越权或过期任务")
        s = book.jobs[uid][0]
        state = book.state(uid)
        original = decode(uid, json.loads(state["payload"]), s.width, s.height)
        # Match every field with the saved source, including the original pixel boxes.
        initial = json.loads(json.dumps([asdict(r) for r in original]))
        if (
            t["revision"] != state["revision"]
            or t["asset_sha256"] != s.sanitized_sha256
            or (t["width"], t["height"]) != (s.width, s.height)
            or initial != t["regions"]
        ):
            raise ValueError(f"{uid} 解密内容与已提交原稿不一致")
        ids.add(uid)
    return ids


def publish(book, entries, private, desk):
    before = book.counts()
    seen = set()
    packets = []
    for op in ACTORS:
        info = issue(book, entries, private, desk, op, "review")
        if not info:
            continue
        ids = verify_packet(book, private, info)
        if seen & ids:
            raise ValueError("两人分工重叠")
        seen.update(ids)
        export_key_file(private, op, desk)
        packets.append(
            dict(
                member=op,
                file=info["archive"].name,
                items=len(ids),
                bytes=info["size"],
                sha256=info["sha256"],
            )
        )
        print(
            f"成员 {op}　已核实 {len(ids)} 张原稿　{info['archive'].name}　{info['size'] / 2**20:.1f} MiB",
            flush=True,
        )
    if (
        seen != set(book.roster["open"])
        or book.counts() != before
        or len(seen) != before["submitted"]
    ):
        raise ValueError("任务分发不完整或状态已变动，请暂停发包")
    if len(packets) > 1 and member_key(private, "02") == member_key(private, "03"):
        raise ValueError("成员口令不能重复")
    manifest = dict(
        split=book.split,
        plan=book.roster["version"],
        before=before,
        packets=packets,
        editable=True,
        originals_verified=len(seen),
        overlap=0,
        already_approved_excluded=before["approved"],
    )
    atomic_json(private / "delivery.json", manifest)
    atomic_json(desk / "仅组长保留" / "分发清单.json", manifest)
    save_history(book, desk)
    return manifest


def save_history(book, desk):
    target = desk / "仅组长保留" / "复核修改记录.html"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(history_page(book), encoding="utf-8")
    tmp.replace(target)


def receive(book, private, desk, *, dry_run):
    # Require one unambiguous backup per person and check all selected files
    # before the first platform change. Never pick an arbitrary backup by filename.
    files = sorted(p for p in (desk / "回传放这里").iterdir() if p.suffix.lower() == ".nlreturn")
    if not files:
        raise ValueError("请先把组员发回的 .nlreturn 文件放到「回传放这里」")
    checked = []
    seen = set()
    for path in files:
        receipt = apply_file(book, private, path, True)
        op = receipt["actor"]
        if op in seen:
            raise ValueError(f"成员 {op} 有多份进度，请只留下其确认的最新版")
        seen.add(op)
        checked.append(receipt)
    # Pin a successful separate "check" as well as the preflight just performed
    # here. New members may deliver separately, but a checked file cannot change.
    proof = private / "checked-files.json"
    prior = json.loads(proof.read_text()) if proof.is_file() else {}
    hashes = {r["actor"]: r["file_sha256"] for r in checked}
    if dry_run:
        atomic_json(proof, {**prior, **hashes})
    else:
        if any(actor in prior and prior[actor] != digest for actor, digest in hashes.items()):
            raise ValueError("回传文件与上次核对时相比有变化，请重新运行 01 核对回传")
        if any(sha(p) != r["file_sha256"] for p, r in zip(files, checked)):
            raise ValueError("回传文件在核对后已变化，请重新核对")
        checked = [
            apply_file(book, private, path, False, expected_sha=r["file_sha256"])
            for path, r in zip(files, checked)
        ]
        save_history(book, desk)
    return checked


def status(book):
    c = book.counts()
    print(
        f"全部 {c['total']} 张　已通过 {c['approved']}　待复核 {c['submitted']}　退回 {c['returned']}　未标 {c['new']}"
    )
    for op in ACTORS:
        total = sum(book.roster["reviewers"][u] == op for u in book.roster["open"])
        print(f"成员 {op}　分发 {total} 张　当前待合并复核 {len(book.pending(op, 'review'))} 张")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("issue", "check", "import", "status", "history"))
    action = parser.parse_args().action
    if action == "issue":
        setup(DESK)
    with session(action) as (book, entries, private):
        if action == "issue":
            publish(book, entries, private, DESK)
        elif action in ("check", "import"):
            dry_run = action == "check"
            receipts = receive(book, private, DESK, dry_run=dry_run)
            for r in receipts:
                decisions = r["outcomes"]
                done = decisions["approved"] + decisions["returned"]
                print(
                    f"成员 {r['actor']}　文件包含 {done} / {decisions['assigned']} 张　通过 {decisions['approved']}　退回 {decisions['returned']}"
                )
                if done < decisions["assigned"]:
                    print("这份文件是部分进度，请核实成员是否已完成全部图片。")
                print(
                    "成员",
                    r["actor"],
                    "待合并" if dry_run else "已合并",
                    r["applied"],
                    "重复跳过",
                    r["already_applied"],
                )
            print(
                "核对完成，本次未写入任何复核结果。"
                if dry_run
                else "合并完成，请查看组长目录中的修改记录。"
            )
        elif action == "history":
            save_history(book, DESK)
        status(book)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        raise SystemExit(f"本次操作未完成，请保留原包与回传文件。{str(exc)[:155]}") from None
    except (TypeError, KeyError, AttributeError, IndexError):
        raise SystemExit("文件格式或版本不正确，请核实原始记录和组员回传文件。") from None
