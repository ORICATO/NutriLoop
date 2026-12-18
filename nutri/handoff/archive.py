"""Create assignment-scoped, local-only handoff ZIPs with no raw photos or server tokens."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

from nutri.data.intake import safe_id, store_bytes
from nutri.handoff.crypto import HEADER_AAD, PACK, seal, secret_key, unseal
from nutri.studio.client import digest
from nutri.studio.codec import decode
from scripts.assets import ROOT, sha


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _photo_tag(batch, uid):
    return ("NutriLoop/M2/photo-v2/" + batch + "/" + safe_id(uid)).encode()


def write_packet(path, batch_id, actor, mode, split, tasks, key, *, edit_review=False):
    """Encrypt the index and each page separately so the browser only opens one image at a time."""
    offset = 0
    metadata = []
    roster = {}
    for task in tasks:
        uid = safe_id(task["uid"])
        if uid in roster or sha(task["path"]) != task["asset_sha256"]:
            raise ValueError("任务重复或媒体摘要不符")
        roster[uid] = task["revision"]
        length = Path(task["path"]).stat().st_size + 28
        # Explicit allowlist. In particular do not carry the validation/test role,
        # project ID, original OCR dump, service credentials or other people's work.
        entry = {
            k: task[k]
            for k in ("uid", "revision", "width", "height", "regions", "message", "asset_sha256")
        }
        if mode == "timing":
            if task.get("condition") not in ("manual", "assisted") or (
                task["condition"] == "manual" and task["regions"]
            ):
                raise ValueError("手工计时图不得带预填内容")
            entry["condition"] = task["condition"]
        metadata.append(dict(entry, offset=offset, length=length))
        offset += length
    header = dict(
        id=batch_id, actor=actor, mode=mode, split=split, tasks=metadata, edit_review=edit_review
    )
    data = seal(key, _json(header), HEADER_AAD)
    with path.open("xb") as f:
        f.write(PACK + struct.pack("<I", len(data)) + data)
        for t in tasks:
            f.write(seal(key, t["path"].read_bytes(), _photo_tag(batch_id, t["uid"])))
    return dict(
        id=batch_id, actor=actor, mode=mode, split=split, jobs=roster, edit_review=edit_review
    )


def inspect_packet(source, key):
    """Independently verify every ciphertext, digest and task boundary without displaying data."""
    if isinstance(source, Path):
        with source.open("rb") as stream:
            return inspect_packet(stream, key)
    if source.read(6) != PACK:
        raise ValueError("未知任务包")
    n = struct.unpack("<I", source.read(4))[0]
    if n > 8 * 1024 * 1024:
        raise ValueError("任务头过大")
    header = json.loads(unseal(key, source.read(n), HEADER_AAD))
    offset = 0
    seen = set()
    for t in header["tasks"]:
        if t["offset"] != offset or t["uid"] in seen or t["length"] > 150 * 1024 * 1024:
            raise ValueError("损坏的任务目录")
        seen.add(t["uid"])
        raw = unseal(key, source.read(t["length"]), _photo_tag(header["id"], t["uid"]))
        if hashlib.sha256(raw).hexdigest() != t["asset_sha256"]:
            raise ValueError("脱敏图片摘要不符")
        offset += t["length"]
    if source.read(1):
        raise ValueError("任务包尾部含未登记数据")
    return header


def offline_page():
    """Compile the same editor with a file-only transport, no remote requests."""
    ui = ROOT / "web/review"
    template = (ui / "index.html").read_text()
    script = (ui / "app.js").read_text()
    first, rest = script.split("// BEGIN ONLINE TRANSPORT")
    _, last = rest.split("// END ONLINE TRANSPORT")
    source = (ROOT / "web/offline/adapter.js").read_text()
    content = first + source + last
    css = (ui / "style.css").read_text() + (ROOT / "web/offline/offline.css").read_text()
    csp = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src blob: data:; connect-src 'none'; form-action 'none'; base-uri 'none'; object-src 'none'"
    page = template.replace(
        '<link rel="stylesheet" href="/style.css">', "<style>" + css + "</style>"
    )
    page = page.replace(
        '<meta charset="utf-8">',
        '<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="' + csp + '">',
    )
    page = page.replace('<script src="/app.js"></script>', "<script>" + content + "</script>")
    page = page.replace(
        "Label Studio 公开接口 · 本机保存", "离线副本 · 需要导出后发给组长"
    ).replace("标注与复核</title>", "离线分工</title>")
    page = page.replace(
        "全部已通过，请通知负责人核验封存",
        "本批已保存完毕。请点右上角「导出进度」，将 .nlreturn 文件发给组长。",
    )
    page = page.replace(" 已提交，等待另一成员复核", " 已保存到离线进度，记得导出").replace(
        "已退回原标注者", "退回意见已保存，记得导出"
    )
    page = page.replace(
        "提交后由不同成员逐张复核。", "保存后点右上角「导出进度」，只将 .nlreturn 发给组长。"
    )
    page = page.replace("未提交的编辑在换人或刷新后不会保留", "当前未保存的编辑在刷新后不会保留")
    page = page.replace(
        "当前编号没有可处理的任务，换人或切换工作类型后继续。", "当前没有待办任务。"
    )
    page = page.replace(
        "加载失败，请切换成员或刷新重试", "加载失败，请确认口令及原始任务包是否完整"
    )
    if any(
        fragment in page
        for fragment in ("fetch(", "/work/counts", ' src="/', "127.0.0.1", "<script src=")
    ):
        raise ValueError("离线页面依赖网络或外部脚本")
    return page


def inspect_zip(path, key):
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != ["README.txt", "START.html", "tasks.nlpack"] or z.testzip():
            raise ValueError("离线包目录不完整")
        if z.read("START.html") != offline_page().encode():
            raise ValueError("编辑器校验失败")
        with z.open("tasks.nlpack") as stream:
            return inspect_packet(stream, key)


def member_key(private, actor):
    if actor not in {"02", "03"}:
        raise ValueError("只发放给另两名成员")
    path = private / f"{actor}.key"
    if not path.exists():
        store_bytes(path, secret_key().encode())
    if path.stat().st_mode & 0o077:
        raise ValueError("口令文件权限过宽")
    return path.read_text().strip()


def issue(book, entries, private, output, actor, mode):
    """Version and verify every issued packet, and make re-running the same action idempotent."""
    if not book.roster or actor not in {"02", "03"} or mode not in {"label", "review"}:
        raise ValueError("不允许下发该编号或用途")
    edit_review = book.roster.get("purpose") == "review_only"
    if edit_review and mode != "review":
        raise ValueError("此分工只能发复核包")
    ids = book.pending(actor, mode)
    if not ids:
        return None
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = member_key(private, actor)
    tasks = []
    for uid in ids:
        s, _ = book.jobs[uid]
        path, regions, _ = entries[uid]
        row = book.state(uid)
        if not book._allowed(row, actor, mode):
            raise ValueError("任务状态已改变，请重查")
        if row["state"] != "new":
            regions = decode(uid, json.loads(row["payload"]), s.width, s.height)
        tasks.append(
            dict(
                uid=uid,
                revision=row["revision"],
                message=row["message"],
                width=s.width,
                height=s.height,
                path=path,
                asset_sha256=s.sanitized_sha256,
                regions=[asdict(r) for r in regions],
            )
        )
    batch_id = digest(
        [
            book.roster["version"],
            actor,
            mode,
            [(t["uid"], t["revision"]) for t in tasks],
            hashlib.sha256(offline_page().encode()).hexdigest(),
        ]
    )[:24]
    kind = "初标" if mode == "label" else "复核"
    directory = output / "待分发"
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / f"成员{actor}_{kind}_{len(tasks)}张_{batch_id[:8]}.zip"
    registry = private / "batches" / (batch_id + ".json")
    if target.is_file() and registry.is_file():
        batch = json.loads(registry.read_text())
        if batch["archive_sha256"] != sha(target):
            raise ValueError("已生成的分工包被修改")
    else:
        text = (
            ROOT
            / (
                "web/offline/review-instructions.txt"
                if edit_review
                else "web/offline/instructions.txt"
            )
        ).read_text()
        with tempfile.TemporaryDirectory(dir=private) as temp:
            payload = Path(temp) / "tasks.nlpack"
            batch = write_packet(
                payload, batch_id, actor, mode, book.split, tasks, key, edit_review=edit_review
            )
            staging = target.with_suffix(".partial")
            with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_STORED) as z:
                z.writestr("START.html", offline_page().encode("utf-8"))
                z.writestr(
                    "README.txt",
                    (f"成员 {actor} · {kind} · {len(tasks)} 张\n\n" + text).encode("utf-8-sig"),
                )
                z.write(payload, "tasks.nlpack")
            verified = inspect_zip(staging, key)
            if set(ids) != {t["uid"] for t in verified["tasks"]}:
                raise ValueError("解密后的任务不一致")
            batch.update(
                archive_sha256=sha(staging), file=target.name, roster=book.roster["version"]
            )
            if registry.exists() and not target.exists():
                # Re-issue on loss is explicit. Never overwrite an earlier signed batch.
                raise ValueError("历史包缺失，请从备份取回原包或重新生成修订批次")
            store_bytes(registry, _json(batch))
            staging.replace(target)
    return dict(
        archive=target,
        id=batch_id,
        actor=actor,
        mode=mode,
        count=len(tasks),
        sha256=batch["archive_sha256"],
        size=target.stat().st_size,
    )
