"""Blind per-member packets. Never ship a reference label or a manual trial's model response."""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

from nutri.data.intake import store_bytes
from nutri.handoff.archive import inspect_packet, member_key, offline_page, write_packet
from nutri.handoff.workflow import regions_for
from nutri.studio.client import digest
from nutri.studio.timing import check_time, design
from scripts.assets import ROOT, sha


def study_page(*, legacy=False):
    web = ROOT / "web"
    # Reuse the offline CSP, cryptographic envelope and image editor.
    page = offline_page()
    shell = page[: page.index("<script>")]
    shell = shell.replace("</style>", (web / "study/style.css").read_text() + "</style>").replace(
        "离线分工", "标注计时"
    )
    source = (web / "review/app.js").read_text()
    before, rest = source.split("// BEGIN ONLINE TRANSPORT")
    _, after = rest.split("// END ONLINE TRANSPORT")
    base = (web / "offline/adapter.js").read_text()
    head = base[: base.index("  op=meta.actor;")].replace(
        '!["label","review"].includes(meta.mode)||!meta.tasks.length',
        'meta.mode!=="timing"||meta.tasks.length!==12',
    )
    head = head.replace('"nlm2-"', '"nlm3-study-"')
    login = base[
        base.index("function connectDesk()") : base.index("  const chooser=document.createElement")
    ]
    login = login.replace("打开你的专属任务包", "打开离线计时任务").replace(
        "NutriLoop / 离线协作", "NutriLoop / 人工计时"
    )
    script = (
        before
        + head
        + "  await setupStudy(meta);\n}\n"
        + login
        + "  installStudy();\n}\n"
        + (web / "study/app.js").read_text()
        + after
    )
    script = script.replace(
        "viewport();draw();\n    if(editReview)resumeReview();",
        "viewport();draw();\n    await prepareTrial();",
    )
    script = script.replace(
        "全部已通过，请通知负责人核验封存", "本批计时已完成，请点击「导出进度」交给组长。"
    )
    script = script.replace("当前编号没有可处理的任务，换人或切换工作类型后继续。", "本批已结束。")
    if "fetch(" in script or "await prepareTrial();" not in script or "/work/" in script:
        raise ValueError("离线计时页构建异常")
    # Preserve the exact already-delivered v1 bytes and their batch IDs. Only
    # newly issued batches also pause on focus loss in side-by-side windows.
    if not legacy:
        script = script.replace(
            'window.addEventListener("pagehide",pauseTrial);',
            'window.addEventListener("pagehide",pauseTrial);window.addEventListener("blur",pauseTrial);',
        )
    return shell + "<script>" + script + "</script></body></html>"


def inspect_study(file, key):
    with zipfile.ZipFile(file) as z:
        if sorted(z.namelist()) != ["README.txt", "START.html", "tasks.nlpack"] or z.testzip():
            raise ValueError("计时压缩包不完整")
        if z.read("START.html") not in (study_page().encode(), study_page(legacy=True).encode()):
            raise ValueError("计时程序版本不符")
        with z.open("tasks.nlpack") as source:
            header = inspect_packet(source, key)
    rows = header["tasks"]
    if (
        header["mode"] != "timing"
        or len(rows) != 12
        or sum(t["condition"] == "manual" for t in rows) != 6
        or any(t["regions"] for t in rows if t["condition"] == "manual")
    ):
        raise ValueError("计时分组错误")
    return header


def issue(rows, split, model, actor, private, desk):
    if actor not in ("02", "03"):
        raise ValueError("01 只负责独立参考")
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = member_key(private, actor)
    tasks = []
    for job in design(list(rows), 17)[actor]:
        sample = rows[job["uid"]]
        # No predictions for manual trials are sent, even inside encrypted metadata.
        tasks.append(
            dict(
                sample,
                condition=job["condition"],
                message="",
                regions=sample["regions"] if job["condition"] == "assisted" else [],
            )
        )
    payload = [{k: r[k] for k in ("uid", "condition", "regions", "asset_sha256")} for r in tasks]
    id = digest([split, model, actor, payload, digest(study_page())])[:24]
    target = desk / "待分发" / f"成员{actor}_独立计时_12张_{id[:8]}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    registry = private / (actor + ".json")
    if registry.exists():
        rec = json.loads(registry.read_text())
        legacy_id = digest([split, model, actor, payload, digest(study_page(legacy=True))])[:24]
        if rec["id"] == legacy_id:
            id = legacy_id
            target = desk / "待分发" / f"成员{actor}_独立计时_12张_{id[:8]}.zip"
        if rec["id"] != id or not target.exists() or sha(target) != rec["sha256"]:
            raise ValueError("已有不同的计时包，禁止覆盖")
        return target
    with tempfile.TemporaryDirectory(dir=private) as tmp:
        file = Path(tmp) / "tasks.nlpack"
        write_packet(file, id, actor, "timing", split, tasks, key)
        part = target.with_suffix(".partial")
        with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED) as z:
            z.writestr("START.html", study_page().encode())
            z.writestr(
                "README.txt",
                (
                    f"成员 {actor} · 12 张独立计时\n\n"
                    + (ROOT / "web/study/instructions.txt").read_text()
                ).encode("utf-8-sig"),
            )
            z.write(file, "tasks.nlpack")
        header = inspect_study(part, key)
        if (
            header["id"] != id
            or header["actor"] != actor
            or any(
                any(a[k] != b[k] for k in ("uid", "condition", "regions", "asset_sha256"))
                for a, b in zip(payload, header["tasks"])
            )
        ):
            raise ValueError("计时包与任务不符")
        part.replace(target)
        record = dict(header, model=model, sha256=sha(target), name=target.name)
        store_bytes(registry, json.dumps(record, ensure_ascii=False, sort_keys=True).encode())
    return target


def validate_response(header, reply):
    if header["mode"] != "timing" or any(
        header[k] != reply.get(k) for k in ("id", "mode", "actor", "split")
    ):
        raise ValueError("不是本批计时文件")
    items = reply.get("items")
    if not isinstance(items, list) or len(items) != len(header["tasks"]) or len(items) != 12:
        raise ValueError("请交回完成 12 张后的最终版本")
    for task, r in zip(header["tasks"], items):
        if (
            r["uid"] != task["uid"]
            or r.get("annotator") != header["actor"]
            or r.get("condition") != task["condition"]
            or r.get("revision") != 0
            or any(type(r.get(k)) is not int or r[k] < 0 for k in ("pauses", "restores"))
        ):
            raise ValueError("计时任务或操作者不一致")
        check_time(r)
        rows = regions_for(task["uid"], r["regions"])
        if len({x.region_id for x in rows}) != len(rows) or any(
            x.box[2] > task["width"] or x.box[3] > task["height"] for x in rows
        ):
            raise ValueError("计时框重复或越界")
    return items
