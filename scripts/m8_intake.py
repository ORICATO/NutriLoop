"""Freeze approved phone photos by hash. No OCR, user filenames or test-dataset access."""

from __future__ import annotations

import hashlib
import io
import os
import re
from collections import Counter

from nutri.data.intake import store_bytes
from nutri.data.inventory import describe
from nutri.experiment.rounds import freeze_json, read
from nutri.service.iteration import Protection
from nutri.service.phone import clean_upload
from nutri.studio.client import digest
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require

SCOPE = HOME / "m8/private"
INTAKE = SCOPE / "intake"
PLAN = ROOT / "configs/m8-intake.json"
SOURCE = ROOT.parent / "NutriLoop_补拍图片/原图放这里"


def check_plan(plan):
    rows = plan["records"]
    require(
        plan.get("schema") == 1
        and plan.get("source") == "team_photo"
        and plan.get("consent") == "local_project_and_course_delivery"
        and plan.get("set_before_inference") is True
        and len(rows) == 8
        and Counter(x["role"] for x in rows)
        == {"external_check": 4, "feedback_candidate": 3, "boundary": 1}
        and {x["id"] for x in rows} == {f"P{i:02d}" for i in range(1, 9)}
        and all(
            len({r[k] for r in rows}) == len(rows)
            and all(re.fullmatch("[a-f0-9]{64}", r[k]) for r in rows)
            for k in ("group", "sha256")
        ),
        "未核准的来源、角色或重复商品",
    )


def prepare(folder, root, plan, guard):
    check_plan(plan)
    require(
        folder.resolve() == folder.absolute() and root.resolve() == root.absolute(),
        "照片目录异常",
    )
    frozen = root / "manifest.json"
    if frozen.exists():
        require(read(frozen)["plan"] == digest(plan), "已固定的商品用途不能改写")
    sources = {}
    for f in folder.iterdir():
        if (
            f.is_file()
            and not f.is_symlink()
            and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ):
            sources[sha(f)] = f
    photos = []
    seen = set()
    for row in plan["records"]:
        f = sources.get(row["sha256"])
        require(
            f is not None and f.stat().st_size <= 24 * 1024**2,
            "补拍原件不匹配或超过上限 " + row["id"],
        )
        raw = f.read_bytes()
        info = describe(raw)
        require(info["sha256"] == row["sha256"], "读取时文件变化")
        guard.check(row["group"], info["sha256"], info["sha256"], info)
        ph = int(info["phash"], 16)
        require(
            all((ph ^ prior).bit_count() > 6 for prior in seen),
            "同批存在近重复，请先人工核实",
        )
        seen.add(ph)
        with clean_upload(raw) as im:
            stream = io.BytesIO()
            im.save(stream, format="PNG", compress_level=2)
            data = stream.getvalue()
            photos.append(
                dict(
                    row,
                    width=im.width,
                    height=im.height,
                    phash=info["phash"],
                    pixel_sha256=info["pixel_sha256"],
                    sanitized_sha256=hashlib.sha256(data).hexdigest(),
                )
            )
        store_bytes(root / "media" / (row["id"] + ".png"), data)
    body = dict(
        plan=digest(plan), records=photos, batch=plan["batch"], training_eligible=False
    )
    freeze_json(frozen, dict(body, version=digest(body)))
    return load_intake(root, plan)


def load_intake(root=INTAKE, plan=None):
    plan = read(PLAN) if plan is None else plan
    check_plan(plan)
    data = read(root / "manifest.json")
    require(
        data["version"] == digest({k: v for k, v in data.items() if k != "version"})
        and data["plan"] == digest(plan)
        and data["training_eligible"] is False
        and len(data["records"]) == len(plan["records"]),
        "补拍清单变化",
    )
    for row, registered in zip(data["records"], plan["records"], strict=True):
        require(all(row[k] == v for k, v in registered.items()), "补拍商品或用途变化")
        p = root / "media" / (row["id"] + ".png")
        require(
            p.resolve() == p.absolute()
            and p.is_file()
            and sha(p) == row["sanitized_sha256"],
            "补拍材料摘要不一致",
        )
    return data


def supplements(root=INTAKE, plan=None, guard=None):
    """Persist held-out fingerprints in the application's in-memory exclusion set.

    Only the 3 pre-registered live candidates and the separate boundary example
    will ever be offered to the interactive recognizer. Neither grants training rights.
    """
    data = load_intake(root, plan)
    gallery = {}
    for r in data["records"]:
        if r["role"] != "feedback_candidate":
            guard.products.add(r["group"])
            guard.digests.update(
                [r["sha256"], r["sanitized_sha256"], r["pixel_sha256"]]
            )
            guard.phashes.add(int(r["phash"], 16))
        if r["role"] == "external_check":
            continue
        gallery[r["id"]] = dict(
            r,
            path=root / "media" / (r["id"] + ".png"),
            source="live_unverified" if r["role"] == "feedback_candidate" else "demo",
        )
    return gallery


if __name__ == "__main__":
    os.umask(0o077)
    d = prepare(SOURCE, INTAKE, read(PLAN), Protection.frozen())
    print("M8", d["version"], dict(Counter(r["role"] for r in d["records"])))
