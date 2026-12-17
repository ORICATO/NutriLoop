"""M2 user-facing progress and acceptance gate. Never print reference answers."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from nutri.data.freeze import check_frozen, part, partition_summary
from nutri.data.snapshot import verify_snapshot
from nutri.screen.queue import live_queue
from nutri.studio.client import digest
from nutri.studio.codec import decode
from nutri.studio.seal import verify_reference
from nutri.train.supervise import atomic_json
from nutri.train.window import SHANGHAI
from scripts.assets import HOME, ROOT, sha


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stage(eligible, target, frozen, approved, sealed, expected=70):
    if not 0 <= approved <= expected or (frozen and eligible < target) or (not frozen and approved):
        raise ValueError("人数、配额与冻结状态不一致")
    if sealed:
        require(frozen and approved == expected, "未完成人工复核，不得确认封存")
        return "verified"
    if not frozen:
        return "screening" if eligible < target else "awaiting_freeze"
    return "labeling" if approved < expected else "awaiting_seal"


def check_roundtrip(folder):
    receipt = json.loads((folder / "roundtrip.json").read_text())
    folder = Path(folder)
    item = folder / "example"
    manifest = json.loads((item / "manifest.json").read_text())
    require(
        receipt["method"] == "scripted_public_api"
        and not receipt["human_reviewed"]
        and not receipt["training_eligible"]
        and not manifest["training_eligible"],
        "开发样例越界",
    )
    require(
        receipt["protocol"] in {"linked", "public_prediction_api"}
        and receipt["backend_requests"]["predict"] > 0,
        "缺少真实预测服务请求",
    )
    require(
        receipt["platform_error_px"] <= 1
        and receipt["yolo_error_px"] <= 1
        and receipt["annotation_before_sha256"] != receipt["annotation_after_sha256"],
        "未实际完成平台修订",
    )
    require(
        manifest["version"]
        == receipt["diagnostic_version"]
        == digest({k: v for k, v in manifest.items() if k != "version"}),
        "版本摘要不匹配",
    )
    require(
        sha(folder / "platform-results.json") == receipt["platform_results_sha256"],
        "平台证据不一致",
    )
    for f in ("rec_train.txt", "annotations.jsonl", "fields.jsonl", "labels/A4242.txt"):
        require(sha(item / f) == manifest["files"][f], "原始记录和快照不一致")
    stats = manifest["stats"]
    require(
        stats == receipt["stats"] and (stats["boxes"], stats["readable_texts"]) == (17, 16),
        "示例统计错误",
    )
    saved = json.loads((item / "annotations.jsonl").read_text())
    sample = saved["sample"]
    response = json.loads((folder / "platform-results.json").read_text())
    rows = decode(sample["image_id"], response["after"], sample["width"], sample["height"])
    texts = {r.region_id: r.text for r in rows if r.kind != "table"}
    actual = {
        s.split("\t")[0].split("--")[1].removesuffix(".png"): s.split("\t")[1]
        for s in (item / "rec_train.txt").read_text().splitlines()
    }
    require(
        len(texts) == 16
        and texts == actual
        and len((item / "fields.jsonl").read_text().splitlines()) == 5,
        "OCR 或字段不一致",
    )
    return dict(
        boxes=17,
        readable_texts=16,
        example=sample["image_id"],
        method=receipt["method"],
        platform_error_px=receipt["platform_error_px"],
        yolo_error_px=receipt["yolo_error_px"],
        corrections=len(receipt["corrections"]),
        diagnostic_version=manifest["version"],
    )


def check_roles(home, version, counts):
    path = home / "audit/m2/reference-receipt.json"
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    require(
        r.get("independent_review")
        and r.get("training_eligible") is False
        and r.get("split") == version,
        "无效封存回执",
    )
    projects = set()
    for role, base in (("validation", "data/validation"), ("test", "evaluation/locked")):
        actual = verify_reference(home / base / version)
        require(
            actual["split"] == version
            and actual["role"] == role
            and actual["count"] == counts[role]
            and actual["fields"] == 5 * actual["count"]
            and all(actual[k] == v for k, v in r["roles"][role].items()),
            "封存分区或清单不一致",
        )
        projects.add(actual["project_id"])
    require(len(projects) == 2, "保留区混用项目")
    return True


def progress(home=HOME):
    sample = check_roundtrip(ROOT / "evidence/m2")
    q = live_queue(home)
    sealed = False
    projects = 0
    role_counts = dict(total=70, new=70, submitted=0, returned=0, approved=0)
    frozen = check_frozen(q.path.parent / "frozen", verify_files=False) if q.frozen() else None
    screen = partition_summary(q, frozen["profile"] if frozen else "public240")
    local = home / "audit/development" / sample["diagnostic_version"]
    if local.is_dir():
        verify_snapshot(local)
    if frozen:
        split = frozen["version"]
        root = q.path.parent / "labeling" / split
        mapping = root / "task-map.json"
        if mapping.exists():
            info = json.loads(mapping.read_text())
            ids = {
                r["image_id"]
                for role in ("validation", "test")
                for r in part(q.path.parent / "frozen", role)
            }
            projects = len(set(info["projects"].values()))
            require(
                set(info["tasks"]) == ids and projects == 2 and info["version"] == split,
                "平台映射与实际分区不一致",
            )
            # This belongs to our workbench. The external Label Studio database is never opened.
            path = root / "actions/workflow.db"
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
                rows = list(db.execute("SELECT uid,state,operator,reviewer FROM latest"))
                require(
                    db.execute("SELECT version FROM metadata WHERE id=1").fetchone()[0] == split,
                    "复核版本不一致",
                )
            for uid, status, operator, reviewer in rows:
                require(
                    uid in ids and status in {"approved", "submitted", "returned"}, "工作台任务异常"
                )
                if status == "approved":
                    require(operator and reviewer and operator != reviewer, "复核人独立性异常")
                role_counts[status] += 1
                role_counts["new"] -= 1
        sealed = check_roles(home, split, frozen["counts"])
    result = stage(
        screen["eligible"], screen["target"], bool(frozen), role_counts["approved"], sealed
    )
    return dict(
        stage="M2",
        state=result,
        completed=result == "verified",
        when=datetime.now(SHANGHAI).isoformat(),
        roundtrip=sample,
        screen=screen,
        assignments=frozen,
        projects=projects,
        human=role_counts,
        sealed=sealed,
        next="M3" if result == "verified" else "M2",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    state = progress()
    atomic_json(HOME / "audit/m2/milestone.json", state)
    print(json.dumps(state, ensure_ascii=False, indent=2))
    if args.require_complete and not state["completed"]:
        raise SystemExit("仍有真实人工流程待完成")


if __name__ == "__main__":
    main()
