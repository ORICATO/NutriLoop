"""Replay a real, isolated Label Studio API edit. This does not certify training truth."""

from __future__ import annotations

import json
import secrets
import tempfile
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import requests

from nutri.data.intake import ingest, media_path
from nutri.data.off import DATA, checked_bytes, key_path, ocr_response
from nutri.data.snapshot import Reviewed, build_diagnostic, verify_snapshot
from nutri.fields.types import REGION_KINDS, Region
from nutri.studio.backend import make_backend, serve
from nutri.studio.client import annotation_hash
from nutri.studio.codec import decode, encode, link_rows
from nutri.studio.server import local_studio
from nutri.train.supervise import atomic_json
from nutri.train.window import SHANGHAI
from scripts.assets import HOME, ROOT, sha

VERSION = "m2-off-ocr-fixed-boxes-v1"
DEV_UID = "A4242"


def suggestions(row):
    """Align the provider's raw OCR tokens with the 16 previously visible A16 boxes."""
    if (
        row["uid"] != DEV_UID
        or row["preview"] != "A16"
        or not row["audit_viewed"]
        or row["quarantined"]
    ):
        raise ValueError("该开发示例不能使用未查看或隔离冲突的图片")
    notes = next(
        t
        for t in json.loads((ROOT / "configs/dev_cells.json").read_text())["examples"]
        if t["uid"] == DEV_UID
    )
    response = ocr_response(checked_bytes(key_path(DATA, row["ocr_key"]), row["ocr_sha256"]))
    words = []
    for token in response["textAnnotations"][1:]:
        poly = token.get("boundingPoly", {}).get("vertices", [])
        if not poly:
            continue
        x, y = (sum(v.get(k, 0) for v in poly) / len(poly) for k in ("x", "y"))
        words.append((x, y, token["description"]))
    template = [Region(DEV_UID, "table", "table", (564, 705, 1037, 1060))]
    before = list(template)
    for i, (kind, label, box) in enumerate(notes["cells"]):
        name = "basis" if kind == "basis" else "cell" + str(i)
        item = Region(DEV_UID, name, kind, tuple(box), label)
        template.append(item)
        a, b, c, d = box
        found = "".join(word for x, y, word in words if a <= x < c and b <= y < d)
        before.append(replace(item, text=found, readability="readable" if found else "unreadable"))
    # Presence of aligned words is a coverage indicator, not a calibrated model probability.
    score = sum(bool(r.text) for r in before[1:]) / len(notes["cells"])
    return link_rows(before), link_rows(template), score


def compare_expected(expected, actual):
    if len(actual) != len(expected) or {t.region_id for t in actual} != {
        t.region_id for t in expected
    }:
        raise ValueError("导出数量或区域编号不一致")
    error = 0.0
    for r in actual:
        original = next(item for item in expected if item.region_id == r.region_id)
        if replace(r, box=original.box) != original:
            raise ValueError("类别、关联或文字在导出时变化")
        error = max(error, max(abs(a - b) for a, b in zip(r.box, original.box)))
    if error > 1:
        raise ValueError("平台还原偏差超过一个像素")
    return error


def replay():
    out = HOME / "audit/m2"
    out.mkdir(exist_ok=True, parents=True, mode=0o700)
    row = next(
        t for t in json.loads((HOME / "audit/inventory.json").read_text()) if t["uid"] == DEV_UID
    )
    before, notes, score = suggestions(row)
    src = key_path(DATA, row["ocr_key"].replace(".json.gz", ".jpg"))
    sample = ingest(
        src,
        dict(row, image_id=DEV_UID, usage="development", handoff="local"),
        [(0, 540, 545, 1560), (550, 1070, 1080, 1520)],
        home=HOME,
    )
    file = media_path(HOME, sample)
    app = make_backend(
        {DEV_UID: (file, before, score)}, version=VERSION, secret=secrets.token_bytes(32)
    )
    url = "http://127.0.0.1:8813"
    mode = "linked"
    link_error = None
    (HOME / "m2/tmp").mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=HOME / "m2/tmp") as tmp,
        serve(app, 8813),
        local_studio(Path(tmp), connect_local_ml=True) as client,
    ):
        project = client.create_project("NutriLoop M2 • A16 development")
        http = requests.Session()
        http.trust_env = False
        data = {"image_id": DEV_UID, "image": app.state.media_url(DEV_UID), "scope": "development"}
        if http.get(data["image"], timeout=5).content != file.read_bytes():
            raise ValueError("媒体内容不符")
        (task_id,) = client.import_tasks([{"data": data}])
        # Ask the public server to call the real local protocol. Older CE builds
        # can alternatively accept an explicit prediction created through /api/predictions.
        try:
            ml = client.call(
                "POST", "/api/ml/", json={"url": url, "project": project, "title": VERSION}
            )
            client.call("POST", f"/api/ml/{ml['id']}/predict", json={})
        except (RuntimeError, ValueError) as exc:
            link_error = str(exc)[:120]
        # A local-registration error can coexist with a persisted connector. Verify
        # it through the public read API, without relaxing general URL protections.
        registry = client.call("GET", "/api/ml/", params={"project": project})
        connections = [
            {"id": r["id"], "state": r["state"], "model_version": r["model_version"]}
            for r in registry
            if r["project"] == project and r["url"].rstrip("/") == url
        ]
        task = client.task(task_id)
        for _ in range(10):
            if task.get("predictions") or link_error:
                break
            time.sleep(0.25)
            task = client.task(task_id)
        if not task.get("predictions"):
            mode = "public_prediction_api"
            if http.get(url + "/health", timeout=8).json()["status"] != "UP":
                raise RuntimeError("health")
            http.post(url + "/setup", json={"project": project}, timeout=8).raise_for_status()
            pred = http.post(url + "/predict", json={"tasks": [{"data": data}]}, timeout=8).json()[
                "results"
            ][0]
            client.call("POST", "/api/predictions/", json={"task": task_id, **pred})
            task = client.task(task_id)
        prediction = task["predictions"][0]
        if mode == "linked" and (
            not any(r["state"] == "CO" and r["model_version"] == VERSION for r in connections)
            or app.state.requests["predict"] < 1
        ):
            raise RuntimeError("缺少直连的实际预测请求或模型版本回执")
        if prediction["model_version"] != VERSION or task.get("annotations"):
            raise ValueError("预标注与正式结果未分离")
        compare_expected(before, decode(DEV_UID, prediction["result"], sample.width, sample.height))
        annotation = client.submit(task_id, prediction["result"])
        initial = annotation_hash(annotation)
        updated = client.revise(annotation["id"], encode(notes, sample.width, sample.height))
        (returned,) = client.export_tasks(project)
        if returned["id"] != task_id:
            raise ValueError("导出不属于本任务")
        (actual,) = returned["annotations"]
        if (
            actual["was_cancelled"]
            or annotation_hash(actual) != annotation_hash(updated)
            or initial == annotation_hash(actual)
        ):
            raise ValueError("平台修订未生效")
        restored = decode(DEV_UID, actual["result"], sample.width, sample.height)
        delta = compare_expected(notes, restored)
        if client.export_reviewed(project):
            raise RuntimeError("开发标注不能被算作人工结果")
        # Only sanitized results and identifiers are saved. The signed media URL and tokens stay private.
        atomic_json(
            out / "platform-results.json",
            {
                "task": task_id,
                "project": project,
                "prediction": prediction["result"],
                "before": annotation["result"],
                "after": actual["result"],
            },
        )
    snap = build_diagnostic([Reviewed(sample, tuple(restored), None)])
    manifest = verify_snapshot(snap.root)
    corrections = [
        dict(region=n.region_id, kind=n.kind, before=b.text, after=n.text)
        for b, n in zip(before, notes)
        if b.text != n.text
    ]
    ocr = (snap.root / "rec_train.txt").read_text().splitlines()
    labels = (snap.root / f"labels/{DEV_UID}.txt").read_text().splitlines()
    by_id = {s.split("\t")[0].split("--")[1].removesuffix(".png"): s.split("\t")[1] for s in ocr}
    if by_id != {r.region_id: r.text for r in notes if r.kind != "table"}:
        raise ValueError("OCR 裁剪不一致")
    yolo_error = 0.0
    for line, r in zip(labels, sorted(notes, key=lambda i: i.region_id), strict=True):
        idx, x, y, w, h = map(float, line.split())
        coords = (
            (x - w / 2) * sample.width,
            (y - h / 2) * sample.height,
            (x + w / 2) * sample.width,
            (y + h / 2) * sample.height,
        )
        if int(idx) != REGION_KINDS.index(r.kind):
            raise ValueError("类别编号错误")
        yolo_error = max(yolo_error, max(abs(c - b) for c, b in zip(coords, r.box)))
    if (
        yolo_error > 1
        or not corrections
        or manifest["training_eligible"]
        or len(labels) != 17
        or len(ocr) != 16
    ):
        raise ValueError("格式验证失败")
    report = dict(
        stage="M2",
        when=datetime.now(SHANGHAI).isoformat(),
        sample=DEV_UID,
        method="scripted_public_api",
        human_reviewed=False,
        training_eligible=False,
        project_id=project,
        task_id=task_id,
        prediction_id=prediction["id"],
        annotation_id=actual["id"],
        protocol=mode,
        connection_detail=link_error,
        registered_backends=connections,
        backend_requests=app.state.requests,
        version=VERSION,
        score_kind="aligned_word_coverage",
        score=score,
        annotation_before_sha256=initial,
        annotation_after_sha256=annotation_hash(actual),
        corrections=corrections,
        platform_error_px=delta,
        yolo_error_px=yolo_error,
        exact_text_matches=len(ocr),
        fields=len((snap.root / "fields.jsonl").read_text().splitlines()),
        stats=snap.stats,
        raw_sha256=sample.sha256,
        sanitized_sha256=sample.sanitized_sha256,
        diagnostic_version=snap.version,
        platform_results_sha256=sha(out / "platform-results.json"),
    )
    atomic_json(out / "roundtrip.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    replay()
