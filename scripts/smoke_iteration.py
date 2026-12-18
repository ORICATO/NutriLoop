"""Isolated API → real Label Studio → reviewed synthetic package → real GPU pair → validation.

Every decision is marked as synthetic. No operator or human duration is fabricated and
the live queue, frozen A/B datasets and actual deployment are never used as write targets.
"""

from __future__ import annotations

import io
import os
import uuid
from dataclasses import asdict, replace
from types import SimpleNamespace

import requests
from PIL import Image, ImageDraw, ImageFont

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.types import Region, Sample
from nutri.release.registry import native_catalog
from nutri.service.api import blocked_digests, make_app, media_app
from nutri.service.evolve import evolve
from nutri.service.inference import Engine
from nutri.service.iteration import Iterations, Protection
from nutri.service.queue import FeedbackQueue
from nutri.studio.backend import serve
from nutri.studio.client import digest
from nutri.studio.reference import now, truth
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, credentials
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha
from scripts.verify_m3 import curve_check

PORT = 8831
BASE = f"http://127.0.0.1:{PORT}"


def require(test, why):
    if not test:
        raise ValueError(why)


def fixture(index):
    """Build a deterministic fictional label. Text extents are generated as part of the layout."""
    if type(index) is not int or not 0 <= index < 4:
        raise ValueError("自检图序号越界")
    pic = Image.new("RGB", (1220, 900), "#ece9dd")
    d = ImageDraw.Draw(pic)
    d.rounded_rectangle((147, 25, 1082, 879), radius=55, fill="#b6b4a6")
    d.rounded_rectangle(
        (134, 17, 1070, 866), radius=48, fill=["#184c43", "#2c3d61", "#953c1c", "#963342"][index]
    )
    regular = "/mnt/c/Windows/Fonts/msyh.ttc"

    def font(s):
        return ImageFont.truetype(regular, s)

    d.text((223, 56), "谷物样本    /    包装识别自检", fill="#fbf6e4", font=font(34))
    d.text(
        (230, 792),
        "合成样例   ·   仅用于程序验证   ·   不计入真实反馈",
        fill="#fcf7e9",
        font=font(26),
    )
    d.rounded_rectangle((206, 136, 1000, 753), radius=23, fill="#fffdf6")
    d.text((494, 158), "营养成分表", font=font(42), fill="#192925")
    d.rectangle((237, 234, 974, 726), outline="#243b37", width=3)
    d.line((239, 310, 974, 310), fill="#243b37", width=3)
    d.text((259, 253), "项目", font=font(32), fill="#253932")
    d.text((813, 253), "NRV%", font=font(32), fill="#253932")
    regions = [Region("synthetic", "table", "table", (224, 149, 983, 735))]

    def put(name, kind, text, x, y, s, row=None):
        f = font(s)
        a, b, c, g = d.textbbox((x, y), text, font=f)
        d.text((x, y), text, font=f, fill="#182723")
        regions.append(
            Region(
                "synthetic",
                name,
                kind,
                (a - 3, b - 3, c + 3, g + 3),
                text,
                row_id=row,
                basis_id="basis" if row else None,
            )
        )

    put("basis", "basis", "每100克", 558, 251, 33)
    names = ["能量", "蛋白质", "脂肪", "碳水化合物", "钠"]
    amounts = ["1623千焦", "11.2克", "2.7克", "78.5克", "238毫克"]
    refs = ["19%", "19%", "5%", "26%", "12%"]
    for i, (name, value, pct) in enumerate(zip(names, amounts, refs), 1):
        y = 323 + (i - 1) * 81
        row = f"r{i}"
        diff = [15, 24, -16, 31][index]
        put(f"n{i}", "name", name, 256, y, 32, row)
        put(f"a{i}", "amount", value, 560, y + diff, 31 - index, row)
        put(f"p{i}", "reference_pct", pct, 830, y - diff // 2, 29, row)
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    return buf.getvalue(), regions


class FixtureQueue(FeedbackQueue):
    upload_source = "synthetic_fixture"
    review_actor = "fixture-review"


class FixtureRecognizer:
    def __init__(self, selected):
        self.model_id = selected["parent"]
        self.deployment_id = "isolated-" + self.model_id[:12]
        self.registry = SimpleNamespace(
            home=HOME, limits=selected["limits"], get=lambda key: selected["native"][key]
        )
        self.device = "gpu"

    def state(self):
        return dict(id=self.deployment_id, model=self.model_id, device="gpu", mode="native")

    def __call__(self, path, uid):
        with Engine(self.model_id, home=self.registry.home) as runner:
            prediction = runner.recognize(path, uid)
            return dict(
                prediction,
                deployment_id=self.deployment_id,
                dataset=runner.card["dataset"],
                weights={k: v["sha256"] for k, v in runner.card["weights"].items()},
            )

    def idle(self, seconds):
        pass


def official_digest(home=HOME):
    """Every model and training snapshot must remain byte-identical, as must the live pointer."""
    catalog = read(home / "audit/m4/model-cards.json")
    snapshots = {c["dataset"] for c in catalog}
    evidence = {
        str(p.relative_to(home)): sha(p) for p in (home / "audit/m4").glob("R?/ledger.json")
    }
    for row in catalog:
        card = read_card(row["model"], home)
        for k, w in card["weights"].items():
            evidence[card["id"] + k] = w["sha256"]
    for version in snapshots:
        m = verify_snapshot(home / "data/versions" / version)
        evidence[version] = m["version"]
    return dict(
        models=len(catalog),
        versions=len(snapshots),
        digest=digest(evidence),
        deployment=sha(home / "m5/private/release/deployments.json"),
    )


def mismatch(snapshot, regions):
    """Report an observed error only. A correct fixture may not be relabelled for the demo."""
    from nutri.experiment.evaluate import classify
    from nutri.fields.parse import parse

    uid = snapshot["image_sha256"]
    sample = Sample(
        uid,
        uid,
        "fixture",
        "v1",
        "local",
        "zh",
        "package",
        "local",
        uid,
        uid,
        snapshot["width"],
        snapshot["height"],
        "feedback",
    )
    target = truth(sample, [replace(r, image_id=uid) for r in regions])
    viewed = [Region(**r) for r in snapshot["regions"]]
    fields = {r.nutrient: r for r in parse(viewed)}
    for ref in target:
        value = fields[ref.nutrient]
        err = classify(ref, value, any(r.kind == "table" for r in viewed))
        if err == "correct" and (
            value.reference_status != "ok" or value.nrv_percent != ref.nrv_percent
        ):
            err = "reference"
        if err != "correct":
            kind = {
                "table_missing": "missing_table",
                "basis": "basis",
                "unit": "unit",
                "name_missing": "missing",
                "amount_or_row": "row",
                "decimal_scale": "decimal",
            }.get(err, "text")
            return dict(field=ref.nutrient, error=err, error_type=kind)
    return None


def call(client, route, body=None, *, files=None):
    opts = {"files": files} if files else ({} if body is None else {"json": body})
    r = client.request("POST" if opts else "GET", BASE + "/api/" + route, timeout=3600, **opts)
    if r.status_code != 200:
        raise RuntimeError(f"自检 {route} HTTP {r.status_code} {r.text[:280]}")
    return r.json()


def route_fixture(cli, home, root, q):
    # Save the exact event *before* the first POST. A response can be lost after
    # Label Studio or the outbox has accepted the write. Retries must reuse it.
    intent_path = root / "report-intent.json"
    if intent_path.exists():
        intent = read(intent_path)
        index = intent["trial"]
        raw, regions = fixture(index)
        snap = q.prediction(intent["request"])
        error = mismatch(snap, regions)
        require(
            digest(snap) == intent["prediction_digest"]
            and error
            and error == intent["observed"]
            and snap["image_sha256"] == intent["sample"]
            and q.client.project_id == intent["project"],
            "原预测、自检项目或错误证据改变",
        )
    else:
        normal = call(cli, "iterations")
        require(
            normal["settings"] == dict(auto_queue=False, auto_publish=False, threshold=10)
            and not normal["jobs"],
            "默认策略或隔离队列不正确",
        )
        for index in range(4):
            raw, regions = fixture(index)
            snap = call(cli, "recognize", files={"file": ("fixture.png", raw, "image/png")})
            error = mismatch(snap, regions)
            if error:
                break
        require(error, "自检图全部识别正确，未创建虚假错误任务")
        intent = dict(
            trial=index,
            project=q.client.project_id,
            request=snap["request_id"],
            sample=snap["image_sha256"],
            observed=error,
            prediction_digest=digest(snap),
            event=uuid.uuid4().hex,
            defaults=normal["settings"],
        )
        freeze_json(intent_path, intent)
    uid = snap["image_sha256"]
    require(
        snap["source"] == "synthetic_fixture" and not snap["training_eligible"], "自检样图来源不符"
    )
    print("observed", error, "index", index, flush=True)
    payload = dict(
        request_id=snap["request_id"],
        event_id=intent["event"],
        correct=False,
        error_type=error["error_type"],
        correction="合成自检：按布局生成器给出的原文重新核对",
    )
    ticket = call(cli, "feedback", payload)
    require(ticket["state"] in {"submitted", "reviewed"} and ticket["task_id"], "未回流到隔离项目")
    duplicate = call(cli, "feedback", payload)
    require(
        duplicate["duplicate"]
        and duplicate["task_id"] == ticket["task_id"]
        and duplicate["reports"] == 1,
        "重复上报未合单",
    )
    if ticket["state"] == "submitted":
        client_data = call(
            cli, "review/" + uid + "/next", dict(operator="fixture-review", mode="review")
        )
        body = dict(
            uid=uid,
            revision=client_data["task"]["revision"],
            operator="fixture-review",
            accept=True,
            confirmed=True,
            message="合成夹具按生成时布局回读，非成员复核",
            regions=[asdict(replace(r, image_id=uid)) for r in regions],
        )
        call(cli, "review/" + uid + "/review", body)
    current = call(cli, "queue/" + uid)["ticket"]
    require(current["state"] == "reviewed", "模拟复核失败")
    signed = call(
        cli,
        "iteration-reviews",
        dict(
            uid=uid,
            revision=current["revision"],
            confirmed=True,
            product="simulated-product-" + str(index),
        ),
    )
    # Demonstrate both the normal default 10 and a 1-product isolated queue. Neither can start the GPU.
    policy = dict(auto_queue=True, threshold=1, auto_publish=False)
    defaults = dict(auto_queue=False, auto_publish=False, threshold=10)
    options = call(cli, "iterations")["settings"]
    require(
        intent["defaults"] == defaults and options in (defaults, policy), "自检排队策略发生变化"
    )
    if options != policy:
        call(cli, "iterations/settings", policy)
    for _ in range(2):
        call(cli, "annotations/sync", {})
    queue = call(cli, "iterations")
    (job,) = queue["jobs"]
    same = call(cli, "iterations", dict(review_ids=[signed["review_id"]]))
    require(
        same == job and job["state"] == "queued" and job["gpu_started"] is False,
        "阈值触发了重复训练",
    )
    body = dict(
        scope="synthetic_fixture_only",
        source="synthetic_fixture",
        human_review_count=0,
        actor="fixture-review",
        reference="known_layout",
        trial=index,
        observed=error,
        event=payload["event_id"],
        prediction_digest=digest(snap),
        sample=uid,
        project=q.client.project_id,
        task=ticket["task_id"],
        annotation=signed["annotation"],
        result_sha=signed["result_sha"],
        review_id=signed["review_id"],
        review_revision=signed["revision"],
        job=job["id"],
        queued_at=job["created"],
        gpu_on_sync=job["gpu_started"],
        duplicate_deduplicated=True,
        jobs_after_two_syncs=len(queue["jobs"]),
        auto_publish=False,
    )
    freeze_json(root / "intake.json", body)
    print(
        "queued",
        job["id"],
        "synthetic, distinct tasks and jobs",
        ticket["task_id"],
        len(queue["jobs"]),
        flush=True,
    )
    return body


def verify_run(root, home=HOME):
    """Recheck the actual on-disk side branch, its two curves, metrics and no-write boundary."""
    intake = read(root / "intake.json")
    out = root / "steps/runs" / intake["job"]
    c = read_card(read(out / "trained.json")["model"], out)
    trained = read(out / "trained.json")
    contract = read(out / "contract.json")
    folder = out / "runs/m3" / c["binding"]
    val = read(folder / "validation/metrics.json")
    m = verify_snapshot(out / "data/versions" / c["dataset"])
    old = verify_snapshot(home / "data/versions" / c["parent_dataset"])
    require(
        set(m["ids"]) - set(old["ids"]) == {intake["sample"]}
        and len(m["ids"]) == len(old["ids"]) + 1,
        "子快照缺少唯一新增图或混入其他照片",
    )
    require(
        c["isolated"] is True
        and c["mode"] == "iteration"
        and c["job"] == intake["job"]
        and c["binding"] == digest(contract["identity"])
        and c["dataset"] == trained["dataset"]
        and m["parent"] == c["parent_dataset"]
        and m["stats"]["sources"] == dict(old["stats"]["sources"], **{"synthetic-only": 1})
        and val["scope"] == "validation"
        and val["model"] == c["id"]
        and val["images"] == 30
        and sha(folder / "validation/predictions.json") == val["outputs_sha256"],
        "自检证据不一致",
    )
    require(
        not any((out / k).exists() for k in ("data/test", "evaluation", "m2/private/frozen/test")),
        "隔离失效",
    )
    require(
        not (home / "registry/models" / c["id"]).exists()
        and not (home / "data/versions" / c["dataset"]).exists(),
        "自检样本或模型进入正式目录",
    )
    weights = {}
    for kind, steps in (("det", 540), ("rec", 120)):
        w = c["weights"][kind]
        curve = folder / kind / "curve.json"
        curve_check(read(curve), steps)
        require(
            w["profile"]["steps"] == steps
            and w["profile"]["changed_parameters"] > 0
            and w["profile"]["device"] == "gpu:0"
            and sha(curve) == w["trace_sha256"],
            "没有完成真实 GPU 微调",
        )
        weights[kind] = dict(
            steps=steps,
            changed_tensors=w["profile"]["changed_parameters"],
            weight_sha256=w["sha256"],
            curve_sha256=sha(curve),
        )
    return dict(
        **intake,
        when=now(),
        parent_model=c["parent_model"],
        parent_dataset=c["parent_dataset"],
        parent_images=len(old["ids"]),
        child_model=c["id"],
        child_dataset=c["dataset"],
        child_images=len(m["ids"]),
        weights=weights,
        training_code=c["source"]["commit"],
        training_config=digest(c["recipe"]),
        test_data_present=False,
        formal_models_modified=False,
        validation=val["version"],
        validation_images=30,
        field_f1=val["e2e"]["f1"],
        map50=val["map50"],
        text_accuracy=val["text"]["accuracy"],
        serious=val["serious_basis_or_unit"],
        validation_predictions=val["outputs_sha256"],
    )


def run(home=HOME):
    base = home / "m5/smoke"
    base.mkdir(parents=True, exist_ok=True)
    final = home / "audit/m5/smoke.json"
    if final.exists():
        record = read(final)
        result = verify_run(base / record["run"], home)
        require(all(v == record[k] for k, v in result.items() if k != "when"), "原自检证据已变化")
        print("reverified existing child", record["child_model"], record["state"])
        return
    current = base / "current.json"
    if current.exists():
        root = base / read(current)["run"]
    else:
        root = base / uuid.uuid4().hex
        root.mkdir(mode=0o700)
        freeze_json(current, dict(run=root.name))
    before = official_digest(home)
    freeze_json(root / "before.json", before)
    registered = native_catalog(home)
    model = FixtureRecognizer(registered)
    auth = credentials(root / "studio")
    with local_studio(
        root / "studio/local-instance", 8832, credentials=(auth["token"], auth["password"])
    ) as client:
        _find_project(client, "NutriLoop M5 · synthetic only · " + root.name[:10])
        q = FixtureQueue(root / "feedback", client, bytes.fromhex(auth["media"]), media_port=8833)
        it = Iterations(q, model, root / "steps", Protection.frozen(home), isolated=True)
        it.handler = evolve
        app = make_app(q, model, {}, blocked=blocked_digests(home), port=PORT, iterations=it)
        with (
            serve(media_app(q, 8833, studio_port=8832), 8833),
            serve(app, PORT),
            requests.Session() as cli,
        ):
            cli.trust_env = False
            cli.headers["Origin"] = BASE
            intake = (
                read(root / "intake.json")
                if (root / "intake.json").exists()
                else route_fixture(cli, home, root, q)
            )
            key = intake["job"]
            info = call(cli, "iterations/" + key)
            if info["state"] not in ("candidate", "rejected"):
                print("starting foreground training", key, flush=True)
                info = call(cli, "iterations/" + key + "/run", {})
            require(
                info["state"] in ("candidate", "rejected") and it.ingested() == 1, "迭代尚未完成"
            )
            require(len(it.list()) == 1 and it.on_sync() is None, "重复入库")
            check = verify_run(root, home)
            require(check["child_model"] == info["result"]["model"], "候选模型引用不符")
            print("isolated outcome", info["state"], info["result"]["gate"], flush=True)
    after = official_digest(home)
    require(before == after, "正式模型、数据快照或上线指针发生变化")
    proof = dict(
        **check,
        run=root.name,
        state=info["state"],
        decision=info["result"]["gate"],
        before=before,
        after=after,
        unpublished=True,
        ingested_in_fixture=1,
    )
    atomic_json(final, proof)
    print(
        "verified",
        proof["parent_images"],
        "->",
        proof["child_images"],
        "main digest unchanged",
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    run()
