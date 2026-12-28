"""Loopback API. Mask before persistence; never treat a user's suggestion as truth."""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import tempfile
import threading
from decimal import Decimal
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from nutri.data.freeze import part
from nutri.data.intake import clean_picture
from nutri.data.inventory import perceptual_hash
from nutri.fields.types import NUTRIENTS
from nutri.screen.app import local_only
from nutri.service.fixture_guard import reject_fixture
from nutri.service.presentation import present
from nutri.service.phone import primary_bytes
from nutri.service.queue import TEMPORARY
from nutri.studio.cold_ui import review_script
from scripts.assets import HOME, ROOT

NAMES = dict(zip(NUTRIENTS, ("能量", "蛋白质", "脂肪", "碳水化合物", "钠")))
MAX_UPLOAD = 24 * 1024**2


def blocked_digests(home=HOME):
    # Isolation by metadata only. This service has no path to reference annotations.
    return {
        r[k]
        for role in ("cold", "pool", "validation", "test", "timing")
        for r in part(home / "m2/private/frozen", role)
        for k in ("sha256", "sanitized_sha256", "pixel_sha256")
    }


def dec(value):
    return format(value.normalize(), "f")


def converted(f):
    if f.get("status") != "ok" or f.get("value") is None:
        return None
    basis = f.get("basis") or {}
    if not basis.get("quantity") or basis.get("unit") not in ("g", "mL"):
        return None
    weight = Decimal(str(basis["quantity"]))
    if weight <= 0:
        return None
    return dict(
        value=dec(Decimal(str(f["value"])) * 100 / weight),
        unit=f["unit"],
        operator=f["operator"],
        per="100" + basis["unit"],
        original=f["value"],
        quantity=basis["quantity"],
    )


def compare(left, right):
    right = {k["nutrient"]: k for k in right["fields"]}
    results = []
    for row in left["fields"]:
        key = row["nutrient"]
        a, b = converted(row), converted(right.get(key, {}))
        reason = ""
        delta = None
        if not a or not b:
            reason = "基准未知或字段待核对"
        elif a["per"] != b["per"]:
            reason = "质量和体积基准不同"
        elif a["unit"] != b["unit"]:
            reason = "单位不同"
        elif a["operator"] != "=" or b["operator"] != "=":
            reason = "含比较符，无法得出精确差值"
        else:
            delta = dec(Decimal(a["value"]) - Decimal(b["value"]))
        results.append(dict(nutrient=key, left=a, right=b, delta=delta, reason=reason))
    return results


def spreadsheet(text):
    value = str(text if text is not None else "")
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def as_csv(item):
    item = present(item)
    raw = io.StringIO()
    out = csv.writer(raw)
    out.writerow(
        [
            "项目",
            "计量基准",
            "含量原文",
            "比较符",
            "数值",
            "单位",
            "NRV%",
            "状态",
            "请求编号",
            "模型版本",
            "部署版本",
            "含量状态",
            "NRV状态",
            "整行待核对",
            "问题码",
            "NRV原文",
            "候选框",
            "解析版本",
        ]
    )
    for f in item["fields"]:
        out.writerow(
            [
                spreadsheet(x)
                for x in [
                    NAMES[f["nutrient"]],
                    f["basis_text"],
                    f["raw_text"].get("amount"),
                    f["operator"] if f["status"]=="ok" and f["operator"]!="=" else "",
                    f["value"] if f["status"]=="ok" else "",
                    f["unit"] if f["status"]=="ok" else "",
                    f["nrv_percent"] if f["reference_status"]=="ok" else "",
                    f["row_status"],
                    item["request_id"],
                    item["model"],
                    item["deployment_id"],
                    f["amount_status"],
                    f["reference_status"],
                    "是" if f["row_needs_review"] else "否",
                    "|".join(f["issues"]),
                    f["raw_text"].get("reference"),
                    json.dumps(f["candidates"],ensure_ascii=False,separators=(",",":")),
                    item.get("parser_version","v1"),
                ]
            ]
        )
    return raw.getvalue().encode("utf-8-sig")


def make_app(db, model, demos, *, blocked, port=8811, assets=None, iterations=None, history=None, supplements=None, campus=None):
    supplements=supplements or {}
    for uid, r in supplements.items():
        scope={"feedback_candidate":"live_unverified","boundary":"demo"}.get(r["role"])
        if not scope or r["id"]!=uid or scope!=r["source"] or uid in demos:
            raise ValueError("补拍资料仅接受反馈候选和边界样例")
    app = FastAPI(docs_url=None, openapi_url=None, redoc_url=None)
    local_only(app, port, max_bytes=MAX_UPLOAD + 256 * 1024)
    if campus is not None:
        if port!=8861 or campus.db is not db:
            raise ValueError("校园反馈仅接入本机的 M8 复核队列")
        campus.install(app)
    if history is not None:
        history.install(app)

    @app.get("/api/course/notice")
    def coursework_notice():
        if not getattr(model, "delivery", None):
            raise HTTPException(404)
        return Response(
            (ROOT / "THIRD_PARTY.md").read_text(), media_type="text/plain; charset=utf-8"
        )

    uploads = threading.BoundedSemaphore(2)

    # A CPU-only session has a separate deployment history. Register reviews
    # there, but never reserve them against a parent the GPU edition cannot see.
    can_queue = (getattr(model, "delivery", None) or {}).get("mode") != "cpu"

    def require_queue():
        if not can_queue:
            raise HTTPException(409, "已登记的商品会保留。请在本交付版的 GPU 模式下创建训练任务。")

    def stats():
        values = db.stats()
        if iterations is not None:
            values["ingested"] = iterations.ingested()
        return values

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse(status_code=422, content={"detail": str(exc)[:200]})

    @app.get("/api/status")
    def status():
        snapshot = (
            model.status()
            if hasattr(model, "status")
            else dict(
                model=model.model_id,
                deployment_id=model.deployment_id,
                device=getattr(model, "device", "gpu"),
                metrics=getattr(model, "metrics", {}),
            )
        )
        return dict(
            **snapshot,
            stats=stats(),
            campus_feedback=campus is not None,
            demos=[dict(id=uid, image="/api/demo/" + uid) for uid in demos],
            optimization=getattr(model,"optimization",None),
            supplements=[dict(id=u,role=x["role"],conditions=x["conditions"],image="/api/supplement/"+u)
                         for u,x in supplements.items()],
            ledger_available=history is not None,
            delivery=getattr(model, "delivery", None),
        )

    if hasattr(model, "catalog"):
        from nutri.release.deploy import Conflict

        @app.get("/api/models")
        def catalog():
            return model.catalog()

        def change(body, rollback):
            fields = {"expected_id"} if rollback else {"model_id", "expected_id"}
            if set(body) != fields or any(not isinstance(v, str) or not v for v in body.values()):
                raise ValueError("请提交模型编号与页面上的当前部署编号，不能自行指定准入指标")
            try:
                if rollback:
                    return model.rollback(body["expected_id"])
                installed = model.promote(body["model_id"], body["expected_id"])
                if iterations is not None:
                    iterations.reconcile_publications()
                return installed
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from None
            except (OSError, TimeoutError, RuntimeError):
                raise HTTPException(503, "模型预热或部署写入失败，请核对当前版本") from None

        @app.post("/api/deploy")
        def deploy(body: dict):
            return change(body, False)

        @app.post("/api/rollback")
        def rollback(body: dict):
            return change(body, True)

    @app.get("/api/timing")
    def timing():
        if getattr(model, "delivery", None):
            # Only the checked anonymous paired summary is distributed. No participant
            # archives, passwords or private workspaces are needed to render it.
            return json.loads((ROOT / "evidence/m3/timing-comparison.json").read_text())
        # Recheck against the real participant files and 01's independent evidence.
        from scripts.verify_m3 import timing_check

        if not timing_check(HOME):
            raise HTTPException(409, "等待计时回传")
        return json.loads((HOME / "audit/m3/timing-comparison.json").read_text())

    @app.get("/api/demo/{uid}")
    def demo(uid: str):
        if uid not in demos:
            raise HTTPException(404, "演示图不存在")
        return FileResponse(demos[uid][1], media_type="image/png")

    def supplement_bytes(uid):
        item=supplements[uid]
        path=item["path"]
        if path.is_symlink() or path.resolve()!=path.absolute() or not path.is_file():
            raise ValueError("补拍资料来源异常")
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=item["sanitized_sha256"]:
            raise ValueError("补拍内容变化，请核对版本")
        return data

    @app.get("/api/supplement/{uid}")
    def supplement(uid:str):
        if uid not in supplements:raise HTTPException(404,"未开放的图片")
        return Response(supplement_bytes(uid),media_type="image/png",headers={"Cache-Control":"no-store"})

    @app.post("/api/recognize")
    def predict(
        file: UploadFile | None = File(None),
        demo_id: str | None = Form(None),
        supplement_id: str | None = Form(None),
        masks: str = Form("[]"),
    ):
        if sum(map(bool,(file,demo_id,supplement_id)))!=1:
            raise ValueError("请提供一张图片")
        with uploads:
            if supplement_id:
                if supplement_id not in supplements or masks.strip()!="[]":
                    raise ValueError("仅接受已登记的补拍副本，不能在此入口改变像素")
                content=supplement_bytes(supplement_id)
                source=supplements[supplement_id]["source"]
            elif demo_id:
                if demo_id not in demos:
                    raise ValueError("演示图片不存在")
                content = demos[demo_id][1].read_bytes()
                source = "demo"
            else:
                content = file.file.read(MAX_UPLOAD + 1)
                source = getattr(db, "upload_source", "live_unverified")
                if len(content) > MAX_UPLOAD:
                    raise HTTPException(413, "上传图片超过 24 MiB")
            original = supplements[supplement_id]["sha256"] if supplement_id else hashlib.sha256(content).hexdigest()
            if original in blocked:
                raise ValueError("该图片属于已冻结的实验分区，请使用演示图或新包装")
            try:
                regions = json.loads(masks)
                if not isinstance(regions, list) or len(regions) > 50:
                    raise ValueError("遮挡区域格式不正确")
                content = primary_bytes(content)
                picture = clean_picture(content)
                sig = hashlib.sha256(f"{picture.width}x{picture.height}:RGB:".encode())
                sig.update(picture.tobytes())
                # Check the unobscured image, otherwise a client mask could hide the match.
                if not (
                    source == "synthetic_fixture" and iterations is not None and iterations.isolated
                ):
                    fingerprint = perceptual_hash(picture)
                    reject_fixture(original, sig.hexdigest(), fingerprint)
                    if source == "live_unverified" and iterations is not None:
                        iterations.protected.check(
                            None,
                            original,
                            original,
                            dict(pixel_sha256=sig.hexdigest(), sha256=original, phash=fingerprint),
                        )
                if sig.hexdigest() in blocked:
                    raise ValueError("该图像与保留的实验样本相同")
                if regions:
                    picture.close()
                    picture = clean_picture(content, regions)
            except (
                Image.DecompressionBombError,
                UnidentifiedImageError,
                OSError,
                TypeError,
                KeyError,
                IndexError,
                json.JSONDecodeError,
            ):
                raise ValueError("请检查图片和遮挡范围，支持 JPEG、PNG、WebP") from None
            payload = io.BytesIO()
            picture.save(payload, format="PNG", compress_level=2)
            picture.close()
            data = payload.getvalue()
            key = hashlib.sha256(data).hexdigest()
            if key in blocked:
                raise ValueError("禁止将实验保留图片加入回流")
            with tempfile.TemporaryDirectory(dir=db.root) as tmp:
                path = Path(tmp) / "masked.png"
                path.write_bytes(data)
                try:
                    observed = model(path, key)
                    config=getattr(model,"optimization",None)
                    if config and observed["model"] in config.get("models",[observed["model"]]):
                        from nutri.fields.refine import render
                        from nutri.studio.supplement import prefill
                        observed=render(observed)
                        observed["baseline_editor"]=observed["editor"]
                        observed["editor"]=prefill(observed)
                    if supplement_id:
                        observed["supplement_id"]=supplement_id
                    observed["demo_id"] = demo_id
                    observed["masked_regions"] = len(regions)
                except (TimeoutError, RuntimeError, OSError):
                    raise HTTPException(503, "推理暂时不可用，请检查本机识别服务") from None
            return db.record_prediction(data, present(observed), source=source, original_digest=original)

    @app.get("/api/requests")
    def recent(q:str="",limit:int=12):
        return db.recent(query=q,limit=limit)

    @app.get("/api/requests/{rid}")
    def request(rid: str):
        return present(db.prediction(rid))

    @app.get("/api/requests/{rid}/image")
    def picture(rid: str):
        return FileResponse(
            db.image_path(db.prediction(rid)["image_sha256"]), media_type="image/png"
        )

    @app.get("/api/requests/{rid}/export.csv")
    def download(rid: str):
        result = db.prediction(rid)
        return Response(
            as_csv(result),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="NutriLoop-{rid[:10]}.csv"'},
        )

    @app.post("/api/compare")
    def compare_two(body: dict):
        return compare(db.prediction(body.get("left")), db.prediction(body.get("right")))

    @app.post("/api/feedback")
    def feedback(body: dict):
        try:
            saved = db.record_feedback(body)
            if iterations is not None:
                saved["stats"] = stats()
            return saved
        except TypeError:
            raise ValueError("反馈字段格式不正确") from None

    @app.get("/api/queue")
    def tickets():
        items = db.queue()
        if campus is not None:
            for row in items:
                latest = db.prediction(row["request_id"])
                if latest.get("campus", {}).get("scope") == "review":
                    row["campus_ref"] = latest["request_id"][:10]
                    row["campus_review_only"] = True
        if iterations is not None:
            registered = {r["uid"]: r for r in iterations.registrations()}
            for r in items:
                snap = db.prediction(r["first_request"])
                rec = registered.get(r["uid"])
                r["source"] = snap["source"]
                r["supplement_id"] = snap.get("supplement_id")
                r["registration"] = rec
                r["training_eligible"] = bool(
                    rec
                    and rec["revision"] == r["revision"]
                    and not rec["job"]
                    and not rec["consumed"]
                    and r["state"] == "reviewed"
                )
        return dict(stats=stats(), items=items)

    @app.get("/api/queue/{uid}")
    def details(uid: str):
        return db.details(uid)

    @app.get("/api/queue/{uid}/trace")
    def lineage(uid: str):
        from nutri.service.lineage import trace

        return trace(db, iterations, uid)

    @app.get("/api/queue/{uid}/comparison")
    def compare_revisions(uid:str):
        from nutri.service.lineage import comparison
        try:
            return comparison(db,iterations,uid)
        except TEMPORARY:
            raise HTTPException(503,"暂时无法从标注平台确认最新核准稿") from None

    @app.post("/api/annotations/sync")
    def sync():
        try:
            db.sync_reviewed()
            if iterations is not None and can_queue:
                iterations.on_sync()
            return stats()
        except TEMPORARY:
            raise HTTPException(503, "平台未响应，本机已保留待同步记录") from None

    if iterations is not None:

        @app.get("/api/iterations")
        def jobs():
            available, ready = iterations.availability()
            return dict(
                jobs=iterations.list(),
                available=available,
                platform_ready=ready,
                settings=iterations.options(),
                ingested=iterations.ingested(),
                rehearsal=iterations.rehearsal,
                can_queue=can_queue,
                training_notice=getattr(iterations, "training_notice", ""),
            )

        @app.post("/api/iterations/recommend")
        def recommendation(body: dict):
            from nutri.service.recommend import advise

            require_queue()
            if set(body) != {"limit"}:
                raise ValueError("只接受推荐商品数量")
            try:
                return advise(iterations, body["limit"])
            except TEMPORARY:
                raise HTTPException(503, "无法核对标注平台，未生成推荐或创建训练任务") from None

        @app.post("/api/iterations/settings")
        def settings(body: dict):
            require_queue()
            if set(body) != {"auto_queue", "threshold", "auto_publish"}:
                raise ValueError("请确认阈值与发布选项")
            return iterations.configure(**body)

        @app.post("/api/iteration-reviews")
        def register(body: dict):
            if set(body) != {"uid", "revision", "product", "confirmed"}:
                raise ValueError("请提交商品与当前复核版本")
            try:
                return iterations.register(**body)
            except TEMPORARY:
                raise HTTPException(503, "暂时无法核对标注平台，恢复后请重试登记") from None

        @app.post("/api/iterations")
        def enqueue(body: dict):
            require_queue()
            if "review_ids" not in body or set(body) - {"review_ids", "auto_publish"}:
                raise ValueError("只能引用核准记录")
            try:
                return iterations.get(iterations.start_iteration(**body))
            except TEMPORARY:
                raise HTTPException(503, "标注平台暂不可用，未核准的任务不会启动") from None

        @app.get("/api/iterations/{key}")
        def progress(key: str):
            return iterations.get(key)

        @app.post("/api/iterations/{key}/cancel")
        def cancel(key: str):
            return iterations.transition(key, "cancelled", reason="取消后释放未入库记录")

        @app.post("/api/iterations/{key}/run")
        def run(key: str):
            require_queue()
            if getattr(iterations, "training_notice", ""):
                raise HTTPException(409, iterations.training_notice)
            try:
                return iterations.run(key)
            except TEMPORARY:
                raise HTTPException(503, "前台任务中断，请查看进度后重试") from None

    @app.get("/review/{uid}")
    def review_page(uid: str):
        job = db.ticket(uid)
        if job["state"] != "submitted":
            raise HTTPException(409, "该任务未同步或已经复核")
        page = (ROOT / "web/review/index.html").read_text()
        return HTMLResponse(
            page.replace('"/style.css"', '"/review-ui.css"').replace('"/app.js"', '"/review-ui.js"')
        )

    @app.get("/review-ui.css")
    def review_css():
        return Response(
            (ROOT / "web/review/style.css").read_text()
            + (ROOT / "web/offline/offline.css").read_text()
            + "#ident{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}#rows{max-height:280px}",
            media_type="text/css",
        )

    @app.get("/review-ui.js")
    def review_js():
        script = review_script().replace(
            'fetch("/work/"+route',
            'fetch("/api/review/"+location.pathname.split("/").pop()+"/"+route',
        )
        script = script.replace("核对并修正初稿", "核对回流图片").replace(
            "本批由 AI 完成初标", "当前为识别时模型的原始建议"
        )
        script = script.replace(
            "本批已全部通过。记录已保存到本机，可以关闭此页。", "回流复核已保存，可以关闭此页。"
        )
        script = script.replace("成员 01 · 独立复核", "成员 01 · 反馈核对")
        script = script.replace(
            "备注选填。若无法确认，请注明具体问题后退回。",
            "原图缺项或不可读时写明原因并选择无法确认。",
        )
        script = script.replace("退回修改", "无法确认").replace(
            "退回原因已保存", "已排除，原因已保存"
        )
        script = script.replace("退回仅保存原因", "标记无法确认仅保存原因").replace(
            "确认退回吗", "确认排除此图吗"
        )
        script = script.replace("请写明具体的退回原因", "请说明无法确认的原因")
        script = script.replace("　退回 ", "　已排除 ")
        script = script.replace("回流复核已保存，可以关闭此页。", "本次处理已保存，可以关闭此页。")
        script = script.replace(
            "本批暂无待复核图。如有退回，请等初稿修订后再复核。", "本次任务已排除，不会进入训练。"
        )
        return Response(script, media_type="text/javascript")

    @app.post("/api/review/{uid}/next")
    def next_item(uid: str, body: dict):
        if body.get("operator") != db.review_actor or body.get("mode") != "review":
            raise HTTPException(403)
        data = db.details(uid)
        job = data["ticket"]
        closed = job["state"] in ("reviewed", "excluded")
        counts = dict(
            total=1,
            approved=int(job["state"] == "reviewed"),
            returned=int(job["state"] == "excluded"),
            title="回流复核",
        )
        if closed:
            return dict(task=None, counts=counts, available=0)
        if job["state"] != "submitted":
            raise ValueError("请先同步任务")
        r = data["latest"]
        descriptions = {
            "duplicate_box": "重复框",
            "cross_row": "跨行误检",
            "reference": "NRV% 异常",
            "decimal": "小数点",
            "basis": "计量基准",
            "unit": "单位",
            "row": "行列错位",
            "missing": "漏项",
            "missing_table": "整表漏检",
            "text": "转写",
            "box": "区域框",
            "other": "其他",
        }
        lines = []
        if r.get("campus", {}).get("scope") == "review":
            lines.append("校园反馈 " + r["request_id"][:10] + " · 仅授权复核，训练需另行核实授权")
        for x in data["events"]:
            labels = "、".join(descriptions[t] for t in x.get("error_types",[x["error_type"]]))
            nutrients = "、".join(NAMES[k] for k in x.get("nutrients",[]))
            boxes = "、".join(x.get("region_ids",[]) or ([x["region_id"]] if x.get("region_id") else []))
            lines.append("　".join(v for v in (labels,nutrients,boxes,x.get("correction","")) if v))
        task = dict(
            uid=uid,
            width=r["width"],
            height=r["height"],
            image=r["image"],
            regions=[dict(x, image_id=uid) for x in r["editor"]],
            suggestion=data.get("suggestion"),
            revision=job["revision"],
            message=" ｜ ".join(lines),
        )
        return dict(task=task, counts=counts, available=1, index=0)

    @app.post("/api/review/{uid}/review")
    def review(uid: str, body: dict):
        try:
            if body.get("accept") is False:
                item = db.exclude(uid, body)
            elif body.get("accept") is True:
                item = db.review(uid, body)
            else:
                raise ValueError("请提交复核决定")
        except TEMPORARY:
            raise HTTPException(503, "已保留修订，请恢复后同步") from None
        return dict(
            counts=dict(
                total=1,
                approved=int(item["state"] == "reviewed"),
                returned=int(item["state"] == "excluded"),
                title="回流复核",
            )
        )

    dist = assets or ROOT / "outputs/desk"
    if (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="desk")
    return app


def media_app(db, port=8813, *, studio_port=8812):
    """Only scoped, signed loopback URLs may return feedback media to Label Studio."""
    app = FastAPI(docs_url=None, openapi_url=None, redoc_url=None)
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[f"http://127.0.0.1:{studio_port}", f"http://localhost:{studio_port}"],
        allow_methods=["GET", "HEAD"],
    )
    local_only(app, port, read_ports=(studio_port,))

    @app.api_route("/media/{uid}/{signature}", methods=["GET", "HEAD"])
    def serve(uid: str, signature: str):
        if not hmac.compare_digest(db.image_url(uid).rsplit("/", 1)[1], signature):
            raise HTTPException(404)
        return FileResponse(db.image_path(uid), media_type="image/png")

    return app
