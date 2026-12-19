"""Local, separate station for the four external references and four timing controls."""

from __future__ import annotations

import io
import os
from contextlib import ExitStack

import requests
import uvicorn
from fastapi import HTTPException
from fastapi.responses import HTMLResponse, Response
from PIL import Image

from nutri.data.freeze import part
from nutri.data.intake import clean_picture, store_bytes
from nutri.data.off import BASE, DATA, checked_bytes, key_path
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.refine import VERSION, render
from nutri.fields.types import Sample
from nutri.screen.app import local_only
from nutri.service.inference import Engine
from nutri.studio.backend import make_backend
from nutri.studio.client import Studio, digest
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, _tasks, credentials
from nutri.studio.supplement import ACTORS, Study, prefill
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_intake import INTAKE, SCOPE, load_intake

WEB = ROOT / "web"
LAB = SCOPE / "study"
TIMER_IDS = ("A3492", "A1798", "A5514", "A0330")
PORT = 8864


def generate_hints(sample, path, engine):
    require(
        sample.usage == "timing"
        and sample.source_id == "off-aws"
        and sample.image_id.startswith("T")
        and sha(path) == sample.sanitized_sha256,
        "模型建议只允许独立计时图片",
    )
    result = render(engine.recognize(path, sample.image_id))
    return dict(
        regions=prefill(result), ms=result["elapsed_ms"], image=sample.sanitized_sha256
    )


def materials():
    d = load_intake()
    items = {}
    for r in d["records"]:
        if r["role"] != "external_check":
            continue
        uid = r["id"]
        items[uid] = dict(
            sample=Sample(
                uid,
                r["group"],
                "team_photo",
                d["version"],
                "new",
                "zh",
                "package",
                "course",
                r["sha256"],
                r["sanitized_sha256"],
                r["width"],
                r["height"],
                "external_check",
            ),
            path=INTAKE / "media" / (uid + ".png"),
            regions=[],
        )
    inv = {
        r["uid"]: r
        for r in read(HOME / "audit/inventory.json")
        if r["uid"] in TIMER_IDS
    }
    avoid = {
        r["product_group"]
        for k in ("cold", "pool", "validation", "test", "timing", "demo")
        for r in part(HOME / "m2/private/frozen", k)
    }
    for i, code in enumerate(TIMER_IDS, 1):
        r = inv[code]
        require(
            r["source_id"] == "off-aws"
            and r["audit_viewed"]
            and r["disposition"] == "single"
            and not r["official_holdout"]
            and not r["quarantined"]
            and r["product_group"] not in avoid,
            "计时只接受 M1 已抽查的独立公开开发样本",
        )
        uid = "T%02d" % i
        dest = LAB / "media" / (uid + ".png")
        if not dest.exists():
            raw = checked_bytes(key_path(DATA, r["url"][len(BASE) :]), r["sha256"])
            # Mask the printed portrait above one table and retain every nutrition cell.
            masks = [(0, 0, r["width"], r["height"] // 2)] if code == "A5514" else []
            with clean_picture(raw, masks) as pic:
                buf = io.BytesIO()
                pic.save(buf, format="PNG", compress_level=2)
                store_bytes(dest, buf.getvalue())
        with Image.open(dest) as saved:
            require(
                saved.size == (r["width"], r["height"]) and not saved.getexif(),
                "计时图需重新核对",
            )
        sample = Sample(
            uid,
            r["product_group"],
            "off-aws",
            str(r["revision"]),
            "development",
            "zh",
            "package",
            "local",
            r["sha256"],
            sha(dest),
            r["width"],
            r["height"],
            "timing",
        )
        items[uid] = dict(sample=sample, path=dest, regions=[])
    return items


def prepare():
    items = materials()
    model = read(ROOT / "evidence/m5/selection.json")["parent"]
    path = LAB / "timing-suggestions.json"
    if not path.is_file():
        with Engine(model, home=HOME) as engine:
            hints = {
                uid: generate_hints(it["sample"], it["path"], engine)
                for uid, it in items.items()
                if it["sample"].usage == "timing"
            }
        body = dict(model=model, parser=VERSION, predictions=hints)
        freeze_json(path, dict(body, version=digest(body)))
    data = read(path)
    require(
        data["version"] == digest({k: v for k, v in data.items() if k != "version"})
        and model == data["model"]
        and data["parser"] == VERSION
        and set(data["predictions"]) == {"T01", "T02", "T03", "T04"},
        "计时建议版本不符",
    )
    for uid, row in data["predictions"].items():
        require(row["image"] == items[uid]["sample"].sanitized_sha256, "计时图变化")
        items[uid]["regions"] = row["regions"]
    return items


def editor_script():
    js = (WEB / "review/app.js").read_text()
    a, b = js.split("// BEGIN ONLINE TRANSPORT")
    _, c = b.split("// END ONLINE TRANSPORT")
    c = c.replace(
        "if(editReview)resumeReview();", "if(editReview)resumeReview(); beginWork();"
    )
    c = c.replace(
        'if(accept&&!$("confirm").checked)',
        'if(accept&&!$("numbers").checked)return message("请单独核验计量基准、小数点、单位和百分比",true);if(accept&&!$("confirm").checked)',
    )
    c = c.replace(
        '$("confirm").checked=false;',
        '$("confirm").checked=false;$("numbers").checked=false;',
    )
    c = c.replace(" 已提交，等待另一成员复核", " 已写入本机，原记录将保留")
    c = c.replace(
        "全部已通过，请通知负责人核验封存", "本人成员任务已全部提交，可返回进度页。"
    )
    c = c.replace(
        "当前编号没有可处理的任务，换人或切换工作类型后继续。",
        "此刻没有可操作图片。请等两份独立标注都保存后再核准。",
    )
    return a + (WEB / "m8study/adapter.js").read_text() + "\n" + c


def study_api(app, book):
    @app.get("/")
    def landing():
        # Keep the fallback links usable even if the monitor fails to load.
        html = (WEB / "m8study/index.html").read_text()
        return HTMLResponse(
            html.replace("</body>", '<script src="/progress.js"></script></body>')
        )

    @app.get("/progress.js")
    def progress_script():
        return Response(
            (WEB / "m8study/progress.js").read_text(), media_type="text/javascript"
        )

    @app.get("/progress")
    def progress():
        return dict(
            counts=book.counts(),
            available={k: len(book.pending(k)) for k in ACTORS},
            batch=book.batch,
            total=len(book.plan),
        )

    @app.get("/desk/{actor}")
    def desk(actor: str):
        if actor not in ACTORS:
            raise HTTPException(404)
        page = (WEB / "review/index.html").read_text()
        page = page.replace(
            '<div id="decision">',
            '<div id="decision"><label class="check"><input id="numbers" type="checkbox"> 已单独核验计量基准、小数点、单位及百分比</label>',
        )
        page = page.replace(
            "Open Food Facts contributors · CC BY-SA 3.0　匿名分时操作",
            "小组实拍 / Open Food Facts contributors · CC BY-SA 3.0",
        )
        return HTMLResponse(page)

    @app.get("/app.js")
    def script():
        return Response(editor_script(), media_type="text/javascript")

    @app.get("/style.css")
    def style():
        return Response(
            (WEB / "review/style.css").read_text()
            + (WEB / "m8study/desk.css").read_text(),
            media_type="text/css",
        )

    @app.post("/work/{actor}/{route}")
    def work(actor: str, route: str, body: dict):
        if actor not in ACTORS or actor != body.get("operator"):
            raise HTTPException(403)
        try:
            if route == "label":
                if body.get("batch") != book.batch or body.get("revision") != 1:
                    raise ValueError("任务版本不符，请刷新")
                book.submit(actor, body)
            elif route != "next":
                raise HTTPException(404)
            pending = book.pending(actor)
            counts = dict(approved=book.counts()[actor], total=len(book.plan))
            data = dict(available=len(pending), counts=counts, index=0)
            if route == "next":
                data["task"] = book.task(actor, pending[0]) if pending else None
            return data
        except (KeyError, ValueError, TypeError, IndexError) as e:
            raise HTTPException(409, str(e)[:165]) from None
        except (RuntimeError, requests.RequestException, OSError):
            raise HTTPException(503, "标注服务暂不可用，保留页面后重试") from None


def project(clients, samples, stack, auth):
    entries = {u: (it["path"], [], 0.0) for u, it in samples.items()}
    app = make_backend(
        entries,
        version="manual-only",
        secret=bytes.fromhex(auth["media"]),
        base="http://127.0.0.1:8864",
        studio_port=8865,
    )
    local_only(app, PORT, read_ports=(8865,), max_bytes=524288)
    for u, it in samples.items():
        it["image"] = app.state.media_url(u)
    for actor in ACTORS:
        client = Studio("http://127.0.0.1:8865", auth["token"])
        stack.callback(client.http.close)
        _find_project(client, "NutriLoop · M8 independent · " + actor)
        clients[actor] = client
        existing = _tasks(client)
        payload = {
            u: dict(
                image=it["image"],
                image_id=u,
                actor=actor,
                asset=it["sample"].sanitized_sha256,
            )
            for u, it in samples.items()
        }
        if any(
            u not in payload or t["data"] != payload[u] for u, t in existing.items()
        ):
            raise ValueError("独立任务内容已变化")
        pending = [dict(data=row) for u, row in payload.items() if u not in existing]
        if pending:
            client.import_tasks(pending)
    book = Study(LAB / "human", clients, samples)
    study_api(app, book)
    return app, book


def main():
    os.umask(0o077)
    samples = prepare()
    auth = credentials(LAB / "studio")
    with ExitStack() as stack:
        stack.enter_context(
            local_studio(
                LAB / "studio/service-root",
                PORT + 1,
                credentials=(auth["token"], auth["password"]),
            )
        )
        app, book = project({}, samples, stack, auth)
        print("Study ready", book.batch, book.counts(), flush=True)
        uvicorn.run(
            app, host="127.0.0.1", port=PORT, log_level="warning", access_log=False
        )


if __name__ == "__main__":
    main()
