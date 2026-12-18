"""Local-only queue. No raw image paths, machine answers, or platform credentials in responses."""

from __future__ import annotations

import io
import threading

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from starlette.middleware.trustedhost import TrustedHostMiddleware

from nutri.data.off import checked_bytes
from nutri.screen.queue import Conflict, Queue
from scripts.assets import ROOT

STATIC = ROOT / "web/screen"


def local_only(app, port, *, max_bytes=1024 * 1024, read_ports=()):
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local(request: Request, call_next):
        origin = request.headers.get("origin")
        allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if request.method in ("GET", "HEAD"):
            allowed.update(
                f"http://{host}:{p}" for p in read_ports for host in ("127.0.0.1", "localhost")
            )
        if (
            request.headers.get("sec-fetch-site") == "cross-site"
            or (origin and origin not in allowed)
            or (request.method not in {"GET", "HEAD"} and origin not in allowed)
        ):
            return Response("仅限本机页面提交", status_code=403)
        if int(request.headers.get("content-length", "0")) > max_bytes:
            return Response(status_code=413)
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            }
        )
        return response


def make_app(q: Queue, port=8811):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    local_only(app, port)
    # Limit simultaneous full-resolution decodes on the 15 GiB WSL host.
    gate = threading.BoundedSemaphore(3)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/app.js")
    def js():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    def css():
        return FileResponse(STATIC / "style.css", media_type="text/css")

    @app.get("/api/status")
    def status():
        return q.summary()

    @app.get("/api/queue")
    def pages(mode: str = "pending", offset: int = 0, limit: int = 600, search: str = ""):
        try:
            return q.page(mode, offset, limit, search[:15])
        except ValueError as exc:
            raise HTTPException(422, str(exc))

    @app.get("/api/img/{uid}")
    def photo(uid: str, small: bool = False):
        if q.frozen():
            raise HTTPException(410, "已冻结，原筛查入口停用")
        if uid not in q.items:
            raise HTTPException(404)
        item = q.items[uid]
        with gate:
            blob = checked_bytes(item["path"], item["sha256"])
            with Image.open(io.BytesIO(blob)) as img:
                if small:
                    img.draft("RGB", (176, 176))
                pic = ImageOps.exif_transpose(img).convert("RGB")
                pic.info.clear()
                if small:
                    pic.thumbnail((168, 168))
                buf = io.BytesIO()
                pic.save(buf, format="JPEG", quality=84 if small else 96, exif=b"")
                return Response(buf.getvalue(), media_type="image/jpeg")

    @app.post("/api/screen/{uid}")
    def save(uid: str, body: dict):
        try:
            return {"revision": q.record(uid, body), "summary": q.summary()}
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc))

    return app
