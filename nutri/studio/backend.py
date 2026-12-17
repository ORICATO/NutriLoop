"""Label Studio ML protocol for a pre-registered set of local, sanitized images."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from contextlib import contextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

from nutri.data.intake import safe_id
from nutri.studio.codec import encode
from scripts.doctor import available


def make_backend(entries, *, version, secret, base="http://127.0.0.1:8813", studio_port=8812):
    if len(secret) < 24:
        raise ValueError("设备密钥过短")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[f"http://{h}:{studio_port}" for h in ("localhost", "127.0.0.1")],
        allow_methods=["GET", "HEAD"],
        allow_headers=["*"],
    )

    def media_url(uid):
        signed = hmac.new(secret, safe_id(uid).encode(), hashlib.sha256).hexdigest()
        return f"{base}/media/{uid}/{signed}"

    app.state.media_url = media_url
    app.state.requests = {"health": 0, "setup": 0, "predict": 0, "media": 0}

    @app.api_route("/media/{uid}/{signature}", methods=["GET", "HEAD"])
    def media(uid: str, signature: str):
        if uid not in entries or not hmac.compare_digest(
            signature, media_url(uid).rsplit("/", 1)[1]
        ):
            raise HTTPException(404)
        app.state.requests["media"] += 1
        return FileResponse(
            entries[uid][0],
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/health")
    def health():
        app.state.requests["health"] += 1
        return {"status": "UP", "model_version": version}

    @app.post("/setup")
    def setup(body: dict):
        app.state.requests["setup"] += 1
        return {"model_version": version}

    @app.post("/predict")
    def predict(body: dict):
        tasks = body.get("tasks", [])
        if not isinstance(tasks, list) or not 1 <= len(tasks) <= 64:
            raise HTTPException(422)
        results = []
        for task in tasks:
            data = task.get("data", {})
            uid = data.get("image_id")
            if uid not in entries or not hmac.compare_digest(
                str(data.get("image", "")), media_url(uid)
            ):
                raise HTTPException(403, "未知任务或签名错误")
            # No arbitrary request URL is dereferenced. Only pre-registered bytes can be used.
            path, regions, score = entries[uid]
            with Image.open(path) as im:
                width, height = im.size
            if callable(regions):
                regions, score = regions(path)
            if not 0 <= score <= 1:
                raise HTTPException(500, "置信度超界")
            results.append(
                dict(result=encode(regions, width, height), score=score, model_version=version)
            )
        app.state.requests["predict"] += 1
        return {"results": results}

    return app


@contextmanager
def serve(app, port):
    if not available(port):
        raise OSError(f"{port} 已被占用")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        until = time.monotonic() + 12
        while t.is_alive() and not server.started and time.monotonic() < until:
            time.sleep(0.03)
        if not server.started:
            raise RuntimeError("本机服务未能启动")
        yield server
    finally:
        server.should_exit = True
        t.join(timeout=8)
        if t.is_alive():
            raise RuntimeError("服务未退出")
