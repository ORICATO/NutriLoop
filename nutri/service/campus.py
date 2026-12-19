"""Consent-only transfer of a campus prediction to the local review queue.

The public inference process signs a receipt and hands it to the same page.
No pre-consent server-side result cache is needed. The admin process verifies
the exact picture and the saved prediction, never re-runs the model on report.
This module never accesses Label Studio storage or starts a training task.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import hmac
import io
import json
import secrets
import shutil
import time
import uuid
from pathlib import Path

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

from nutri.data.intake import store_bytes
from nutri.fields.refine import VERSION
from nutri.service.phone import clean_upload
from nutri.service.queue import SEVERITY, TEMPORARY, json_text
from nutri.studio.client import digest
from nutri.studio.reference import now
from scripts.assets import HOME

MAX_IMAGE = 16 * 1024**2
MAX_FORM = 1024**2
VALID_SECONDS = 24 * 3600
SCOPE = "nutriloop-campus/review-v1"
EXAMPLES = ("A4962", "A1146", "A1866", "A3920")


def require(ok):
    if not ok:
        raise ValueError("反馈不完整，或原图和当次预测不一致。")


def signing_key(home=HOME):
    """One private key shared by the two local WSL processes, not a user password."""
    dest = Path(home) / "m8/private/campus"
    dest.mkdir(parents=True, mode=0o700, exist_ok=True)
    require(dest.resolve() == dest.absolute() and not dest.stat().st_mode & 0o077)
    key = dest / "receipt.key"
    with (dest / "creation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not key.exists():
            store_bytes(key, secrets.token_bytes(32))
        require(
            not key.is_symlink() and key.is_file() and not key.stat().st_mode & 0o077
        )
        value = key.read_bytes()
    require(len(value) == 32)
    return value


def issue(key, original, uid, demo, shot):
    """Only an unmodified signed receipt can authorize this exact original prediction."""
    require(len(key) == 32 and (demo is None or demo in EXAMPLES))
    payload = dict(
        scope=SCOPE,
        nonce=uuid.uuid4().hex,
        issued=int(time.time()),
        when=now(),
        original=original,
        uid=uid,
        demo=demo,
        snapshot=shot,
    )
    raw = json_text(payload).encode("utf8")
    mac = hmac.digest(key, raw, "sha256")
    token = base64.urlsafe_b64encode(mac + raw).decode("ascii")
    require(len(token) <= MAX_FORM - 8192)
    return token


def unseal(key, token):
    require(isinstance(token, str) and 60 <= len(token) <= MAX_FORM - 8192)
    buf = base64.b64decode(token, altchars=b"-_", validate=True)
    mac, raw = buf[:32], buf[32:]
    require(
        base64.urlsafe_b64encode(buf).decode("ascii") == token
        and hmac.compare_digest(mac, hmac.digest(key, raw, "sha256"))
    )
    body = json.loads(raw)
    require(
        body["scope"] == SCOPE
        and -60 <= time.time() - body["issued"] <= VALID_SECONDS
        and body["snapshot"]["parser_version"] == VERSION
    )
    return body


def choices(values, allowed, required=False):
    require(
        isinstance(values, list)
        and (values or not required)
        and len(values) <= len(allowed)
        and all(isinstance(x, str) and x in allowed for x in values)
        and len(values) == len(set(values))
    )
    return values


def decode_form(packet):
    require(4 < len(packet) <= MAX_IMAGE + MAX_FORM + 4)
    size = int.from_bytes(packet[:4], "big")
    require(
        0 < size <= MAX_FORM
        and size <= len(packet) - 4
        and len(packet) - 4 - size <= MAX_IMAGE
    )
    try:
        form = json.loads(packet[4 : 4 + size].decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as e:
        raise ValueError("无效反馈") from e
    require(
        isinstance(form, dict)
        and set(form)
        == {
            "consent",
            "receipt",
            "error_types",
            "nutrients",
            "region_ids",
            "correction",
        }
        and form["consent"] is True
    )
    return form, packet[4 + size :]


def photo_for(entry, content, demos):
    if entry["demo"] is not None:
        require(not content and entry["demo"] in EXAMPLES and entry["demo"] in demos)
        content = demos[entry["demo"]][1].read_bytes()
    # Compare the bytes before opening any user-supplied file.
    require(content and hashlib.sha256(content).hexdigest() == entry["original"])
    with clean_upload(content) as pic:
        buff = io.BytesIO()
        pic.save(buff, format="PNG", compress_level=2)
        png = buff.getvalue()
    require(hashlib.sha256(png).hexdigest() == entry["uid"])
    return png


class CampusInbox:
    def __init__(self, db, key, profiles, demos):
        self.db = db
        self.key = key
        self.profiles = profiles
        self.demos = demos

    def accept(self, packet):
        form, content = decode_form(packet)
        entry = unseal(self.key, form["receipt"])
        shot = entry["snapshot"]
        profile = self.profiles.get(shot["model"])
        require(profile and profile["device"] == shot["device"])
        kinds = choices(form["error_types"], set(SEVERITY), True)
        nutrients = choices(form["nutrients"], {r["nutrient"] for r in shot["fields"]})
        ids = choices(form["region_ids"], {r["region_id"] for r in shot["regions"]})
        text = form["correction"]
        require(
            isinstance(text, str)
            and len(text) <= 250
            and all(c.isprintable() or c in "\r\n\t" for c in text)
        )
        text = text.strip()
        attributes = dict(
            error_types=kinds, nutrients=nutrients, region_ids=ids, correction=text
        )
        event_id = "campus-" + entry["nonce"]
        proposal = digest(attributes)
        png = photo_for(entry, content, self.demos)
        # One event per signed recognition, including lost replies and a restart
        # after snapshot persistence. Separate reports still use the image dedup rule.
        with self.db.mu:
            with self.db.db() as conn:
                saved = conn.execute(
                    "SELECT rid FROM requests WHERE json_extract(snapshot,'$.campus.event')=? LIMIT 1",
                    (event_id,),
                ).fetchone()
            if saved:
                snap = self.db.prediction(saved["rid"])
                require(
                    snap["image_sha256"] == entry["uid"]
                    and snap["campus"]["proposal"] == proposal
                )
            else:
                if shutil.disk_usage(self.db.root).free < 3 * 1024**3:
                    raise RuntimeError("review storage unavailable")
                campus = dict(
                    scope="review",
                    policy=SCOPE,
                    consent=True,
                    consent_at=now(),
                    recognized_at=entry["when"],
                    event=event_id,
                    proposal=proposal,
                )
                mode = profile["mode"]
                details = dict(
                    shot,
                    campus=campus,
                    demo_id=entry["demo"],
                    masked_regions=0,
                    dataset=profile["dataset"],
                    source_commit=profile["source_commit"],
                    dictionary=profile["dictionary"],
                    weights=profile["weights"],
                    release_mode=mode,
                    training_parent=profile.get("parent"),
                    profile_label="校园发布版 · R1-B17 · "
                    + ("GPU" if mode == "native" else "W16"),
                    deployment_id="campus-"
                    + digest([shot["model"], VERSION, SCOPE])[:16],
                )
                snap = self.db.record_prediction(
                    png,
                    details,
                    source="demo" if entry["demo"] else "live_unverified",
                    original_digest=entry["original"],
                )
            result = self.db.record_feedback(
                dict(
                    event_id=event_id,
                    request_id=snap["request_id"],
                    correct=False,
                    error_type=kinds[0],
                    region_id=ids[0] if ids else None,
                    **attributes,
                )
            )
        return dict(
            state="pending" if result["state"] == "pending" else "submitted",
            reference=snap["request_id"][:10],
            duplicate=bool(result["duplicate"]),
        )

    def install(self, app):
        @app.post("/api/campus-report")
        async def receive(request: Request):
            if request.headers.get("content-type") != "application/octet-stream":
                raise HTTPException(415, "只接收校园发布版的反馈")
            try:
                size = int(request.headers.get("content-length", "0"))
                require(4 < size <= MAX_IMAGE + MAX_FORM + 4)
                body = await request.body()
                require(len(body) == size)
                return await run_in_threadpool(self.accept, body)
            except (ValueError, KeyError, TypeError, OverflowError):
                raise HTTPException(422, "请核对授权、原图和本次识别结果。") from None
            except TEMPORARY:
                raise HTTPException(503, "本机复核服务暂不可用。") from None
