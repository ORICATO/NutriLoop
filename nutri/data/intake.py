"""Create independent raw and orientation-corrected, metadata-free annotation assets."""

from __future__ import annotations

import hashlib
import io
import os
import re
import secrets
from pathlib import Path

from PIL import Image, ImageOps

from nutri.fields.types import Sample
from scripts.assets import HOME, sha


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value):
        raise ValueError("标识只能包含字母、数字、下划线和短横线")
    return value


def store_bytes(path: Path, payload: bytes):
    """Publish a complete file at most once. Never replace different bytes."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if sha(path) != hashlib.sha256(payload).hexdigest():
            raise ValueError("文件摘要冲突")
        return
    temp = path.with_name("." + path.name + "-" + secrets.token_hex(8))
    try:
        with temp.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            if sha(path) != hashlib.sha256(payload).hexdigest():
                raise ValueError("文件摘要冲突")
    finally:
        temp.unlink(missing_ok=True)


def media_path(home, sample):
    return (
        Path(home) / "data/media" / sample.sanitized_sha256[:2] / (sample.sanitized_sha256 + ".png")
    )


def clean_picture(raw, masks=(), turns=0):
    """Mask rectangles are xyxy in upright source pixels. Rotate for reading last."""
    with Image.open(io.BytesIO(raw)) as opened:
        if (
            opened.format not in {"JPEG", "PNG", "WEBP"}
            or opened.width * opened.height > 42_000_000
        ):
            raise ValueError("不支持的图像或像素过多")
        picture = ImageOps.exif_transpose(opened).convert("RGB")
    picture.info.clear()
    if type(turns) is not int or turns not in range(4):
        raise ValueError("旋转必须是整直角")
    for box in masks:
        if len(box) != 4 or not all(type(v) is int for v in box):
            raise ValueError("遮挡框需要整数坐标")
        a, b, c, d = box
        if not (0 <= a < c <= picture.width and 0 <= b < d <= picture.height):
            raise ValueError("遮挡框越界或无面积")
        picture.paste((0, 0, 0), (a, b, c, d))
    return picture.rotate(-90 * turns, expand=True) if turns else picture


def ingest(path, metadata, masks, *, home=HOME) -> Sample:
    home = Path(home)
    uid = safe_id(metadata["image_id"])
    path = Path(path)
    raw = path.read_bytes()
    source = hashlib.sha256(raw).hexdigest()
    if metadata.get("sha256", source) != source:
        raise ValueError("原图内容和清单不符")
    if metadata.get("quarantined") or metadata.get("official_holdout"):
        raise ValueError("禁止导入官方保留样本")
    if metadata.get("audit_viewed") and metadata.get("usage") != "development":
        raise ValueError("开发样本不得进入正式任务")
    pic = clean_picture(raw, masks, metadata.get("turns", 0))
    buffer = io.BytesIO()
    pic.save(buffer, format="PNG", compress_level=2)
    data = buffer.getvalue()
    sample = Sample(
        image_id=uid,
        **{
            k: metadata[k]
            for k in (
                "product_group",
                "source_id",
                "revision",
                "source_split",
                "language",
                "scope",
                "handoff",
            )
        },
        sha256=source,
        sanitized_sha256=hashlib.sha256(data).hexdigest(),
        width=pic.width,
        height=pic.height,
        usage=metadata.get("usage", "unassigned"),
        batch=metadata.get("batch"),
    )
    with Image.open(io.BytesIO(raw)) as im:
        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[im.format]
    store_bytes(home / "data/raw" / source[:2] / (source + suffix), raw)
    store_bytes(media_path(home, sample), data)
    return sample
