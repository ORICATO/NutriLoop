"""Common audit contract for original photographs and derived images."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"


def normalize_product(value):
    # GTIN-12/13 and zero-padded equivalents must not land in different partitions.
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("缺少商品组")
    return raw.zfill(14) if raw.isascii() and raw.isdecimal() else raw


def product_hash(value):
    return hashlib.sha256(normalize_product(value).encode()).hexdigest()


def _scaled(x0, y0, x1, y1, width, height):
    if not (
        width > 0
        and height > 0
        and all(math.isfinite(v) for v in (x0, y0, x1, y1))
        and 0 <= x0 < x1 <= 1
        and 0 <= y0 < y1 <= 1
    ):
        raise ValueError("坐标越界或空框")
    return x0 * width, y0 * height, x1 * width, y1 * height


def table_box(box, width, height):
    y0, x0, y1, x1 = box
    return _scaled(x0, y0, x1, y1, width, height)


def layout_box(box, width, height):
    return _scaled(*(v / 1000 for v in box), width, height)


def audit_source(source_id, revision, items):
    """Count original source records without promoting machine or third-party labels."""
    if not source_id or not revision:
        raise ValueError("缺少来源或版本")
    rows = list(items)
    groups = set()
    for item in rows:
        if item.get("source_id") != source_id or item.get("revision") != revision:
            raise ValueError("来源或版本不匹配")
        if item.get("source_split") not in ("train", "unsplit"):
            raise ValueError("禁止把官方保留集加入来源池")
        if not item.get("license_url", "").startswith("https://") or not item.get("image_id"):
            raise ValueError("缺少许可证据或图像编号")
        if any(
            not re.fullmatch("[0-9a-f]{64}", item.get(k, "")) for k in ("sha256", "pixel_sha256")
        ):
            raise ValueError("图像校验值缺失")
        if item.get("scope") not in ("package", "crop", "unknown", "partial") or (
            item.get("is_crop") and item["scope"] == "package"
        ):
            raise ValueError("原图与表格裁剪图范围冲突")
        if item.get("reviewed") and (
            item.get("label_origin") != "human" or not item.get("review_id")
        ):
            raise ValueError("机器转写或未复核标注不作真值")
        groups.add(normalize_product(item["product_group"]))

    def counts(column):
        return dict(sorted(Counter(r.get(column, "unknown") for r in rows).items()))

    return dict(
        source_id=source_id,
        revision=revision,
        images=len(rows),
        groups=len(groups),
        unique_files=len({r["sha256"] for r in rows}),
        unique_pixels=len({r["pixel_sha256"] for r in rows}),
        scope=counts("scope"),
        language=counts("language"),
        label_origin=counts("label_origin"),
        approved_labels=sum(bool(r.get("reviewed")) for r in rows),
        reserved=sum(bool(r.get("official_holdout")) for r in rows),
        viewed=sum(bool(r.get("audit_viewed")) for r in rows),
    )
