"""Pixel xyxy ↔ Label Studio percentage xywh. The region id is the join key."""

from __future__ import annotations

import math
from dataclasses import replace

from nutri.data.intake import safe_id
from nutri.fields.parse import same_line
from nutri.fields.types import REGION_KINDS, Region
from scripts.assets import ROOT

CONFIG = (ROOT / "configs/label.xml").read_text(encoding="utf-8")
CONTROLS = {
    "box": "rectanglelabels",
    "text": "textarea",
    "row": "textarea",
    "basis_ref": "textarea",
    "readability": "choices",
}


def link_rows(regions):
    """Complete *missing* associations on an unambiguous single table. Never repair conflicts."""
    headers = [r for r in regions if r.kind == "basis"]
    names = sorted((r for r in regions if r.kind == "name"), key=lambda r: (r.y, r.x))
    basis = headers[0].region_id if len(headers) == 1 else None
    ids = {r.region_id: r.row_id or f"r{i}" for i, r in enumerate(names, 1)}
    result = []
    for r in regions:
        if r.kind in ("name", "amount", "reference_pct"):
            hits = [n for n in names if same_line(n, r)]
            row = r.row_id or ids.get(r.region_id)
            if not row and len(hits) == 1:
                row = ids[hits[0].region_id]
            r = replace(r, row_id=row, basis_id=r.basis_id or basis)
        result.append(r)
    return result


def encode(regions, width, height):
    if min(width, height) <= 0:
        raise ValueError("图片尺寸无效")
    seen = set()
    results = []
    for r in regions:
        key = safe_id(r.region_id)
        if key in seen:
            raise ValueError("重复框 ID")
        seen.add(key)
        if r.box[2] > width or r.box[3] > height:
            raise ValueError("区域越界")

        def add(name, value, **extra):
            results.append(
                dict(
                    id=key,
                    from_name=name,
                    to_name="photo",
                    type=CONTROLS[name],
                    value=value,
                    **extra,
                )
            )

        add(
            "box",
            dict(
                x=r.box[0] * 100 / width,
                y=r.box[1] * 100 / height,
                width=r.width * 100 / width,
                height=r.height * 100 / height,
                rotation=0,
                rectanglelabels=[r.kind],
            ),
            original_width=width,
            original_height=height,
            image_rotation=0,
        )
        if r.kind != "table":
            add("readability", {"choices": [r.readability]})
            for name, text in (("text", r.text), ("row", r.row_id), ("basis_ref", r.basis_id)):
                if text:
                    add(name, {"text": [text]})
    return results


def _one(values):
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], str):
        raise ValueError("每个区域控制只允许一个值")
    return values[0]


def decode(image_id, results, width, height):
    groups = {}
    for result in results:
        key = safe_id(result.get("id"))
        name = result.get("from_name")
        if (
            result.get("to_name") != "photo"
            or name not in CONTROLS
            or result.get("type") != CONTROLS[name]
        ):
            raise ValueError("控件与项目版本不符")
        row = groups.setdefault(key, {})
        if name in row:
            raise ValueError("同一区域控件重复")
        data = result["value"]
        if name == "box":
            if (
                result.get("original_width") != width
                or result.get("original_height") != height
                or result.get("image_rotation", 0) != 0
                or data.get("rotation", 0) != 0
            ):
                raise ValueError("图片方向或尺寸不符")
            a, b, w, h = (data[k] for k in ("x", "y", "width", "height"))
            if not all(type(i) in (float, int) and math.isfinite(i) for i in (a, b, w, h)):
                raise ValueError("非法坐标")
            if min(a, b) < 0 or min(w, h) <= 0 or a + w > 100.000001 or b + h > 100.000001:
                raise ValueError("百分比框越界")
            box = (
                a * width / 100,
                b * height / 100,
                min(width, (a + w) * width / 100),
                min(height, (b + h) * height / 100),
            )
            row["box"] = tuple(round(c, 6) for c in box)
            row["kind"] = _one(data["rectanglelabels"])
        else:
            row[name] = _one(data["choices" if name == "readability" else "text"])
    regions = []
    for key, row in groups.items():
        if "box" not in row or row.get("kind") not in REGION_KINDS:
            raise ValueError("悬空区域或未知类别")
        regions.append(
            Region(
                image_id,
                key,
                row["kind"],
                row["box"],
                row.get("text", ""),
                row.get("readability", "readable"),
                row.get("row"),
                row.get("basis_ref"),
            )
        )
    return sorted(regions, key=lambda r: (r.y, r.x, r.region_id))
