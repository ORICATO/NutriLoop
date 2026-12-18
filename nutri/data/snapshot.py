"""Build immutable YOLO and PaddleOCR views from one validated region contract."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from nutri.data.intake import media_path, safe_id
from nutri.fields.parse import parse, same_line
from nutri.fields.types import REGION_KINDS, Region, Sample
from nutri.studio.client import digest
from scripts.assets import HOME, sha


@dataclass(frozen=True)
class Reviewed:
    sample: Sample
    regions: tuple[Region, ...]
    approval: dict | None


@dataclass(frozen=True)
class Snapshot:
    version: str
    root: Path
    stats: dict


def validate_regions(sample, regions):
    if sample.scope != "package" or sample.is_crop:
        raise ValueError("标签特写不得作为整包图")
    safe_id(sample.image_id)
    if len({r.region_id for r in regions}) != len(regions):
        raise ValueError("重复区域")
    tables = [r for r in regions if r.kind == "table"]
    headers = [r for r in regions if r.kind == "basis"]
    if len(tables) != 1 or len(headers) != 1:
        raise ValueError("首版仅支持一张整表，一个基准")
    table = tables[0]
    if table.readability != "readable":
        raise ValueError("整表区域无法核对")
    names = [r for r in regions if r.kind == "name"]
    mapping = {r.row_id: r for r in names}
    if not names or None in mapping or len(mapping) != len(names):
        raise ValueError("缺少名称行或行号重复")
    pairs = set()
    for r in regions:
        safe_id(r.region_id)
        if r.image_id != sample.image_id or r.box[2] > sample.width or r.box[3] > sample.height:
            raise ValueError("证据图像错误或越界")
        if r.kind != "table":
            if not (table.box[0] <= r.x <= table.box[2] and table.box[1] <= r.y <= table.box[3]):
                raise ValueError("文字框不在表中")
            if any(c in r.text for c in "\r\n\t\x00") or (
                r.readability == "readable" and not r.text.strip()
            ):
                raise ValueError("转写为空或含分隔符")
        if r.kind in ("name", "amount", "reference_pct"):
            safe_id(r.row_id)
            if (
                r.row_id not in mapping
                or r.basis_id != headers[0].region_id
                or (r.row_id, r.kind) in pairs
            ):
                raise ValueError("行号、基准悬空或同行重复")
            pairs.add((r.row_id, r.kind))
    # Independent reference annotations may be tilted or curved. Use the
    # manually assigned rows, checking column order instead of forcing the
    # ground truth to satisfy a horizontal model's matching heuristic.
    # Some packages wrap a single table into left/right panels with one
    # identical basis. Accept a split only across a completely clear gutter:
    # each panel has >= 2 rows and no name, amount or NRV crosses the gutter.
    panels = [set(mapping)]
    if sample.usage == "pool" and len(mapping) >= 4:
        extents = []
        for rid in mapping:
            group = [x for x in regions if x.row_id == rid]
            extents.append((min(x.box[0] for x in group), max(x.box[2] for x in group), rid))
        extents.sort()
        for cut in range(2, len(extents) - 1):
            if max(x[1] for x in extents[:cut]) < extents[cut][0]:
                panels = [{x[2] for x in extents[:cut]}, {x[2] for x in extents[cut:]}]
                break
    for kind in ("amount", "reference_pct"):
        column = sorted((r for r in regions if r.kind == kind), key=lambda r: mapping[r.row_id].y)
        for panel in panels:
            ordered = [r for r in column if r.row_id in panel]
            if any(a.y >= b.y for a, b in zip(ordered, ordered[1:])):
                raise ValueError(
                    "同行标记与上下顺序冲突，请检查"
                    + ("含量" if kind == "amount" else "百分比")
                    + "列"
                )
        if len(column) < 3 and any(not same_line(mapping[r.row_id], r) for r in column):
            raise ValueError("不足三行的零散框未与名称对齐")
    return parse(list(regions))


def verify_snapshot(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    body = {k: v for k, v in manifest.items() if k != "version"}
    if digest(body) != manifest.get("version") or folder.name != manifest["version"]:
        raise ValueError("快照摘要与目录名不符")
    files = {
        p.relative_to(folder).as_posix(): sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "manifest.json"
    }
    if files != manifest["files"]:
        raise ValueError("快照文件已变更")
    return manifest


def _write(parent, records, *, home, training):
    root = Path(home) / ("data/versions" if training else "audit/development")
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    by_id = {r.sample.image_id: r for r in records}
    if not records or len(by_id) != len(records):
        raise ValueError("空快照或图像重复")
    stats = {
        "images": len(records),
        "boxes": 0,
        "readable_texts": 0,
        "classes": dict.fromkeys(REGION_KINDS, 0),
        "sources": dict(Counter(r.sample.source_id for r in records)),
    }
    with tempfile.TemporaryDirectory(dir=root) as temp:
        out = Path(temp) / "build"
        for name in ("labels", "images", "ocr/crops"):
            (out / name).mkdir(parents=True, exist_ok=True)
        ocr = []
        fields = []
        details = []
        for uid, rec in sorted(by_id.items()):
            sample = rec.sample
            regions = sorted(rec.regions, key=lambda r: r.region_id)
            if training:
                # Cross-checked human row IDs are the reference, not an algorithm's guess.
                from nutri.studio.reference import truth

                values = truth(sample, regions)
            else:
                values = validate_regions(sample, regions)
            src = media_path(home, sample)
            if not src.is_file() or sha(src) != sample.sanitized_sha256:
                raise ValueError("脱敏副本不存在或不一致")
            (out / "images" / (uid + ".png")).write_bytes(src.read_bytes())
            yolo = []
            with Image.open(src) as im:
                w, h = im.size
                if (w, h) != (sample.width, sample.height):
                    raise ValueError("尺寸变化")
                for r in regions:
                    # xyxy -> centre/size. Labels retain unreadable regions for detection.
                    yolo.append(
                        f"{REGION_KINDS.index(r.kind)} {r.x / w:.10f} {r.y / h:.10f} {r.width / w:.10f} {r.height / h:.10f}\n"
                    )
                    stats["boxes"] += 1
                    stats["classes"][r.kind] += 1
                    if r.kind == "table" or r.readability != "readable":
                        continue
                    a, b, c, d = r.box
                    box = (math.floor(a), math.floor(b), math.ceil(c), math.ceil(d))
                    path = f"ocr/crops/{uid}--{r.region_id}.png"
                    im.crop(box).save(out / path)
                    ocr.append(path + "\t" + r.text + "\n")
                    stats["readable_texts"] += 1
            (out / "labels" / (uid + ".txt")).write_text("".join(yolo), encoding="utf-8")
            fields.extend(v.as_record() for v in values)
            details.append(asdict(Reviewed(sample, tuple(regions), rec.approval)))
        (out / "rec_train.txt").write_text("".join(ocr), encoding="utf-8")
        for name, rows in [("fields", fields), ("annotations", details)]:
            (out / (name + ".jsonl")).write_text(
                "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8",
            )
        body = dict(
            schema=1,
            parent=parent,
            training_eligible=training,
            scope="training" if training else "isolated_diagnostic",
            ids=sorted(by_id),
            stats=stats,
            classes=list(REGION_KINDS),
            files={
                p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        )
        version = digest(body)
        (out / "manifest.json").write_text(
            json.dumps({**body, "version": version}, indent=2, ensure_ascii=False) + "\n"
        )
        dest = root / version
        if not dest.exists():
            os.rename(out, dest)
        verify_snapshot(dest)
    return Snapshot(version, dest, stats)


def build_diagnostic(reviewed, *, home=HOME):
    records = list(reviewed)
    if any(r.sample.usage != "development" or r.approval for r in records):
        raise ValueError("只允许明确的开发样例")
    return _write(None, records, home=home, training=False)


def build_snapshot(parent, reviewed, selected_ids, *, home=HOME) -> Snapshot:
    records = list(reviewed)
    ids = [r.sample.image_id for r in records]
    if sorted(ids) != sorted(selected_ids) or len(set(ids)) != len(ids) or not ids:
        raise ValueError("入选集合错误")
    for record in records:
        if record.sample.usage not in {"cold", "pool"} or not record.approval:
            raise ValueError("禁止保留样本或未经独立复核的标注")
    from nutri.data.freeze import verify_training_selection

    verify_training_selection(Path(home), records, parent)
    return _write(parent, records, home=home, training=True)
