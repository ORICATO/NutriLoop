"""Deterministic inventory. Decoding, hash comparisons and OCR hints are not annotations."""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from nutri.data.off import (
    BASE,
    DATA,
    INDEX_SHA,
    checked_bytes,
    key_path,
    ocr_response,
    product,
    read_lock,
    screen,
)
from nutri.data.sources import (
    LICENSE,
    layout_box,
    normalize_product,
    product_hash,
    table_box,
)
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, INDEX, ROOT, shards, validate

cv2.setNumThreads(1)
DET, LAY = [s["name"] for s in INDEX["sources"]]
AWS = "off-aws"
OUT = HOME / "audit"
RESERVED = ROOT / "evidence/m1/official-exclusions.json"
COMMON = dict(
    license_url=LICENSE,
    scope="unknown",
    is_crop=None,
    reviewed=False,
    audit_viewed=False,
    language="unverified",
)


def perceptual_hash(im):
    """Use the same upright, decoded pixels for intake checks and the offline inventory."""
    g = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    dct = cv2.dct(np.asarray(g, dtype=np.float32))[:8, :8].copy()
    dct[0, 0] = 0
    return np.packbits(dct > np.median(dct)).tobytes().hex()


def describe(raw):
    """Match renamed files, exact decoded RGB, and 64-bit pHash (screening only)."""
    with Image.open(io.BytesIO(raw)) as image:
        stored = image.size
        orientation = image.getexif().get(274, 1)
        im = ImageOps.exif_transpose(image).convert("RGB")
        digest = hashlib.sha256(f"{im.width}x{im.height}:RGB:".encode())
        digest.update(im.tobytes())
        fingerprint = perceptual_hash(im)
        return dict(
            sha256=hashlib.sha256(raw).hexdigest(),
            pixel_sha256=digest.hexdigest(),
            phash=fingerprint,
            width=im.width,
            height=im.height,
            stored_size=list(stored),
            orientation=orientation,
            bytes=len(raw),
        )


def layout_summary(row, names):
    def value_type(tag):
        return next(
            (
                kind
                for kind, pattern in {
                    "energy": r"ENERGY",
                    "protein": r"PROTEIN",
                    "fat": r"^B-FAT_",
                    "carb": r"CARBOHYDRATE",
                    "sodium": r"SODIUM",
                }.items()
                if re.search(pattern, tag)
            ),
            None,
        )

    if not len(row["tokens"]) == len(row["bboxes"]) == len(row["ner_tags"]):
        raise ValueError("词元、框和语义标签未对齐")
    invalid = 0
    for box in row["bboxes"]:
        try:
            layout_box(box, 1, 1)
        except ValueError:
            invalid += 1
    labels = {value_type(names[i]) for i in row["ner_tags"] if names[i].startswith("B-")} - {None}
    info = screen("".join(row["tokens"]))
    meta = row["meta"]
    return dict(
        **info,
        invalid_boxes=invalid,
        boxes=len(row["bboxes"]),
        nutrient_tags=len(labels),
        source_checked=bool(meta.get("checked")),
        text_only_hint=bool(meta.get("nutrition_text")),
        no_table_hint=bool(meta.get("no_nutrition_table")),
        usda_hint=bool(meta.get("usda_table")),
        reviewed=False,
    )


def hf_record(obj, names, source, rev, index, excluded):
    meta = obj["meta"]
    code = str(meta["barcode"])
    num = str(meta.get("off_image_id", meta.get("image_id")))
    if not code or not code.isdigit() or not num.isdigit():
        raise ValueError((source, index, code, num))
    desc = describe(obj["image"]["bytes"])
    record = dict(
        **COMMON,
        **desc,
        source_id=source,
        revision=rev,
        image_id=num,
        source_split="train",
        product_group=normalize_product(code),
        official_holdout=product_hash(code) in excluded,
        uid=f"{'D' if source == DET else 'L'}{index:04d}",
        url=meta["image_url"],
        original_barcode=code,
    )
    if source == DET:
        boxes = obj["objects"]["bbox"]
        invalid = 0
        areas = []
        for b in boxes:
            try:
                x0, y0, x1, y1 = table_box(b, 1, 1)
            except ValueError:
                invalid += 1
            else:
                areas.append((x1 - x0) * (y1 - y0))
        record.update(
            boxes=len(boxes),
            invalid_boxes=invalid,
            max_area=max(areas, default=0.0),
            size_disagrees=desc["stored_size"] != [obj["width"], obj["height"]],
            label_origin="source_table",
        )
    else:
        if meta.get("split", "train") != "train":
            raise ValueError("字段分片与元数据不符")
        record.update(layout_summary(obj, names), label_origin="source_value_machine_text")
    return record


def hf_batches():
    counts = Counter()
    for entry in shards():
        file = HOME / entry["path"]
        if not validate(file, entry):
            raise ValueError(f"分片不匹配 {file.name}")
        source, rev = entry["path"].split("/")[2:4]
        p = pq.ParquetFile(file)
        features = json.loads(p.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        names = features["ner_tags"]["feature"]["names"] if source == LAY else None
        for batch in p.iter_batches(batch_size=16):
            items = batch.to_pylist()
            yield source, rev, names, counts[source], items
            counts[source] += len(items)
    if counts != {s["name"]: s["rows"] for s in INDEX["sources"]}:
        raise ValueError(f"分片计数异常 {counts}")


def hf_inventory(excluded):
    records = []
    with ThreadPoolExecutor(3) as pool:
        for source, rev, names, start, rows in hf_batches():
            jobs = [
                pool.submit(hf_record, obj, names, source, rev, start + i, excluded)
                for i, obj in enumerate(rows)
            ]
            records.extend(j.result() for j in jobs)
            if len(records) % 400 == 0 or len(records) == 1083:
                print("decoded", len(records), flush=True)
    return records


def aws_record(job, excluded):
    i, item = job
    if not item["image"]:
        return None
    key = item["key"]
    code = product(key)
    num = key.split("/")[-1].split(".")[0]
    photo = key.replace(".json.gz", ".jpg")
    resp = ocr_response(checked_bytes(key_path(DATA, key), item["ocr"]))
    hints = screen(resp.get("fullTextAnnotation", {}).get("text", ""))
    if not hints["candidate"] or product_hash(code) in excluded:
        raise ValueError("发现与冻结筛选不符的记录")
    desc = describe(checked_bytes(key_path(DATA, photo), item["image"]))
    pages = resp["fullTextAnnotation"].get("pages", [])
    size = [pages[0].get(k) for k in ("width", "height")] if pages else [0, 0]
    return dict(
        **COMMON,
        **desc,
        **hints,
        source_id=AWS,
        revision=INDEX_SHA,
        image_id=num,
        source_split="unsplit",
        product_group=normalize_product(code),
        official_holdout=False,
        uid=f"A{i:04d}",
        url=BASE + photo,
        original_barcode=code,
        ocr_key=key,
        ocr_sha256=item["ocr"],
        label_origin="machine",
        ocr_size=size,
        geometry_same=size == [desc["width"], desc["height"]] and desc["orientation"] == 1,
        words=max(0, len(resp.get("textAnnotations", [])) - 1),
    )


def aws_inventory(excluded):
    with ThreadPoolExecutor(3) as pool:
        results = pool.map(lambda job: aws_record(job, excluded), enumerate(read_lock(), 1))
        return [r for r in results if r]


def duplicates(rows):
    """Conservative connected components, including transitive near matches."""
    parent = list(range(len(rows)))

    def leader(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        left, right = leader(a), leader(b)
        parent[max(left, right)] = min(left, right)

    seen = {}
    near = []
    hashes = []
    for i, r in enumerate(rows):
        for kind, key in (
            ("product", normalize_product(r["product_group"])),
            ("pixels", r["pixel_sha256"]),
            ("file", r["sha256"]),
        ):
            join(i, seen.setdefault((kind, key), i))
        sig = int(r["phash"], 16)
        for j, other in enumerate(hashes):
            dist = (sig ^ other).bit_count()
            if dist <= 6:
                if leader(i) != leader(j):
                    near.append([rows[j].get("uid", str(j)), r.get("uid", str(i)), dist])
                join(i, j)
        hashes.append(sig)
    rejected = {leader(i) for i, r in enumerate(rows) if r.get("official_holdout")}
    for i, r in enumerate(rows):
        r.update(
            duplicate_group=rows[leader(i)].get("uid", str(leader(i))),
            quarantined=leader(i) in rejected,
        )
    return dict(
        connected_groups=len({leader(i) for i in range(len(rows))}),
        near_links=near,
        phash_max_hamming=6,
        quarantined_components=len(rejected),
    )


def preview(rows):
    """View only an explicit, repeatable development subsample. No blind answers."""
    selected = {}
    seen = set()

    def take(source, count, prefix, han=None):
        pool = sorted(
            (
                r
                for r in rows
                if r["source_id"] == source
                and not r.get("quarantined")
                and (han is None or r.get("han") == han)
            ),
            key=lambda r: r["uid"],
        )
        random.Random(17).shuffle(pool)
        j = 0
        for r in pool:
            if r["duplicate_group"] in seen:
                continue
            seen.add(r["duplicate_group"])
            j += 1
            selected[r["uid"]] = f"{prefix}{j:02d}"
            if j == count:
                break

    take(DET, 10, "D")
    take(LAY, 5, "H", True)
    take(LAY, 5, "L", False)
    take(AWS, 20, "A")
    return selected


def inventory(*, reuse_hf=False):
    blocked = set(json.loads(RESERVED.read_text())["blocked_sha256"])
    rows = json.loads((OUT / "hf-rows.json").read_text()) if reuse_hf else hf_inventory(blocked)
    if len(rows) != sum(s["rows"] for s in INDEX["sources"]):
        raise ValueError("HF 计数错误")
    rows.extend(aws_inventory(blocked))
    groups = duplicates(rows)
    viewed = preview(rows)
    components = {r["duplicate_group"] for r in rows if r["uid"] in viewed}
    for r in rows:
        r["preview"] = viewed.get(r["uid"], "")
        r["audit_viewed"] = r["duplicate_group"] in components
    atomic_json(OUT / "inventory.json", rows)
    atomic_json(OUT / "duplicates.json", groups)
    return rows


def collect():
    blocked = set(json.loads(RESERVED.read_text())["blocked_sha256"])
    hf = hf_inventory(blocked)
    atomic_json(OUT / "hf-rows.json", hf)
    print("HF complete", len(hf))


if __name__ == "__main__":
    collect()
