"""Supplementary, model-blind reference pass on previously unused public products.

This module never imports model inference. It has no access to the official test
images or answers. All item-level material is stored outside the Git repository.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import unicodedata
from collections import Counter
from decimal import Decimal

from nutri.data.freeze import part
from nutri.data.intake import clean_picture, store_bytes
from nutri.data.off import checked_bytes, key_path, ocr_response
from nutri.experiment.select import ticket
from nutri.fields.parse import parse_basis
from nutri.fields.types import NUTRIENTS, Field
from nutri.studio.client import digest
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require

SPEC = ROOT / "docs/M9-未入组商品补充核验.md"
EXTRA = HOME / "m9/private/unseen-v1"
DATA = HOME / "data/sources/off-aws"
TARGET = 80
EXCLUSIONS = {"crop", "multiple", "missing", "foreign", "blur", "private", "basis", "layout"}
KEYS = ("uid", "product_group", "duplicate_group", "pixel_sha256", "sha256")


def eligible(rows, previous, seen):
    blocked = {k: {p[k] for p in previous} for k in KEYS}
    fingerprints = [int(p["phash"], 16) for p in previous]
    accepted = []
    for r in sorted(rows, key=lambda x: ticket("m9-unseen-1", x["product_group"], x["uid"])):
        if (
            r["source_id"] != "off-aws"
            or r["uid"] in seen
            or r["quarantined"]
            or r["audit_viewed"]
            or r["official_holdout"]
            or any(r[k] in blocked[k] for k in KEYS)
        ):
            continue
        signature = int(r["phash"], 16)
        if any((v ^ signature).bit_count() <= 6 for v in fingerprints):
            continue
        accepted.append(r)
        fingerprints.append(signature)
        for k in KEYS:
            blocked[k].add(r[k])
    return accepted


def freeze(path, obj):
    store_bytes(
        path,
        json.dumps(
            obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode(),
    )


def make_manifest():
    source = ROOT / "evidence/m1"
    path = source / "screening.csv"
    require(
        sha(path) == json.loads((source / "milestones.json").read_bytes())["snapshot"][path.name],
        "M1 候选清单已变",
    )
    with path.open(encoding="utf-8-sig") as f:
        screen = {r["uid"]: r for r in csv.DictReader(f)}
    inventory = json.loads((HOME / "audit/inventory.json").read_bytes())
    rows = {r["uid"]: r for r in inventory if r["source_id"] == "off-aws"}
    require(
        len(screen) == 572
        and len(rows) == 592
        and all(
            all(rows[u][k] == item[k] for k in ("sha256", "product_group", "duplicate_group"))
            for u, item in screen.items()
        ),
        "公开商品身份不一致",
    )
    dbfile = HOME / "m2/private/screen.db"
    with sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True) as db:
        seen = {r[0] for r in db.execute("SELECT DISTINCT uid FROM events")}
    seen.update(json.loads((ROOT / "configs/m2-discussed.json").read_bytes())["cold_only"])
    roles = ("cold", "pool", "timing", "demo", "validation", "test")
    prior = [r for role in roles for r in part(HOME / "m2/private/frozen", role)]
    require(
        len(prior) == 240
        and all(rows[r["image_id"]]["product_group"] == r["product_group"] for r in prior),
        "原商品分组身份不符",
    )
    seen.update(r["image_id"] for r in prior)
    blocked = [r for u, r in rows.items() if u not in screen or u in seen]
    order = eligible([rows[u] for u in screen], blocked, seen)
    require(len(order) >= TARGET, "未入组候选不足")
    manifest = dict(
        spec=sha(SPEC),
        target=TARGET,
        screen=sha(path),
        reviewed=len(seen),
        prior=len(prior),
        order=[{k: r[k] for k in (*KEYS, "ocr_key", "ocr_sha256", "phash")} for r in order],
    )
    freeze(EXTRA / "order.json", manifest)
    return manifest


def image_bytes(item):
    return checked_bytes(
        key_path(DATA, item["ocr_key"].replace(".json.gz", ".jpg")), item["sha256"]
    )


def original_ocr(item):
    return ocr_response(checked_bytes(key_path(DATA, item["ocr_key"]), item["ocr_sha256"]))


def parse_line(line):
    """Independent visual readings. G/M are per 100 g or mL, S25g is a measured serving."""
    tokens = line.split()
    require(len(tokens) >= 3 and tokens[0].isdigit() and int(tokens[0]) > 0, "行号无效")
    index = int(tokens[0])
    if tokens[1] == "skip":
        require(len(tokens) == 3 and tokens[2] in EXCLUSIONS, "排除原因未登记")
        return dict(index=index, skip=tokens[2])
    require(len(tokens) == 8 and tokens[1] in ("0", "1", "2", "3"), "图片方向或五项数值不全")
    basis = tokens[2]
    require(
        basis in ("G", "M")
        or re.fullmatch(r"S\d+(?:\.\d+)?(?:g|ml)", basis)
        and parse_basis("每份" + basis[1:]),
        "计量基准无效",
    )
    values = []
    for token in tokens[3:]:
        m = re.fullmatch(r"([=<>≤≥]?)(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", token)
        require(m, "含量与参考百分比需逐项完整记录")
        values.append([m[1] or "=", m[2], m[3]])
    return dict(index=index, turns=int(tokens[1]), basis=basis, values=values)


def as_fields(uid, row):
    b = row["basis"]
    basis = parse_basis({"G": "每100克", "M": "每100毫升"}.get(b, "每份" + b[1:]))
    require(basis and len(row["values"]) == 5, "参考未核对")
    return [
        Field(uid, k, basis, op, Decimal(num), unit, Decimal(pct), "ok", "ok")
        for k, unit, (op, num, pct) in zip(
            NUTRIENTS, ("kJ", "g", "g", "g", "mg"), row["values"], strict=True
        )
    ]


def readings(text, size, goal=TARGET, *, partial=False):
    entries = [parse_line(s) for s in text.splitlines() if s.strip()]
    count = 0
    for i, x in enumerate(entries, 1):
        require(i == x["index"] and i <= size and count < goal, "读数顺序跳跃、重复或超过预定终点")
        count += int("skip" not in x)
    if not partial:
        require(count > 0 and (count == goal or len(entries) == size), "尚未完成预定筛选")
    return entries


def crosscheck(row, text):
    """Compare number multiplicity only. Printed layout and units still require visual inspection."""
    clean = unicodedata.normalize("NFKC", text)
    observed = Counter(Decimal(x) for x in re.findall(r"\d+(?:\.\d+)?", clean))
    values = Counter(Decimal(v) for item in row["values"] for v in item[1:])
    return [str(v) for v in (values - observed).elements()]


def review(manifest, *, lock):
    text = (EXTRA / "readings.txt").read_text(encoding="utf8")
    entries = readings(text, len(manifest["order"]), partial=not lock)
    checked = {}
    exclusions = Counter()
    for r in entries:
        index = r["index"]
        if "skip" in r:
            exclusions[r["skip"]] += 1
            continue
        item = manifest["order"][index - 1]
        missing = crosscheck(r, original_ocr(item)["fullTextAnnotation"]["text"])
        if missing:
            checked[str(index)] = missing
    print(
        "positions",
        len(entries),
        "included",
        len(entries) - sum(exclusions.values()),
        "exclusions",
        exclusions,
        "numeric review",
        checked,
    )
    if not lock:
        return
    repeated = json.loads((EXTRA / "repeat.json").read_bytes()) if checked else {}
    require(
        set(repeated) == set(checked)
        and all(parse_line(repeated[k]) == entries[int(k) - 1] for k in repeated),
        "需再次目视核对全部数字不一致项",
    )
    assets = {}
    for r in entries:
        if "skip" in r:
            continue
        item = manifest["order"][r["index"] - 1]
        path = EXTRA / "images" / f"{r['index']:03d}.png"
        with clean_picture(image_bytes(item), turns=r["turns"]) as picture:
            from io import BytesIO

            output = BytesIO()
            picture.save(output, format="PNG", compress_level=2)
        store_bytes(path, output.getvalue())
        assets[str(r["index"])] = sha(path)
    body = dict(
        scope="unused_public_ai_reading",
        human_verified=False,
        study=digest(manifest),
        entries=entries,
        assets=assets,
        exclusions=dict(exclusions),
        repeat=sorted(checked),
        code=sha(ROOT / "scripts/m9_unseen.py"),
    )
    freeze(EXTRA / "locked.json", dict(body, signature=digest(body)))
    print("references locked", digest(body))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "check", "lock"))
    args = p.parse_args()
    manifest = make_manifest()
    print("public candidates", len(manifest["order"]), digest(manifest))
    if args.action != "plan":
        review(manifest, lock=args.action == "lock")


if __name__ == "__main__":
    main()
