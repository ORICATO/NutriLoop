"""Rebuild the M1 source audit. This entry point cannot assign splits or create labels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from itertools import combinations

from nutri.data.gallery import make_gallery
from nutri.data.inventory import AWS, DET, LAY, OUT, RESERVED, inventory
from nutri.data.off import INDEX_SHA, LOCK, read_lock, scan
from nutri.data.sources import LICENSE, audit_source
from nutri.train.supervise import atomic_json
from scripts.assets import INDEX, ROOT, sha

INSPECTION = ROOT / "configs/inspection.csv"
OFFICIAL = "https://registry.opendata.aws/openfoodfacts-images/"
NOTES = {
    DET: (
        "整表检测参考",
        "整表框",
        "需补计量基准、名称、含量、百分比和行列关系",
        "图片明确许可。外框随包提供前另核实",
    ),
    LAY: (
        "数值框和术语参考",
        "机器词框和数值实体",
        "需核对转写、名称、整表框、基准与行关系",
        "数据卡覆盖图片与标注。遵守署名和相同方式共享要求",
    ),
    AWS: (
        "中文包装候选",
        "商品原图和机器转写",
        "需复核图像范围、五类框、转写、行列及计量基准",
        "图像与原始 OCR 按来源页许可处理。不得当作人工真值",
    ),
}


def verify_inputs(objects, holdouts):
    if sha(objects) != "736d9fa3f9d0c50f9ac944a234430fe94a7ecb244552b8722766e60d8c6cbe61":
        raise ValueError("公开对象清单已经发生变化")
    if sha(holdouts) != "44d1d1868582fcc521c5206e0162b4910539cbf8d9454b87790e75305c39994d":
        raise ValueError("官方保留商品名单已经发生变化")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"不写空清单 {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def apply_inspection(rows, notes):
    wanted = {r["preview"]: r for r in rows if r.get("preview")}
    if len(wanted) != len(notes) or set(wanted) != {n["preview"] for n in notes}:
        raise ValueError("目视核查表未与抽样清单一一对应")
    for note in notes:
        r = wanted[note["preview"]]
        if r["uid"] != note["uid"] or not r["audit_viewed"] or r["reviewed"]:
            raise ValueError("抽样图像编号或审核状态错误")
        if note["scope"] not in {"package", "crop", "partial"}:
            raise ValueError("图像范围缺失")
        r.update(
            language=note["language"],
            scope=note["scope"],
            is_crop=note["scope"] == "crop",
            observation=note["observation"],
            disposition=note["disposition"],
        )


def references():
    result = []
    for rec in [*INDEX["sources"], dict(name=AWS, revision=INDEX_SHA)]:
        src = rec["name"]
        url = (
            OFFICIAL
            if src == AWS
            else f"https://huggingface.co/datasets/openfoodfacts/{src}/blob/{rec['revision']}/README.md"
        )
        for material in (
            ["原图", "整表框"]
            if src == DET
            else ["原图", "词框与原标注"]
            if src == LAY
            else ["原图", "机器转写"]
        ):
            uncertain = src == DET and material == "整表框"
            result.append(
                dict(
                    source_id=src,
                    revision=rec["revision"],
                    material=material,
                    supplier="Open Food Facts contributors",
                    source=url,
                    accessed="2026-12-16",
                    license="范围待核" if uncertain else "CC BY-SA 3.0",
                    license_url="" if uncertain else LICENSE,
                    local_scope="本地结构核查" if uncertain else "本地教学研究。保留来源和许可",
                    handoff="暂不随包提供"
                    if uncertain
                    else "有条件。保留署名、链接、许可和修改记录。改编材料按相同方式共享。核实隐私及其他权利",
                    supplied_in_git="否",
                    notes=NOTES[src][-1],
                )
            )
    result.append(
        dict(
            source_id="POIE",
            revision="not_downloaded",
            material="英文营养表裁剪与标注",
            supplier="CFAM authors",
            source="https://github.com/jfkuang/CFAM",
            accessed="2026-12-16",
            license="待核",
            license_url="",
            local_scope="仅核查论文和入口",
            handoff="不随包提供",
            supplied_in_git="否",
            notes="不能覆盖中文包装定位，未纳入本次数据",
        )
    )
    return result


def overlap(first, second):
    def indexed(rs):
        return {(r["product_group"], r["image_id"]): r for r in rs}

    a, b = indexed(first), indexed(second)
    keys = set(a) & set(b)
    return dict(
        common_groups=len({k[0] for k in a} & {k[0] for k in b}),
        common_image_ids=len(keys),
        same_file=sum(a[k]["sha256"] == b[k]["sha256"] for k in keys),
        same_pixels=sum(a[k]["pixel_sha256"] == b[k]["pixel_sha256"] for k in keys),
    )


def summary(rows, groups):
    by_source = {name: [t for t in rows if t["source_id"] == name] for name in NOTES}
    sources = {
        key: audit_source(key, items[0]["revision"], items) for key, items in by_source.items()
    }
    det, lay, aws = (by_source[n] for n in (DET, LAY, AWS))

    def count(data, key):
        return sum(bool(r.get(key)) for r in data)

    def histogram(data, key):
        return dict(sorted(Counter(r[key] for r in data).items()))

    fresh = [r for r in aws if not r["audit_viewed"] and not r["quarantined"]]
    preferred = [r for r in fresh if r["priority"]]
    viewed = [r for r in rows if r["preview"]]
    options = [r for r in aws if r["preview"]]
    listed = read_lock()
    result = dict(
        schema_version=1,
        stage="M1",
        formal_split_frozen=False,
        registered_for_training=0,
        human_reviewed=0,
        files=len(rows),
        distinct_products=len(set(r["product_group"] for r in rows)),
        distinct_sha256=len(set(r["sha256"] for r in rows)),
        distinct_pixels=len(set(r["pixel_sha256"] for r in rows)),
        exclusions_sha256=sha(RESERVED),
        objects_sha256=sha(LOCK),
        notes_sha256=sha(INSPECTION),
        sources=sources,
        duplicates=groups,
        excluded_records=count(rows, "quarantined"),
        cross_source={
            f"{a} + {b}": overlap(by_source[a], by_source[b]) for a, b in combinations(NOTES, 2)
        },
        detection=dict(
            tables_per_photo=histogram(det, "boxes"),
            invalid_boxes=sum(t["invalid_boxes"] for t in det),
            size_mismatch=count(det, "size_disagrees"),
        ),
        layout=dict(
            value_categories_per_image=histogram(lay, "nutrient_tags"),
            words=sum(t["boxes"] for t in lay),
            invalid_boxes=sum(t["invalid_boxes"] for t in lay),
            images_with_invalid_box=count(lay, "invalid_boxes"),
            han_hint=count(lay, "han"),
            five_chinese_signal=count(lay, "candidate"),
            source_checked=count(lay, "source_checked"),
            source_text_hint=count(lay, "text_only_hint"),
            source_no_table=count(lay, "no_table_hint"),
        ),
        raw_images=dict(
            ocr_keys=len(listed),
            http_status=histogram(listed, "status"),
            obtained=count(listed, "image"),
            bytes=sum(r["bytes"] for r in aws),
            matching_ocr_size=count(aws, "geometry_same"),
            unviewed=len(fresh),
            basis_and_nrv=sum(r["basis_hint"] and r["nrv_hint"] for r in fresh),
            packaging_context=count(fresh, "context_hint"),
            possible_multiple=count(fresh, "multiple_hint"),
            priority_images=len(preferred),
            priority_groups=len({r["duplicate_group"] for r in preferred}),
            priority_long_edge_ge_1000=sum(max(r["width"], r["height"]) >= 1000 for r in preferred),
        ),
        inspection=dict(
            seed=17,
            images=len(viewed),
            all_exposed_images=count(rows, "audit_viewed"),
            viewed_groups=len({t["duplicate_group"] for t in viewed}),
            per_source={
                key: histogram([r for r in viewed if r["source_id"] == key], "scope")
                for key in NOTES
            },
            aws_disposition=histogram(options, "disposition"),
            aws_hint_crosscheck=dict(
                single_and_priority=sum(
                    t["priority"] and t["disposition"] == "single" for t in options
                ),
                total_priority=count(options, "priority"),
                total_single=sum(t["disposition"] == "single" for t in options),
            ),
        ),
    )
    if len(viewed) != 40 or any(t["quarantined"] or not t["audit_viewed"] for t in viewed):
        raise ValueError("核查图数量或隔离状态不正确")
    return result


def export(rows):
    with INSPECTION.open(encoding="utf-8-sig") as f:
        apply_inspection(rows, list(csv.DictReader(f)))
    groups = json.loads((OUT / "duplicates.json").read_text())
    report = summary(rows, groups)
    atomic_json(OUT / "inventory.json", rows)
    atomic_json(OUT / "quality.json", report)
    write_csv(OUT / "rights.csv", references())
    records = []
    for key, s in report["sources"].items():
        use, labels, gap, _ = NOTES[key]
        records.append(
            dict(
                source_id=key,
                revision=s["revision"],
                origin="public",
                original_split="unsplit" if key == AWS else "train",
                acquisition="S3 官方公开对象" if key == AWS else "Hugging Face 固定训练分片",
                images=s["images"],
                product_groups=s["groups"],
                unique_pixels=s["unique_pixels"],
                excluded=s["reserved"],
                scope=json.dumps(s["scope"], ensure_ascii=False),
                language=json.dumps(s["language"], ensure_ascii=False),
                approved=s["approved_labels"],
                proposed_use=use,
                labels=labels,
                gaps=gap,
            )
        )
    write_csv(OUT / "sources.csv", records)
    cols = (
        "preview",
        "uid",
        "source_id",
        "product_group",
        "image_id",
        "width",
        "height",
        "scope",
        "language",
        "disposition",
        "observation",
        "invalid_boxes",
        "priority",
        "sha256",
        "url",
    )
    write_csv(
        OUT / "sample-review.csv",
        [
            {
                **{k: r.get(k, "") for k in cols},
                "reviewer": "AI目视初筛",
                "training_approved": False,
                "usage": "开发隔离",
            }
            for r in sorted(rows, key=lambda x: x["preview"])
            if r["preview"]
        ],
    )
    usable = [
        r for r in rows if r["source_id"] == AWS and not r["audit_viewed"] and not r["quarantined"]
    ]
    cols = (
        "uid",
        "product_group",
        "duplicate_group",
        "sha256",
        "width",
        "height",
        "basis_hint",
        "nrv_hint",
        "context_hint",
        "multiple_hint",
        "priority",
    )
    write_csv(
        OUT / "screening.csv",
        [
            {**{k: r[k] for k in cols}, "status": "待人工筛图", "assigned": False}
            for r in sorted(usable, key=lambda t: (not t["priority"], t["uid"]))
        ],
    )
    write_csv(
        OUT / "development-exclusions.csv",
        [
            dict(
                uid=r["uid"],
                product_group=r["product_group"],
                sha256=r["sha256"],
                pixel_sha256=r["pixel_sha256"],
                duplicate_group=r["duplicate_group"],
                reason="official_holdout" if r["quarantined"] else "development_only",
            )
            for r in rows
            if r["quarantined"] or r["audit_viewed"]
        ],
    )
    print("M1", report["files"], "images", report["duplicates"]["connected_groups"], "components")
    print("AWS", report["raw_images"])
    print("Inspection", report["inspection"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", action="store_true", help="本机生成已隔离的抽查预览")
    args = parser.parse_args()
    verify_inputs(LOCK, RESERVED)
    reserved = set(json.loads(RESERVED.read_text())["blocked_sha256"])
    scan(reserved, online=False, replay=True)
    rows = inventory()
    export(rows)
    if args.gallery:
        make_gallery(rows)


if __name__ == "__main__":
    main()
