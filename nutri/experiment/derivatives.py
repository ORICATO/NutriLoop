"""Audit both training formats against the exact reviewed sample and its image pixels.

The caller has already verified every manifest hash. Reuse a pixel check only when the
image, annotations and every derived file are byte-identical across all occurrences.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict

from PIL import Image

from nutri.fields.types import REGION_KINDS
from nutri.studio.client import digest
from nutri.studio.reference import truth


def verify_derivatives(folder, manifest, approved, seen, *, check_fields=True):
    if (manifest["scope"] == "training" and not check_fields) or manifest["scope"] not in {
        "training",
        "isolated_diagnostic",
    }:
        raise ValueError("训练资料必须核对所有字段")
    annotations = [
        json.loads(line) for line in (folder / "annotations.jsonl").read_text().splitlines()
    ]
    ids = manifest["ids"]
    if len(annotations) != len(ids) or not set(ids) <= set(approved):
        raise ValueError("快照标注名单不匹配")
    texts = []
    fields = []
    classes = Counter()
    allowed = {"annotations.jsonl", "fields.jsonl", "rec_train.txt"}
    for uid, details in zip(ids, annotations, strict=True):
        item = approved[uid]
        sample = item.sample
        regions = sorted(item.regions, key=lambda r: r.region_id)
        original = dict(
            sample=asdict(sample), regions=[asdict(r) for r in regions], approval=item.approval
        )
        if uid != sample.image_id or digest(details) != digest(original):
            raise ValueError("标注或复核人不对应原稿")
        if check_fields:
            fields.extend(f.as_record() for f in truth(sample, regions))
        photo = f"images/{uid}.png"
        label = f"labels/{uid}.txt"
        allowed.update((photo, label))
        lines = (folder / label).read_text().splitlines()
        if len(lines) != len(regions) or manifest["files"][photo] != sample.sanitized_sha256:
            raise ValueError("图片或标注行数不符")
        crops = {}
        for line, r in zip(lines, regions, strict=True):
            cls, *v = line.split()
            classes[r.kind] += 1
            if cls != str(REGION_KINDS.index(r.kind)) or len(v) != 4:
                raise ValueError("YOLO 标签类别或列数不符")
            x, y, w, h = map(float, v)
            # Independently undo normalization and center coordinates.
            restored = (
                (x - w / 2) * sample.width,
                (y - h / 2) * sample.height,
                (x + w / 2) * sample.width,
                (y + h / 2) * sample.height,
            )
            if not all(
                math.isfinite(a) and abs(a - b) < 1e-5 for a, b in zip(restored, r.box, strict=True)
            ):
                raise ValueError("YOLO 还原像素框不符")
            if r.kind == "table" or r.readability != "readable":
                continue
            rel = f"ocr/crops/{uid}--{r.region_id}.png"
            allowed.add(rel)
            texts.append(rel + "\t" + r.text)
            a, b, c, d = r.box
            crops[rel] = (math.floor(a), math.floor(b), math.ceil(c), math.ceil(d))
        evidence = digest([original, {k: manifest["files"][k] for k in [photo, label, *crops]}])
        if uid in seen:
            if seen[uid] != evidence:
                raise ValueError("共享图片的派生内容不一致")
            continue
        with Image.open(folder / photo) as im:
            if im.size != (sample.width, sample.height):
                raise ValueError("原图尺寸有变动")
            for rel, rect in crops.items():
                with Image.open(folder / rel) as actual:
                    ref = im.crop(rect)
                    if (
                        ref.size != actual.size
                        or ref.mode != actual.mode
                        or actual.tobytes() != ref.tobytes()
                    ):
                        raise ValueError("OCR 图块与原图像素不符")
        seen[uid] = evidence
    if (
        set(manifest["files"]) != allowed
        or (folder / "rec_train.txt").read_text().splitlines() != texts
    ):
        raise ValueError("训练文件集合或 OCR 图块对应文字不符")
    if check_fields and digest(
        [json.loads(s) for s in (folder / "fields.jsonl").read_text().splitlines()]
    ) != digest(fields):
        raise ValueError("训练真值与确认内容不符")
    stats = manifest["stats"]
    if (
        stats["readable_texts"] != len(texts)
        or stats["boxes"] != sum(classes.values())
        or Counter(stats["classes"]) != classes
        or stats["images"] != len(ids)
        or Counter(stats["sources"]) != Counter(approved[u].sample.source_id for u in ids)
    ):
        raise ValueError("训练快照统计不实")
    return dict(
        checked_images=len(ids),
        checked_boxes=sum(classes.values()),
        checked_texts=len(texts),
        dataset=manifest["version"],
        content_digest=digest({uid: seen[uid] for uid in ids}),
    )
