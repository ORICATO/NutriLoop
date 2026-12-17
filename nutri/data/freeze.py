"""Materialize each role in a private tree. Only selected approved training images can leave it."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from nutri.data.intake import ingest, media_path, store_bytes
from nutri.data.split import PROFILES, assert_disjoint, partition, representatives
from nutri.fields.types import Sample
from nutri.studio.client import digest
from nutri.train.supervise import atomic_json
from scripts.assets import ROOT, sha


def partition_summary(queue, profile):
    target = sum(PROFILES[profile].values())
    chosen = queue.approved()
    rows = list(representatives(chosen))
    return dict(
        profile=profile,
        target=target,
        screened=queue.summary(),
        eligible=len(rows),
        remaining=max(0, target - len(rows)),
        ready=len(rows) >= target,
        imaging=dict(Counter(r["condition"] for r in rows)),
        conflicts=len(chosen) - len(rows),
    )


def _read(path):
    if not path.is_file():
        raise ValueError("缺少冻结文件，请先核对人工筛查和分区")
    return json.loads(path.read_text())


def part(folder, role):
    if role not in PROFILES["public240"]:
        raise ValueError("未知分区")
    return _read(folder / "parts" / (role + ".json"))["samples"]


def check_frozen(folder, *, verify_files=True):
    info = _read(folder / "manifest.json")
    if info.get("version") != digest({k: v for k, v in info.items() if k != "version"}):
        raise ValueError("冻结清单已变化")
    if info["profile"] not in PROFILES or info["counts"] != PROFILES[info["profile"]]:
        raise ValueError("配额变动")
    partitions = {}
    for use, count in info["counts"].items():
        f = folder / "parts" / f"{use}.json"
        if not f.is_file() or sha(f) != info["hashes"][use]:
            raise ValueError("分区文件或摘要异常")
        data = part(folder, use)
        if len(data) != count or any(r["usage"] != use or r["scope"] != "package" for r in data):
            raise ValueError("样本数量或身份错误")
        if verify_files:
            for r in data:
                sample = sample_from(r)
                path = media_path(folder / use, sample)
                if not path.is_file() or sha(path) != sample.sanitized_sha256:
                    raise ValueError("冻结图片变动")
        partitions[use] = data
    allrows = [r for rows in partitions.values() for r in rows]
    if any(
        len({r[k] for r in allrows}) != info["groups"]
        for k in ("image_id", "product_group", "sha256", "sanitized_sha256")
    ):
        raise ValueError("代表图或商品重复")
    assert_disjoint(partitions)
    return info


def sample_from(row):
    return Sample(**{k: row[k] for k in Sample.__dataclass_fields__})


def freeze(queue, profile, seed):
    """Fail closed on insufficient votes. Write the entire successful freeze by one directory rename."""
    base = queue.path.parent
    dest = base / "frozen"
    with queue.db() as db:
        db.execute("BEGIN IMMEDIATE")
        if (dest / "manifest.json").exists():
            result = check_frozen(dest)
            if result["profile"] != profile or result["seed"] != seed:
                raise ValueError("分区已冻结，不允许改种子或配额")
            return result
        data = partition(queue.approved(), PROFILES[profile], seed)
        with tempfile.TemporaryDirectory(dir=base) as scratch:
            folder = Path(scratch) / "parts-build"
            counts = {}
            condition = {}
            hashes = {}
            for use, items in data.items():
                samples = []
                for row in items:
                    sample = ingest(
                        row["path"], dict(row, image_id=row["uid"]), row["masks"], home=folder / use
                    )
                    # No public OCR results or reference answers enter this manifest.
                    samples.append(
                        dict(
                            **asdict(sample),
                            condition=row["condition"],
                            layout="single",
                            duplicate_group=row["duplicate_group"],
                            pixel_sha256=row["pixel_sha256"],
                            screened_by=row["vote"]["operator"],
                            event=row["vote"]["seq"],
                            turns=row["turns"],
                            masks=row["masks"],
                            is_crop=False,
                        )
                    )
                counts[use] = len(samples)
                condition[use] = dict(Counter(t["condition"] for t in samples))
                record = folder / "parts" / (use + ".json")
                atomic_json(record, dict(usage=use, samples=samples))
                hashes[use] = sha(record)
            body = dict(
                profile=profile,
                seed=seed,
                groups=sum(counts.values()),
                counts=counts,
                hashes=hashes,
                cold_only_ids=sorted(
                    set(json.loads((ROOT / "configs/m2-discussed.json").read_text())["cold_only"])
                    & {r["uid"] for r in data["cold"]}
                ),
                language={"zh": sum(counts.values())},
                conditions=condition,
                sources=dict(Counter(r["source_id"] for items in data.values() for r in items)),
                split_rule="source/language/layout/condition; group disjoint; no selection by OCR score",
                readable_by_screeners=sum(counts.values()),
                reference_state="separate",
                training_authorized=False,
            )
            atomic_json(folder / "manifest.json", dict(body, version=digest(body)))
            result = check_frozen(folder)
            os.rename(folder, dest)
            return result


def verify_training_selection(home, records, parent):
    """Never infer training eligibility from request flags or editable role names."""
    root = home / "m2/private/frozen"
    ver = check_frozen(root, verify_files=False)["version"]
    known = {r["image_id"]: r for role in ("cold", "pool") for r in part(root, role)}
    if parent is not None:
        from nutri.data.snapshot import verify_snapshot

        if (
            not isinstance(parent, str)
            or len(parent) != 64
            or not all(c in "0123456789abcdef" for c in parent)
        ):
            raise ValueError("无效父版本")
        parent_data = verify_snapshot(home / "data/versions" / parent)
        if not parent_data["training_eligible"] or not set(parent_data["ids"]) <= set(
            r.sample.image_id for r in records
        ):
            raise ValueError("父训练集并非当前累计子集")
    ready = []
    for item in records:
        uid = item.sample.image_id
        if uid not in known or sample_from(known[uid]) != item.sample:
            raise ValueError("未通过真实分区和图片身份核验")
        authority = _read(home / "m2/private/approvals" / ver / (uid + ".json"))
        if (
            not authority
            or authority != item.approval
            or authority.get("decision") != "approved"
            or not authority.get("operator")
            or not authority.get("reviewer")
            or authority["operator"] == authority["reviewer"]
            or authority.get("split") != ver
            or authority.get("usage") != item.sample.usage
            or authority.get("regions_sha256") != digest([asdict(r) for r in item.regions])
        ):
            raise ValueError("复核记录、版本或区域摘要不匹配")
        image = media_path(root / item.sample.usage, item.sample)
        if sha(image) != item.sample.sanitized_sha256:
            raise ValueError("图片摘要不符")
        ready.append((item.sample, image))
    for sample, image in ready:
        store_bytes(media_path(home, sample), image.read_bytes())
