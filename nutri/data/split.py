"""Only exclusion and cross-partition checks. No split is assigned during M1."""

from .sources import normalize_product


def assert_disjoint(parts):
    seen = {}
    for use, records in parts.items():
        for r in records:
            if (
                r.get("quarantined")
                or r.get("official_holdout")
                or r.get("source_split") in {"test", "val", "validation"}
            ):
                raise ValueError("原始保留样本须隔离")
            if r.get("audit_viewed") and use not in {"cold", "development"}:
                raise ValueError("已看过的审计图仅限开发或冷启动")
            if use in {"test", "timing", "validation"} and (
                r.get("is_crop") or r.get("scope") != "package"
            ):
                raise ValueError("整包保留区不得使用裁剪图或未核明范围的图片")
            keys = [
                ("product", normalize_product(r["product_group"])),
                ("sha", r["sha256"]),
                ("pixels", r["pixel_sha256"]),
            ]
            if r.get("parent_sha256"):
                keys.append(("sha", r["parent_sha256"]))
            if r.get("duplicate_group"):
                keys.append(("cluster", r["duplicate_group"]))
            for key in keys:
                if not key[1] or seen.setdefault(key, use) != use:
                    raise ValueError(f"商品、原图、衍生图或近重复组跨区 {key[0]}")
