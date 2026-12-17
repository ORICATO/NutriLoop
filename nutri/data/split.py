"""Stratified assignment of independently screened product groups. No OCR answers."""

import json
import random
from collections import Counter, defaultdict

from scripts.assets import ROOT

from .sources import normalize_product

PROFILES = {
    "public240": dict(cold=30, pool=120, validation=30, test=40, timing=12, demo=8),
    "public180": dict(cold=30, pool=60, validation=30, test=40, timing=12, demo=8),
}


class Selection(dict):
    @property
    def product_group(self):
        return self["product_group"]

    @property
    def is_crop(self):
        return self["is_crop"]


def representatives(samples):
    """Unify transitively before checking eligibility, even for excluded relatives."""
    data = sorted(samples, key=lambda r: r["uid"])
    if len({r["uid"] for r in data}) != len(data):
        raise ValueError("同一张图重复提交")
    parents = list(range(len(data)))

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, r in enumerate(data):
        for field in (
            "product_group",
            "sha256",
            "parent_sha256",
            "pixel_sha256",
            "duplicate_group",
        ):
            val = r.get(field)
            if not val:
                continue
            if field == "product_group":
                val = normalize_product(val)
            key = ("sha256" if field == "parent_sha256" else field, val)
            left, right = find(i), find(seen.setdefault(key, i))
            parents[max(left, right)] = min(left, right)
    groups = defaultdict(list)
    for i, r in enumerate(data):
        groups[find(i)].append(r)
    for group in groups.values():
        if any(
            r.get("source_split") not in {"unsplit", "train"}
            or r.get("quarantined")
            or r.get("official_holdout")
            or r.get("audit_viewed")
            for r in group
        ):
            continue
        matching = [
            r
            for r in group
            if r.get("screened") is True
            and r.get("scope") == "package"
            and r.get("language") == "zh"
            and r.get("is_crop") is False
            and r.get("layout", "single") == "single"
            and not r.get("parent_sha256")
            and r.get("license_url", "").startswith("https://")
            and all(
                r.get(k)
                for k in (
                    "product_group",
                    "source_id",
                    "sha256",
                    "pixel_sha256",
                    "handoff",
                    "revision",
                    "condition",
                )
            )
        ]
        if matching:
            yield matching[0]


def _draw(rows, capacities, rng):
    """Weighted round-robin within each stratum, respecting exact capacities."""
    grouped = defaultdict(list)
    for row in rows:
        key = (row["source_id"], row["language"], row.get("layout", "single"), row["condition"])
        grouped[key].append(row)
    strata = sorted(grouped)
    rng.shuffle(strata)
    strata.sort(key=lambda k: -len(grouped[k]))
    results = {name: [] for name in capacities}
    for key in strata:
        group = sorted(grouped[key], key=lambda t: t["uid"])
        rng.shuffle(group)
        used = Counter()
        for r in group:
            choices = [k for k in capacities if len(results[k]) < capacities[k]]
            rng.shuffle(choices)
            # First spread each stratum. Global fill is the tie breaker.
            key = min(
                choices,
                key=lambda k: ((used[k] + 0.5) / capacities[k], len(results[k]) / capacities[k]),
            )
            results[key].append(r)
            used[key] += 1
    for group in results.values():
        rng.shuffle(group)
    return results


def partition(samples, budget, seed=17):
    required = tuple(PROFILES["public240"])
    if set(budget) != set(required) or any(type(v) is not int or v <= 0 for v in budget.values()):
        raise ValueError("需要六区的正整数配额")
    if budget["cold"] != 30 or budget["pool"] % 6:
        raise ValueError("冷启动固定30，候选需分三轮且每组等额")
    rng = random.Random(seed)
    rows = list(representatives(samples))
    target = sum(budget.values())
    if len(rows) < target:
        raise ValueError(f"独立合格商品不足，现有 {len(rows)}，目标 {target}")
    # A user may show a photo during screening. Its prior exposure overrides the
    # random assignment. Beyond cold-start capacity it must remain unused.
    discussed = set(json.loads((ROOT / "configs/m2-discussed.json").read_text())["cold_only"])
    forced = [r for r in rows if r["uid"] in discussed][: budget["cold"]]
    others = [r for r in rows if r["uid"] not in discussed]
    sizes = {name: budget[name] for name in required}
    sizes["cold"] -= len(forced)
    if len(others) < target - len(forced):
        raise ValueError("已讨论样本超过冷启动容量，需要更多未接触商品")
    sizes["unselected"] = len(others) + len(forced) - target
    selected = _draw(others, sizes, rng)
    selected["cold"].extend(forced)
    result = {}
    for name in required:
        result[name] = []
        sub = (
            {"start": 10, "prefill": 20}
            if name == "cold"
            else {f"R{i}": budget["pool"] // 3 for i in range(1, 4)}
            if name == "pool"
            else {name: budget[name]}
        )
        for batch, items in _draw(selected[name], sub, rng).items():
            result[name].extend(Selection(r, usage=name, batch=batch) for r in items)
    assert_disjoint(result)
    return result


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
            if r.get("sanitized_sha256"):
                keys.append(("sanitized", r["sanitized_sha256"]))
            if r.get("duplicate_group"):
                keys.append(("cluster", r["duplicate_group"]))
            for key in keys:
                if not key[1] or seen.setdefault(key, use) != use:
                    raise ValueError(f"商品、原图、衍生图或近重复组跨区 {key[0]}")
