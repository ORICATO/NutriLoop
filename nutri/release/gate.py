"""One fixed admission policy. Test scores and measurements on different devices never compete."""

from __future__ import annotations

import math
from typing import Mapping


def valid(row):
    if not isinstance(row, Mapping):
        return False

    def number(field):
        x = row.get(field)
        return type(x) in (int, float) and math.isfinite(x)

    return bool(
        row.get("scope") == "validation"
        and row.get("images") == 30
        and row.get("device") in ("cpu", "gpu")
        and row.get("mode") in ("native", "fp32", "int8", "w16")
        and all(
            isinstance(row.get(k), str) and row[k] for k in ("dictionary", "split", "version", "id")
        )
        and number("field_f1")
        and 0 <= row["field_f1"] <= 1
        and number("p95_ms")
        and row["p95_ms"] > 0
        and type(row.get("serious")) is int
        and 0 <= row["serious"] <= 150
        and type(row.get("bytes")) is int
        and row["bytes"] > 0
    )


def admit(candidate_val, active_val, limits):
    """A compression competes with its own native CPU parent. Regular updates require a gain."""
    c, a = candidate_val, active_val
    if not valid(c) or not valid(a):
        return {"passed": False, "reasons": ["只接受完整的 30 张验证记录，指标须为有效数值"]}
    errors = []
    for key, why in [
        ("dictionary", "OCR 字典不一致"),
        ("version", "验证集版本不一致"),
        ("split", "分区不同"),
        ("device", "设备口径不同"),
    ]:
        if c[key] != a[key]:
            errors.append(why)
    delta = c["field_f1"] - a["field_f1"]
    if c["field_f1"] < limits["minimum_field_f1"]:
        errors.append("字段 F1 低于绝对下限")
    if c["p95_ms"] > limits["max_p95_" + c["device"] + "_ms"]:
        errors.append("P95 超出设备时延上限")
    if delta < -limits["allowed_field_f1_drop"] - 1e-12:
        errors.append("字段 F1 下降超过容许值")
    if c["serious"] - a["serious"] > limits["max_serious_error_delta"]:
        errors.append("计量基准或单位错误增加")
    if c["p95_ms"] / a["p95_ms"] > limits["max_p95_ratio"] + 1e-12:
        errors.append("P95 增幅超过上限")
    if c["mode"] == "native":
        if limits["require_gain_for_regular_update"] and delta <= 1e-12:
            errors.append("常规更新未提高字段 F1")
    else:
        if not (c["device"] == "cpu" and a["mode"] == "native" and c.get("parent") == a["id"]):
            errors.append("轻量化结果未绑定同一原生父模型")
        if (
            limits["require_gain_in_bytes_or_latency_for_compression"]
            and c["bytes"] >= a["bytes"]
            and c["p95_ms"] >= a["p95_ms"]
        ):
            errors.append("体积与时延均未改善")
    return dict(
        passed=not errors,
        reasons=errors,
        candidate=c["id"],
        reference=a["id"],
        device=c["device"],
        field_delta_pp=100 * delta,
        serious_delta=c["serious"] - a["serious"],
        latency_delta_pct=100 * (c["p95_ms"] / a["p95_ms"] - 1),
        size_delta_pct=100 * (c["bytes"] / a["bytes"] - 1),
    )


def rank(candidates, active, limits):
    if not valid(active) or any(
        not valid(r) or r["version"] != active["version"] or r["split"] != active["split"]
        for r in candidates
    ):
        raise ValueError("未使用同一完整验证分区")
    passed = [c for c in candidates if admit(c, active, limits)["passed"]]
    return sorted(
        passed, key=lambda r: (-r["field_f1"], r["serious"], r["p95_ms"], r["seed"], r["id"])
    )
