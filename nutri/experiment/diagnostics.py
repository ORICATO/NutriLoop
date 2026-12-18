"""Refine attribution of the frozen validation output without changing a prediction or score."""

from __future__ import annotations

import json

from nutri.train.pair import read_card
from scripts.assets import sha


def reason(previous, issues):
    if previous == "name_missing" and "amount_missing" in issues:
        return "amount_or_row"
    return previous


def breakdown(home, record):
    if record["scope"] != "validation":
        raise ValueError("仅支持已登记的验证记录")
    card = read_card(record["model"], home)
    path = home / "runs/m3" / card["binding"] / "validation/predictions.json"
    if sha(path) != record["outputs_sha256"]:
        raise ValueError("预测内容发生变化")
    rows = json.loads(path.read_text())
    result = dict(record["errors"])
    moved = 0
    for r in rows.values():
        for field in r["fields"]:
            if (
                field["status"] == "missing"
                and reason("name_missing", field["issues"]) == "amount_or_row"
            ):
                moved += 1
    result["name_missing"] = result.get("name_missing", 0) - moved
    result["amount_or_row"] = result.get("amount_or_row", 0) + moved
    if min(result.values()) < 0 or sum(result.values()) != record["e2e"]["reference_fields"]:
        raise ValueError("诊断总数与验证分母不一致")
    return dict(
        mode=record["mode"],
        seed=record["seed"],
        model=record["model"],
        counts=result,
        reassigned_missing_amount=moved,
        outputs_sha256=record["outputs_sha256"],
    )
