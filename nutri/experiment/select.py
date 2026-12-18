"""Outcome-blind stratified random draw and feedback-priority draw on the same units."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256

PRIORITY = {"basis": 3, "unit": 3, "missing": 2, "row": 2, "text": 1, "none": 0}


def ticket(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def check_groups(groups):
    # Enforce a small, annotation-free API. No prediction object or bounding box belongs here.
    if not groups or any(
        set(r) != {"uid", "product_group", "stratum"}
        or any(not isinstance(v, str) or not v.strip() for v in r.values())
        for r in groups
    ):
        raise ValueError("选样器仅接收图片编号、商品分组和采集层")
    if any(len({r[k] for r in groups}) != len(groups) for k in ("uid", "product_group")):
        raise ValueError("同图或同款的多个视角不能重复参与选样")


def quotas(groups, budget, round_tag):
    """Hamilton allocation. Ties use the round and stratum, never the predictions."""
    check_groups(groups)
    n = len(groups)
    if type(budget) is not int or not 0 < budget <= n:
        raise ValueError("无效的图像预算")
    counts = Counter(g["stratum"] for g in groups)
    out = {k: counts[k] * budget // n for k in sorted(counts)}
    order = sorted(
        out, key=lambda k: (-(counts[k] * budget % n), ticket("allocation-v1", round_tag, k))
    )
    for k in order[: budget - sum(out.values())]:
        out[k] += 1
    return out


def explain(groups, signals, quotas, strategy, seed):
    check_groups(groups)
    if strategy not in ("A", "B") or type(seed) is not int:
        raise ValueError("策略或种子无效")
    by_condition = defaultdict(list)
    for g in groups:
        by_condition[g["stratum"]].append(g)
    if set(by_condition) != set(quotas) or any(
        type(n) is not int or not 0 <= n <= len(by_condition[k]) for k, n in quotas.items()
    ):
        raise ValueError("分层配额不匹配")
    # The random control never reads feedback, even for tie-breaking.
    signals = {} if strategy == "A" else signals
    if not isinstance(signals, dict) or not set(signals) <= {r["uid"] for r in groups}:
        raise ValueError("反馈引用了其他批次")
    for sig in signals.values():
        if (
            not isinstance(sig, dict)
            or set(sig) != {"error", "affected"}
            or sig["error"] not in PRIORITY
            or type(sig["affected"]) is not int
            or not 0 <= sig["affected"] <= 5
            or (sig["error"] == "none") != (sig["affected"] == 0)
        ):
            raise ValueError("反馈只允许错误类型和实际受影响的核心字段数")
    selected = []
    reasons = {}
    fallback = 0
    for layer in sorted(by_condition):

        def rank(g):
            sig = signals.get(g["uid"], {"error": "none", "affected": 0})
            return (
                -PRIORITY[sig["error"]],
                -sig["affected"],
                ticket("stratum-v1", seed, layer, g["product_group"]),
            )

        for g in sorted(by_condition[layer], key=rank)[: quotas[layer]]:
            uid = g["uid"]
            selected.append(uid)
            sig = signals.get(uid, {})
            if strategy == "A":
                why = "random"
            elif sig.get("affected", 0):
                why = sig["error"]
            else:
                why = "random_fill"
                fallback += 1
            reasons[uid] = dict(
                layer=layer,
                reason=why,
                affected=sig.get("affected", 0) if strategy == "B" else None,
            )
    return dict(
        strategy=strategy,
        seed=seed,
        quotas=quotas,
        selected=selected,
        reasons=reasons,
        random_fills=fallback,
    )


def select(groups, signals, quotas, strategy, seed):
    return explain(groups, signals, quotas, strategy, seed)["selected"]
