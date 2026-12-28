"""Budget-matched sampling of reviewed products. No image, label or model access."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product

from nutri.experiment.select import PRIORITY, quotas, select, ticket

SEEDS = (17, 43, 89, 131, 197)
ARMS = ("A", "B", "C")
HOLDOUT_SEED = 20261228


@dataclass(frozen=True)
class Candidate:
    uid: str
    product: str
    layer: str
    boxes: int
    texts: int
    ms: int

    def __post_init__(self):
        if not (
            all(type(n) is int and n > 0 for n in (self.boxes, self.texts, self.ms))
            and self.texts < self.boxes
        ):
            raise ValueError("标注量、可读文字或复核时间无效")


@dataclass(frozen=True)
class Signal:
    error: str
    affected: int
    utility: int

    def __post_init__(self):
        if not (
            self.error in PRIORITY
            and type(self.affected) is int
            and 0 <= self.affected <= 5
            and (self.error == "none") == (self.affected == 0)
            and type(self.utility) is int
            and 0 <= self.utility <= 4
            and (self.affected or not self.utility)
        ):
            raise ValueError("反馈类别、影响项数或训练分数无效")


def groups(rows):
    return [dict(uid=r.uid, product_group=r.product, stratum=r.layer) for r in rows]


def split_batch(rows, n):
    """Cost and label density must have no effect on the evaluation partition."""
    if n not in (1, 2, 3) or len(rows) < 28:
        raise ValueError("候选批次或商品数量不符")
    g = groups(rows)
    held = set(select(g, {}, quotas(g, 8, f"holdout-R{n}"), "A", HOLDOUT_SEED))
    ordered = sorted(rows, key=lambda r: r.uid)
    return [r for r in ordered if r.uid in held], [r for r in ordered if r.uid not in held]


def recipe_for(base, seed, images, texts, budget):
    """Integer half-up rounding keeps the same mean exposure per image and text crop."""
    if not (
        budget in ("fixed", "exposure")
        and seed in SEEDS
        and type(images) is int
        and images in (30, 50, 70, 90)
        and type(texts) is int
        and texts >= 542
        and (images > 30 or texts == 542)
        and base["det"]["baseline_steps"] == 540
        and base["rec"]["baseline_steps"] == 120
    ):
        raise ValueError("训练预算或起点无效")
    cfg = dict(deepcopy(base), mode="evolution", seed=seed)
    if budget == "exposure":
        for kind, count, start in (("det", images, 30), ("rec", texts, 542)):
            steps = base[kind]["baseline_steps"]
            cfg[kind]["baseline_steps"] = (2 * steps * count + start) // (2 * start)
    return cfg


def totals(rows):
    return dict(
        ids=sorted(r.uid for r in rows),
        layers=dict(Counter(r.layer for r in rows)),
        boxes=sum(r.boxes for r in rows),
        texts=sum(r.texts for r in rows),
        ms=sum(r.ms for r in rows),
    )


def _options(layer, take, mandatory, gains, ranks):
    """Enumerate each layer once, never prune on an evaluation score."""
    kept = [r for r in layer if r.uid in mandatory]
    rest = [r for r in layer if r.uid not in mandatory]
    for selected in combinations(rest, take - len(kept)):
        members = (*kept, *selected)
        yield (
            sum(r.boxes for r in members),
            sum(r.texts for r in members),
            sum(r.ms for r in members),
            sum(gains[r.uid] for r in members),
            sum(ranks[r.uid] for r in members),
            members,
        )


def _match(options, target):
    # Index the largest stratum by annotation budget. The random draw is
    # guaranteed feasible, even when every nontrivial substitution is too costly.
    options.sort(key=len)
    by_size = {}
    for item in options.pop():
        by_size.setdefault(item[:2], []).append(item)
    best = result = None
    possible = 0
    for subset in product(*options):
        remaining = (
            target["boxes"] - sum(x[0] for x in subset),
            target["texts"] - sum(x[1] for x in subset),
        )
        if remaining not in by_size:
            continue
        ms = target["ms"] - sum(x[2] for x in subset)
        gain = sum(x[3] for x in subset)
        rank = sum(x[4] for x in subset)
        for option in by_size[remaining]:
            if 50 * abs(ms - option[2]) > target["ms"]:
                continue
            possible += 1
            score = (gain + option[3], -rank - option[4])
            if best is None or score > best:
                best = score
                result = [r for item in (*subset, option) for r in item[5]]
    if result is None:
        raise ValueError("分层与标注预算没有可行名单")
    return result, possible


def draw(rows, n, seed, arm, signals=None):
    if n not in (1, 2, 3) or arm not in ARMS or seed not in SEEDS or not 20 <= len(rows) <= 30:
        raise ValueError("未登记的轮次、条件或候选量")
    g = groups(rows)
    allocation = quotas(g, 20, f"R{n}")
    anchor = set(select(g, {}, allocation, "A", seed))
    control = [r for r in rows if r.uid in anchor]
    target = totals(control)
    if arm == "A":
        return dict(**target, explore=[], feasible=None)
    if (
        not isinstance(signals, dict)
        or set(signals) != {r.uid for r in rows}
        or any(not isinstance(s, Signal) for s in signals.values())
    ):
        raise ValueError("缺少本批反馈或引用了其他批次")
    explore = set()
    if arm == "C":
        explore = set(sorted(anchor, key=lambda u: ticket("m9-explore", seed, n, u))[:4])
    options = []
    for k, count in sorted(allocation.items()):
        layer = sorted(
            (r for r in rows if r.layer == k),
            key=lambda r: ticket("stratum-v1", seed, k, r.product),
        )
        ranks = {r.uid: j for j, r in enumerate(layer)}
        if arm == "B":
            order = sorted(
                layer,
                key=lambda r: (-PRIORITY[signals[r.uid].error], -signals[r.uid].affected),
            )
            gains = {r.uid: -j for j, r in enumerate(order)}
        else:
            gains = {r.uid: signals[r.uid].utility for r in layer}
        options.append(list(_options(layer, count, explore, gains, ranks)))
    chosen, possible = _match(options, target)
    return dict(**totals(chosen), explore=sorted(explore), feasible=possible)
