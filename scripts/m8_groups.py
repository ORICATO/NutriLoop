"""Validation diagnostics by printed content and pre-existing acquisition strata."""

from __future__ import annotations

import math

import numpy as np

from nutri.data.freeze import part
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.metrics import score_fields
from nutri.fields.refine import VERSION, resolve
from nutri.fields.types import Region
from nutri.studio.reference import truth
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_validation import inputs_ok, load_validation, measure

NBOOT = 10000
PAIRED_SEED = 20261219


def paired_delta(before, after):
    """Rows are seeds, columns are products shared by all training conditions.

    Resample product indices once per draw for the two arms and ALL seeds,
    recompute pooled-count F1 per seed, then average the paired differences.
    """
    require(
        before
        and len(before) == len(after)
        and before[0]
        and all(len(items) == len(before[0]) for items in [*before, *after]),
        "商品或种子不成对",
    )
    n = len(before[0])

    def pack(trials):
        for items in trials:
            for x in items:
                require(
                    all(
                        type(x.get(k)) is int and 0 <= x[k] <= 5
                        for k in ("tp", "fp", "fn")
                    )
                    and x["tp"] + x["fn"] == 5
                    and x["tp"] + x["fp"] <= 5,
                    "每款须对应五个已核准字段",
                )
        return np.array(
            [[[x[k] for k in ("tp", "fp", "fn")] for x in seq] for seq in trials],
            dtype=np.int64,
        )

    a, b = pack(before), pack(after)
    samples = np.random.default_rng(PAIRED_SEED).integers(n, size=(NBOOT, n))

    def f1(mat):
        tp, fp, fn = np.moveaxis(mat, -1, 0)
        return 2 * tp / (2 * tp + fp + fn)

    per_seed = 100 * (f1(b.sum(1)) - f1(a.sum(1)))
    delta = 100 * (f1(b[:, samples].sum(2)) - f1(a[:, samples].sum(2))).mean(axis=0)
    return dict(
        products=n,
        seed_count=len(a),
        draws=NBOOT,
        bootstrap_seed=PAIRED_SEED,
        per_seed_pp=per_seed.tolist(),
        mean_pp=float(per_seed.mean()),
        ci95=np.percentile(delta, [2.5, 97.5]).tolist(),
        unit="product",
        includes_retraining_uncertainty=False,
    )


def factors(home=HOME):
    rows = part(home / "m2/private/frozen", "validation")
    require(
        len(rows) == 30 and all(r["usage"] == "validation" for r in rows),
        "只读取开发验证分组",
    )
    return {r["image_id"]: r["condition"] for r in rows}


def paired_cases(raw, refs):
    inputs_ok(raw, refs)
    require(
        len({s.product_group for s, _ in refs.values()}) == len(refs), "存在重复商品"
    )
    by_mode = {m: {} for m in ("baseline", "full")}
    for u in sorted(refs):
        expected = truth(*refs[u])
        regions = [Region(**r) for r in raw[u]["regions"]]
        for m in by_mode:
            out = resolve(regions, mode=m, raw=raw[u]["raw"])
            by_mode[m][u] = (expected, out, regions, refs[u][1])
    return by_mode


def field_counts(cases):
    return [
        score_fields(out.fields, expected) for expected, out, _, _ in cases.values()
    ]


def groups(raw, refs, fac):
    from scripts.m8_results import changes, extra_counts, extra_summary

    require(
        set(fac) == set(refs) and all(isinstance(x, str) and x for x in fac.values()),
        "成像分组不全",
    )
    cases = paired_cases(raw, refs)
    strata = {
        mode: {
            tag: measure([x for u, x in records.items() if fac[u] == tag])
            for tag in sorted(set(fac.values()))
        }
        for mode, records in cases.items()
    }
    extra = [
        extra_counts(gt, boxes, out) for _, out, boxes, gt in cases["full"].values()
    ]
    allc = {m: list(values.values()) for m, values in cases.items()}
    return dict(
        **strata,
        changes=changes(allc),
        extra_rows=extra_summary(extra),
        paired_delta_pp={
            "field_f1": paired_delta(
                [field_counts(cases["baseline"])], [field_counts(cases["full"])]
            )
        },
    )


def group_guard(previous, candidate):
    """Block new severe/false outputs per stratum and protect the worst F1.

    Changes within other groups are reported even when the minimum improves.
    """
    require(set(previous) == set(candidate) and previous, "验证分组不同")
    for source in (previous, candidate):
        require(sum(r["images"] for r in source.values()) == 30, "分组图片数异常")
        for k, r in source.items():
            require(
                type(r["images"]) is int
                and r["images"] > 0
                and r["images"] == previous[k]["images"]
                and r["reference_fields"] == r["images"] * 5
                and type(r["field_f1"]) in (int, float)
                and math.isfinite(r["field_f1"])
                and 0 <= r["field_f1"] <= 1
                and all(
                    type(r[t]) is int and 0 <= r[t] <= r["reference_fields"]
                    for t in ("fp", "decimal", "serious")
                ),
                "分组身份、分母或指标异常",
            )
    before, after = [
        min(r["field_f1"] for r in table.values()) for table in (previous, candidate)
    ]
    reasons = ["worst_group_f1"] if after < before else []
    for k in sorted(candidate):
        for t in ("fp", "decimal", "serious"):
            if candidate[k][t] > previous[k][t]:
                reasons.append(t + "@" + k)
    diffs = {
        k: 100 * (candidate[k]["field_f1"] - previous[k]["field_f1"])
        for k in sorted(candidate)
    }
    return dict(
        passed=not reasons,
        reasons=reasons,
        old_min=before,
        new_min=after,
        group_delta_pp=diffs,
    )


def run():
    key, _, refs, raw, m = load_validation()
    info = groups(raw, refs, factors())
    baseline = read(ROOT / "evidence/m8/validation.json")
    require(
        key == baseline["model"]
        and baseline["version"] == m["version"]
        and all(
            sum(x[k] for x in info[mode].values()) == baseline["ablation"][mode][k]
            for mode in ("baseline", "full")
            for k in ("tp", "fp", "fn", "tables_exact", "nrv_correct", "images")
        ),
        "分条件计数与验证快照不一致",
    )
    report = dict(
        scope="validation",
        parser=VERSION,
        model=key,
        version=m["version"],
        outputs_sha256=m["outputs_sha256"],
        diagnostic=info,
        guard=group_guard(info["baseline"], info["full"]),
        code={
            p: sha(ROOT / p)
            for p in [
                "scripts/m8_groups.py",
                "scripts/m8_results.py",
                "scripts/m8_validation.py",
            ]
        },
    )
    freeze_json(HOME / "audit/m8/groups.json", report)
    print("group sizes", {k: v["images"] for k, v in info["full"].items()})
    print("changes", info["changes"], "additional", info["extra_rows"])
    print("paired", info["paired_delta_pp"], "guard", report["guard"])


if __name__ == "__main__":
    run()
