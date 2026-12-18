"""Secondary paired diagnostics. No outliers removed or human text auto-filled."""

from __future__ import annotations

from collections import Counter
from statistics import mean, median

import numpy as np

from nutri.fields.parse import compact
from nutri.studio.timing import match, summarize_trials


def report(trials, reference, source):
    main = summarize_trials(trials, reference)
    if set(reference) != set(source):
        raise ValueError("缺少配对预测")
    by_key = {(t["uid"], t["condition"]): t for t in trials}
    actual = {(r["uid"], r["condition"]): r for r in main["rows"]}
    pairs = []
    totals = {"manual": Counter(), "assisted": Counter()}
    for j, (uid, ref) in enumerate(reference.items(), 1):
        row = dict(
            id=f"T{j:02d}", proposals=source[uid]["regions"], generation_ms=source[uid]["ms"]
        )
        for mode in ("manual", "assisted"):
            entry = by_key[uid, mode]
            submitted = entry["regions"]
            matched = dict(match(ref, submitted))
            non_names = [
                i
                for i, r in enumerate(ref)
                if r["kind"] in ("amount", "reference_pct", "basis")
                and r.get("readability", "readable") == "readable"
            ]
            correct = sum(
                i in matched
                and compact(ref[i]["text"]) == compact(submitted[matched[i]].get("text", ""))
                for i in non_names
            )
            blank = sum(r["kind"] == "name" and not compact(r.get("text", "")) for r in submitted)
            totals[mode].update(
                non_name_total=len(non_names), non_name_correct=correct, blank_names=blank
            )
            row[mode] = {
                k: v for k, v in actual[uid, mode].items() if k not in ("uid", "condition")
            }
            row[mode].update(
                blank_names=blank,
                non_name_correct=correct,
                restores=entry["restores"],
                pauses=entry["pauses"],
            )
        row["saved_s"] = (row["manual"]["active_ms"] - row["assisted"]["active_ms"]) / 1000
        pairs.append(row)
    summary = dict(
        source="human_crossover",
        reviewer="01",
        paired_images=len(pairs),
        faster=sum(p["saved_s"] > 0 for p in pairs),
        median_saved_s=median(p["saved_s"] for p in pairs),
        mean_saved_s=mean(p["saved_s"] for p in pairs),
        saved_fraction=main["saved_fraction"],
        miss_reduction_pp=main["miss_reduction_pp"],
        mean_generation_ms=mean(r["generation_ms"] for r in pairs),
        groups={},
        pairs=pairs,
    )
    for mode in totals:
        counts = totals[mode]
        summary[mode] = dict(
            **main[mode],
            **counts,
            non_name_accuracy=counts["non_name_correct"] / counts["non_name_total"]
            if counts["non_name_total"]
            else None,
        )
    for key, condition in (("with_hints", True), ("without_hints", False)):
        group = [r for r in pairs if bool(r["proposals"]) == condition]
        summary["groups"][key] = dict(
            n=len(group),
            manual_s=mean(r["manual"]["active_ms"] for r in group) / 1000 if group else None,
            assisted_s=mean(r["assisted"]["active_ms"] for r in group) / 1000 if group else None,
        )
    # Only 12 paired photographs. Show the influence of slow cases; do not
    # present this small-sample percentile interval as a population guarantee.
    rng = np.random.default_rng(17)
    per_pair = np.array(
        [[r["manual"]["active_ms"], r["assisted"]["active_ms"]] for r in pairs], dtype=np.float64
    )
    sampled = per_pair[rng.integers(0, len(pairs), size=(5000, len(pairs)))].sum(axis=1)
    savings = 1 - sampled[:, 1] / sampled[:, 0]
    summary["resampling"] = dict(
        seed=17,
        unit="paired_image",
        draws=5000,
        saving_fraction_95=np.percentile(savings, [2.5, 97.5]).tolist(),
    )
    return summary


def from_batch(trials, reference, batch):
    return report(
        trials,
        reference,
        {
            uid: dict(regions=len(v["snapshot"]["editor"]), ms=v["snapshot"]["elapsed_ms"])
            for uid, v in batch["predictions"].items()
        },
    )
