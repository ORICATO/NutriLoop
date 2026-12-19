"""Offline receipts must cover the complete validation set in both directions."""

from copy import deepcopy

import pytest


def runs():
    metrics = dict(
        images=30,
        reference_fields=150,
        field_f1=0.8,
        amount_emitted=115,
        tables_exact=14,
        nrv_correct=109,
        decimal=0,
        serious=1,
        fp=1,
        nrv_wrong=0,
        amount_mispaired=0,
        nrv_mispaired=0,
    )
    return dict(
        model="x",
        device="cpu",
        mode="w16",
        threads=4,
        weight_bytes=123,
        load_ms=1400,
        cold_ms=2030,
        trial=[
            dict(
                direction=d,
                raw_hash="a" * 64,
                warmup=5,
                baseline=[800] * 30,
                full=[802] * 30,
                metrics={
                    "baseline": deepcopy(metrics),
                    "full": dict(metrics, field_f1=0.91),
                },
            )
            for d in ("forward", "reverse")
        ],
    )


def test_receipt_distinguishes_process_start_cold_and_warmed_requests():
    from scripts.m8_benchmark import summary

    x = runs()
    z = summary(x)
    assert z["cold_with_load_ms"] == 3430 and z["measurements"] == 60
    assert z["full"]["p95_ms"] == 802 and z["baseline"]["p50_ms"] == 800
    assert z["full"]["field_f1"] == 0.91
    for key, value in [
        ("direction", "forward"),
        ("warmup", 4),
        ("raw_hash", "b" * 64),
        ("full", [1.0] * 29),
        ("full", [float("nan")] * 30),
        ("baseline", [900] * 30),
    ]:
        y = deepcopy(x)
        y["trial"][1][key] = value
        with pytest.raises(ValueError):
            summary(y)
    y = deepcopy(x)
    y["trial"][1]["metrics"]["full"]["fp"] = 0
    with pytest.raises(ValueError):
        summary(y)


def test_compatibility_requires_same_cpu_parent_smaller_weights_and_no_accuracy_or_tail_loss():
    from scripts.m8_benchmark import allow_compatibility, summary

    w = summary(runs())
    native = dict(
        w,
        model="origin",
        mode="native",
        weight_bytes=225,
        full=dict(w["full"], p95_ms=1800),
    )
    assert allow_compatibility(native, w, prior_gate=True, group_passed=True)["passed"]
    for flag in [(False, True), (True, False)]:
        assert not allow_compatibility(
            native, w, prior_gate=flag[0], group_passed=flag[1]
        )["passed"]
    for change in (
        dict(p95_ms=3100),
        dict(field_f1=0.8),
        dict(fp=3),
        dict(decimal=1),
        dict(nrv_mispaired=1),
        dict(nrv_correct=102),
        dict(amount_emitted=98),
        dict(tables_exact=9),
    ):
        r = dict(w, full=dict(w["full"], **change))
        assert not allow_compatibility(native, r, prior_gate=True, group_passed=True)[
            "passed"
        ]
    with pytest.raises(ValueError):
        allow_compatibility(
            dict(native, device="gpu"), w, prior_gate=True, group_passed=True
        )
    assert not allow_compatibility(
        native, dict(w, weight_bytes=230), prior_gate=True, group_passed=True
    )["passed"]
