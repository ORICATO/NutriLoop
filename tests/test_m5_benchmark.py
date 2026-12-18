"""Benchmark contract and class-aware postprocessing, no model or image access."""

import numpy as np
import pytest


def test_detector_nms_removes_same_class_but_retains_nested_labels():
    from nutri.release.cpu_worker import postprocess

    y = np.array(
        [
            [55, 45, 90, 80, 0.8, 0, 0, 0, 0],
            [55, 45, 90, 80, 0.9, 0, 0, 0, 0],
            [55, 45, 90, 80, 0, 0, 0.7, 0, 0],
            [0, 0, 1, 1, 0, 0.99, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    cfg = dict(table_score=0.09, nms_iou=0.44, max_regions=96)
    out = postprocess(y.T[None], cfg, (1.0, 0, 0), 100, 100)
    assert [r["kind"] for r in out] == [0, 2]
    assert out[0]["confidence"] == pytest.approx(0.9)
    assert out[0]["box"] == [10, 5, 100, 85]
    with pytest.raises(ValueError):
        postprocess(y.T[None, :7], cfg, (1.0, 0, 0), 100, 100)


def test_paired_paths_same_validation_order_and_disjoint_warmup_times():
    from scripts.m5_bench import summarize

    def run(order):
        scores = dict(
            e2e={"f1": 0.82, "coverage": 0.78, "nrv_accuracy": 0.69},
            text={"accuracy": 0.9, "cer": 0.11},
            map50=0.88,
            serious_basis_or_unit=2,
            errors={"unit": 1},
            table_accuracy=0.5,
        )
        times = [
            {
                key: float(j + 1)
                for key in (
                    "elapsed_ms",
                    "det_ms",
                    "rec_ms",
                    "parse_ms",
                    "io_ms",
                    "transfer_ms",
                    "request_ms",
                )
            }
            for j in order
        ]
        return dict(
            scope="validation",
            device="cpu",
            version="v",
            model="x",
            threads=4,
            batch=1,
            warmup=5,
            order=order,
            scores=scores,
            times=times,
            load_ms=10000.0,
        )

    first = run(list(range(30)))
    second = run(list(reversed(range(30))))
    r = summarize([first, second])
    assert r["samples"] == 60 and r["images"] == 30
    assert r["field_f1"] == 0.82 and r["p50_ms"] == pytest.approx(15.5)
    assert r["p95_ms"] == pytest.approx(np.percentile(list(range(1, 31)) * 2, 95))
    assert r["load_ms"] == 10000.0
    for change in (
        dict(threads=1),
        dict(batch=16),
        dict(warmup=2),
        dict(scope="test"),
        dict(version="w"),
        dict(order=first["order"]),
        dict(times=second["times"][:-1]),
    ):
        with pytest.raises(ValueError):
            summarize([first, dict(second, **change)])
    with pytest.raises(ValueError):
        summarize([first, dict(second, scores=dict(second["scores"], map50=0.94))])
