"""Public artifacts carry counts, never test identifiers, source text, or input photos."""

from __future__ import annotations

import pytest


def test_portable_sampling_rebuilds_predeclared_distribution():
    import numpy as np

    from nutri.experiment.ledger import paired_bootstrap
    from scripts.audit_m6 import decode_draws, interval
    from scripts.m6_evidence import draw_bytes

    rng = np.random.default_rng(234)
    counts = {}
    for seed in (17, 43, 89):
        counts[seed] = {}
        for arm in ("A", "B"):
            values = {}
            for i in range(40):
                tp = int(rng.integers(1, 5))
                fp = int(rng.integers(0, 6 - tp))
                values[f"T{i + 1:02d}"] = [tp, fp, 5 - tp]
            counts[seed][arm] = values
    raw = draw_bytes()
    assert raw == draw_bytes()
    a = paired_bootstrap(counts, scope="locked")
    draws = decode_draws(raw)
    assert len(draws) == 5000 and all(len(x) == 40 for x in draws)
    delta, ci = interval(counts, draws)
    assert delta == pytest.approx(a["delta"], abs=1e-12)
    assert ci == pytest.approx(a["interval"], abs=1e-12)
    import gzip

    with pytest.raises(ValueError):
        decode_draws(gzip.compress(b"0,1,2\n"))


def test_public_counts_use_one_anonymous_number_per_product():
    from nutri.fields.types import NUTRIENTS
    from scripts.m6_evidence import product_rows

    test = dict(
        name="m",
        image_ids=[f"private_{k}" for k in range(40)],
        counts={},
        errors={},
        nrv_correct={},
    )
    for i in range(40):
        tag = f"T{i + 1:02d}"
        test["counts"][tag] = [5, 0, 0]
        for f in NUTRIENTS:
            test["errors"][tag + "/" + f] = "correct"
            test["nrv_correct"][tag + "/" + f] = True
    rows = product_rows(test)
    assert len(rows) == 40 and rows[0]["product"] == "T01" and rows[-1]["product"] == "T40"
    assert "private" not in str(rows) and rows[0]["nrv_hits"] == 5
    test["counts"]["T09"] = [4, 0, 1]
    with pytest.raises(ValueError):
        product_rows(test)


def test_no_partial_or_fake_replay_in_portable_ledger(tmp_path):
    from nutri.studio.client import digest
    from scripts.m6_evidence import verify_replay

    single = dict(
        name="M0-s17",
        seal="k",
        model="id",
        version="v",
        image_ids=["hidden"],
        counts={"T01": [5, 0, 0]},
        trials=[dict(output_file="old")],
    )
    proof = dict(
        seal="k",
        name="M0-s17",
        model="id",
        version="v",
        scope="locked",
        passed=True,
        files_preserved=True,
        historical="h",
        images=40,
        fields=200,
        image_ids_sha256=digest(single["image_ids"]),
        counts_sha256=digest(single["counts"]),
        old_outputs=["old"],
        new_outputs=["other"],
        checks={
            k: True
            for k in ("scores_equal", "output_equal", "counts_equal", "field_equal", "errors_equal")
        },
    )
    verify_replay(proof, single, "h")
    for patch in (
        dict(new_outputs=["old"]),
        dict(model="fake"),
        dict(passed=False),
        dict(checks={}),
        dict(historical="changed"),
        dict(files_preserved=False),
        dict(images=30),
    ):
        with pytest.raises(ValueError):
            verify_replay(dict(proof, **patch), single, "h")


def test_portable_scoring_distinguishes_substitution_from_unread():
    from scripts.audit_m6 import f1, quantile

    assert f1(3, 2, 2) == pytest.approx(0.6)
    assert f1(3, 0, 2) == pytest.approx(0.75)
    assert quantile([3, 1, 4, 2], 0.95) == pytest.approx(3.85)
    for values in ([], [1, float("nan")], [3, float("inf")]):
        with pytest.raises(ValueError):
            quantile(values, 0.5)
