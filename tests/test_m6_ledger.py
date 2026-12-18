"""A/B pairing tests with artificial counts, never real held-out labels."""

import pytest


def toy():
    from nutri.release.catalog import planned

    samples = [f"T{i:02d}" for i in range(1, 41)]
    rows = []
    for r in planned():
        hits = 3 + int(r["strategy"] == "B" and r["round"] > 0)
        counts = {i: [hits, 0, 5 - hits] for i in samples}
        errors = {
            i + "/" + str(j): "correct" if j < hits else "amount_or_row"
            for i in samples
            for j in range(5)
        }
        f = 2 * hits / (5 + hits)
        m = dict(
            map50=0.8,
            field="m",
            text=dict(accuracy=0.7, cer=0.1),
            e2e=dict(
                tp=40 * hits,
                fp=0,
                fn=40 * (5 - hits),
                reference_fields=200,
                coverage=hits / 5,
                f1=f,
                nrv_accuracy=0.7,
            ),
            table_accuracy=0.5,
            latency={"elapsed_ms": dict(p50_ms=50.0, p95_ms=100.0)},
            manual_text=dict(f1=0.85),
            manual_ocr=dict(f1=0.82),
            serious_basis_or_unit=0,
        )
        rows.append(
            dict(
                **r,
                metrics=m,
                scope="locked",
                seal="a" * 64,
                version="v",
                counts=counts,
                errors=errors,
                image_ids=list(samples),
                measurements=40 if r["device"] == "gpu" else 80,
            )
        )
    return rows


def test_primary_is_mean_of_three_paired_differences_and_shared_resamples():
    from nutri.experiment.ledger import summarize

    rows = toy()
    s = summarize(rows)
    expected = 4 * 2 / 9 - 6 / 8
    assert s["primary"]["delta"] == pytest.approx(expected)
    assert s["primary"]["interval"] == pytest.approx([expected, expected])
    assert s["primary"]["groups"] == 40 and s["primary"]["draws"] == 5000
    assert len(s["paired"]) == 9 and s["primary"]["scope"] == "locked"
    assert len(s["groups"]) == 7 and len(s["profiles"]) == 25
    b = s["profiles"]["M-F1-s17"]
    assert b["resolved"] == {"amount_or_row": 40} and b["regressed"] == {}
    assert b["gain_pp_per_image"] == pytest.approx(expected * 5)
    assert s["measurements"] == 1160
    assert s["groups"]["R1-B"]["images"] == 50 and s["groups"]["R1-B"]["field_f1"] == pytest.approx(
        8 / 9
    )


@pytest.mark.parametrize(
    "bad",
    [
        "mixed",
        "wrong_seed",
        "missing",
        "identity",
        "ref",
        "timing",
        "count",
        "budget",
        "unpaired",
        "previous",
    ],
)
def test_invalid_records_never_create_a_leaderboard(bad):
    from nutri.experiment.ledger import summarize

    rows = toy()
    if bad == "mixed":
        rows[0]["scope"] = "validation"
    if bad == "wrong_seed":
        rows[2]["seed"] = 17
    if bad == "missing":
        rows.pop()
    if bad == "identity":
        rows[10]["model"] = "x"
    if bad == "ref":
        rows[6]["version"] = "other"
    if bad == "timing":
        rows[-1]["measurements"] = 40
    if bad == "count":
        rows[0]["counts"]["T01"][0] += 1
    if bad == "budget":
        rows[5]["training"]["images"] = 99
    if bad == "unpaired":
        rows[4]["image_ids"][0] = "wrong"
    if bad == "previous":
        rows[9]["increment"]["previous_model"] = "other"
    with pytest.raises((ValueError, PermissionError)):
        summarize(rows)
