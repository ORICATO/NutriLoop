from copy import deepcopy

import pytest


def test_recompute_anonymous_counts_rejects_wrong_units_or_denominators():
    from scripts.m8_check import check_scores, read

    base = read("validation")["ablation"]["full"]
    check_scores(base, 30)
    for change in (
        dict(tp=131),
        dict(nrv_correct=139),
        dict(field_f1=0.99),
        dict(nrv_emitted=130),
        dict(amount_emitted=111),
        dict(tables_exact=31),
        dict(images=31),
    ):
        with pytest.raises(ValueError):
            check_scores(dict(base, **change), 30)


def test_external_score_is_bound_to_three_real_assignments_and_no_test_data():
    from scripts.m8_check import check_pilot, read

    x = read("independent")
    v = read("validation")
    check_pilot(x, v)
    for path, value in [
        (("protocol", "model"), "x"),
        (("protocol", "inputs"), ["P01", "P02", "P03", "P04"]),
        (("human", "receipts"), 23),
        (("human", "timing", "assisted", "missed"), 45),
        (("human", "timing", "saved_fraction"), 0.9),
        (("external", "changes", "nrv", "repaired"), 99),
    ]:
        copy = deepcopy(x)
        target = copy
        for p in path[:-1]:
            target = target[p]
        target[path[-1]] = value
        with pytest.raises(ValueError):
            check_pilot(copy, v)


def test_tail_latency_and_sample_mean_are_recomputed():
    from scripts.m8_check import percentile

    assert percentile([2, 1, 3, 5, 4], 0.95) == pytest.approx(4.8)
    for invalid in ([], [None], [float("nan")], [0], [-1]):
        with pytest.raises(ValueError):
            percentile(invalid, 0.95)


def test_checksum_manifest_rejects_path_escape_and_corruption(tmp_path):
    from scripts.m8_check import check_hashes, sha

    a = tmp_path / "example.md"
    a.write_text("data")
    hashes = {"example.md": sha(a)}
    check_hashes(tmp_path, hashes)
    for path in (
        "../example.md",
        "x/../example.md",
        "/example.md",
        "C:/example.md",
        "example.md:stream",
        "x\\data",
    ):
        with pytest.raises(ValueError):
            check_hashes(tmp_path, {path: sha(a)})
    a.write_text("changed")
    with pytest.raises(ValueError):
        check_hashes(tmp_path, hashes)


def test_fit_cannot_be_used_for_admission_or_changed_to_a_fresh_observation():
    from scripts.m8_check import check_fit, read

    trace = read("trace")
    box = dict(
        raw_repeat=1,
        suggested_repeat=1,
        matched=22,
        extra=1,
        missed=0,
        predictions=23,
        reference=22,
    )
    data = dict(
        scope="training_image_only",
        sample="P07",
        job=trace["job"],
        model=trace["trained_model"],
        parent=trace["parent_model"],
        new_test_observations=0,
        used_for_admission=False,
        published=False,
        removed=1,
        before=box,
        after=box,
    )
    check_fit(data, trace)
    for change in (
        dict(used_for_admission=True),
        dict(sample="P03"),
        dict(job="different"),
        dict(new_test_observations=1),
        dict(after=dict(box, extra=5)),
        dict(after=dict(box, raw_repeat=2)),
    ):
        with pytest.raises(ValueError):
            check_fit(dict(data, **change), trace)


def test_prediction_rehearsal_requires_unmodified_proposals_and_real_model_calls():
    from scripts.m8_check import check_realtime

    cached = dict(output_digest="cached", predictions="p", model="m", parser="v2")
    row = dict(
        items=4,
        no_hints=1,
        with_hints=3,
        outputs_sha256="answer",
        batch_ms=400,
        exact_api_match=True,
    )
    measured = dict(
        scope="timing_only",
        model="m",
        suggestions="p",
        parser="v2",
        device="gpu",
        load_ms=6000,
        cached_digest="cached",
        model_calls=8,
        human_submissions=0,
        uses_answers=False,
        orders=[dict(row, direction="forward"), dict(row, direction="reverse")],
    )
    check_realtime(measured, cached)
    for change in [
        dict(model_calls=0),
        dict(uses_answers=True),
        dict(orders=measured["orders"][:1]),
        dict(
            orders=[
                measured["orders"][0],
                dict(measured["orders"][1], outputs_sha256="drift"),
            ]
        ),
    ]:
        with pytest.raises(ValueError):
            check_realtime(dict(measured, **change), cached)
