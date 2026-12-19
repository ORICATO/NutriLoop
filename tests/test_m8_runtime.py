import pytest


def step(key, model, deploy, expected):
    return dict(
        phase=key,
        model=model,
        deployment=deploy,
        parser=expected,
        device="gpu" if model == "p" else "cpu",
        post_ms=660,
        display_ms=705,
        engine_ms=400,
        fields="fixed",
        image="same",
    )


def test_machine_checks_cover_release_idle_and_rollback_with_new_revision():
    from nutri.fields.refine import VERSION
    from scripts.m8_runtime import validate_run

    data = [step("cold", "p", "d1", VERSION)] + [
        step("warm", "p", "d1", VERSION) for _ in range(5)
    ]
    data += [
        step("after_idle", "p", "d1", VERSION),
        step("compatibility", "w", "d2", VERSION),
        step("restored", "p", "d3", VERSION),
    ]
    result = validate_run(data, "p", "w", True, 180.3)
    assert result["warm_median_ms"] == 705 and result["n"] == 9
    assert result["original"] == "d1" and result["restored"] == "d3"
    for change in [
        dict(model="w"),
        dict(deployment="d1"),
        dict(parser="v1"),
        dict(fields="changed"),
        dict(image="mismatch"),
        dict(post_ms=-1),
    ]:
        with pytest.raises(ValueError):
            validate_run([*data[:-1], dict(data[-1], **change)], "p", "w", True, 180)
    with pytest.raises(ValueError):
        validate_run(data, "p", "w", True, 179.9)
    with pytest.raises(ValueError):
        validate_run(data[1:], "p", "w", True, 181)


def test_compatibility_parser_requires_validated_w16_receipt_without_mutating_gpu_policy():
    from scripts.m8_desk import enable_fallback

    source = dict(models=["p"], version="v2")
    verified = dict(
        parent="p",
        parser="v2",
        gate=dict(passed=True),
        runs=dict(
            w16=dict(
                summary=dict(
                    model="w", mode="w16", device="cpu", full=dict(field_f1=0.9)
                )
            )
        ),
    )
    approved = enable_fallback(source, verified)
    assert approved["models"] == ["p", "w"] and source["models"] == ["p"]
    assert enable_fallback(source, dict(verified, gate=dict(passed=False)))[
        "models"
    ] == ["p"]
    with pytest.raises(ValueError):
        enable_fallback(source, dict(verified, parent="other"))
    with pytest.raises(ValueError):
        enable_fallback(source, dict(verified, parser="other"))
