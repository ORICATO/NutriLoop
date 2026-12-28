from copy import deepcopy
from itertools import product

import pytest

from test_m9_check import valid_block


def packet():
    main = valid_block()
    trials = {}
    for key in ("R0", "R3A", "R3B", "R3C"):
        trials[key] = {}
        for seed in main["seeds"]:
            old = main["records"][key][str(seed)]
            trials[key][str(seed)] = dict(
                model=old["model"],
                predictions="2" * 64,
                outcomes={
                    k: [[5, 0, 0, 5, 0, "CCCCC"] for _ in range(69)] for k in ("baseline", "full")
                },
            )
    body = dict(
        schema=1,
        scope="unused_public_ai_reading",
        human_verified=False,
        reference="3" * 64,
        plan=main["plan"],
        candidates=267,
        positions=267,
        included=69,
        repeat=20,
        exclusions={"crop": 198},
        basis=dict(g=51, ml=11, serving=7),
        records=trials,
    )
    return main, body


def test_extra_cannot_be_reported_as_independent_human_truth_or_replace_the_primary():
    from scripts.m9_check import verify_extra

    main, d = packet()
    verify_extra(main, d)
    for change in (
        dict(human_verified=True),
        dict(positions=266),
        dict(repeat=70),
        dict(scope="locked"),
        dict(exclusions={"crop": 1}),
        dict(plan="0" * 64),
        dict(included=70),
        dict(basis=dict(g=69, ml=1, serving=0)),
    ):
        with pytest.raises(ValueError):
            verify_extra(main, dict(d, **change))
    for key, seed in product(("R0", "R3C"), ("17", "131")):
        bad = deepcopy(d)
        bad["records"][key][seed]["model"] = "0" * 64
        with pytest.raises(ValueError):
            verify_extra(main, bad)
        bad = deepcopy(d)
        bad["records"][key][seed]["outcomes"]["full"].pop()
        with pytest.raises(ValueError):
            verify_extra(main, bad)


def test_extra_comparison_uses_matching_products_and_records_both_parsers():
    from scripts.m9_check import extra_summary

    main, d = packet()
    for seed in d["records"]["R3A"].values():
        seed["outcomes"]["full"] = [[4, 0, 1, 5, 0, "RCCCC"]] * 69
    results = extra_summary(main, d, draw_count=100)
    assert results["full"]["C-A"]["mean_pp"] == pytest.approx(100 / 9)
    assert results["full"]["C-A"]["ci95"] == pytest.approx([100 / 9, 100 / 9])
    assert results["baseline"]["C-A"]["verdict"] == "uncertain"
    assert results["full"]["metrics"]["R3A"]["nrv"] == 1
    assert results["full"]["metrics"]["R3A"]["tables"] == 0


def test_no_assessment_with_unsealed_metadata_or_training_overlap(tmp_path):
    from scripts.m9_extra import check_reference
    from nutri.studio.client import digest
    from scripts.assets import sha

    image = tmp_path / "001.png"
    image.write_bytes(b"unit-test-stand-in")
    study = {"order": [dict(product_group="new", uid="a")]}
    data = dict(
        assets={"1": sha(image)},
        entries=[{"index": 1}],
        scope="unused_public_ai_reading",
        code="abc",
        human_verified=False,
        study=digest(study),
    )
    checked = dict(data, signature=digest(data))
    check_reference(checked, study, "abc", tmp_path, set())
    for altered in (dict(checked, human_verified=True), dict(checked, signature="x")):
        with pytest.raises(ValueError):
            check_reference(altered, study, "abc", tmp_path, set())
    with pytest.raises(ValueError):
        check_reference(checked, study, "abc", tmp_path, {"new"})
    image.write_bytes(b"different image")
    with pytest.raises(ValueError):
        check_reference(checked, study, "abc", tmp_path, set())


def test_committed_receipt_cannot_switch_protocol_or_reference_after_scoring(tmp_path):
    from scripts.m9_check import verify_commitment, sha

    source = tmp_path / "code.py"
    source.write_bytes(b"locked")
    main, extra = packet()
    main["protocol"] = {"code.py": sha(source)}
    main["scoring"] = {}
    ref = dict(
        plan=main["plan"],
        primary=main["primary"],
        products=main["products"],
        seeds=main["seeds"],
        protocol=main["protocol"],
        scoring={},
        supplementary=dict(
            reference=extra["reference"],
            included=69,
            positions=267,
            repeat=20,
            human_verified=False,
            exclusions=extra["exclusions"],
        ),
    )
    verify_commitment(ref, main, extra, root=tmp_path)
    for bad in [
        dict(extra, reference="8" * 64),
        dict(extra, human_verified=True),
        dict(extra, included=70),
    ]:
        with pytest.raises(ValueError):
            verify_commitment(ref, main, bad, root=tmp_path)
    source.write_bytes(b"altered program")
    with pytest.raises(ValueError):
        verify_commitment(ref, main, extra, root=tmp_path)
