import pytest


def test_progress_does_not_confuse_software_and_human_acceptance():
    from scripts.m2 import stage

    assert stage(9, 240, False, 0, False) == "screening"
    assert stage(240, 240, False, 0, False) == "awaiting_freeze"
    assert stage(240, 240, True, 0, False) == "labeling"
    assert stage(240, 240, True, 69, False) == "labeling"
    assert stage(240, 240, True, 70, False) == "awaiting_seal"
    assert stage(240, 240, True, 70, True) == "verified"
    with pytest.raises(ValueError):
        stage(240, 240, True, 68, True)
    with pytest.raises(ValueError):
        stage(200, 240, True, 0, False)


def test_checks_real_api_evidence_no_simulated_labels(tmp_path):
    from scripts.assets import ROOT
    from scripts.m2 import check_roundtrip

    p = ROOT / "evidence/m2"
    assert check_roundtrip(p)["boxes"] == 17
    import shutil

    shutil.copytree(p, tmp_path / "copy")
    example = tmp_path / "copy/example/rec_train.txt"
    example.write_text(example.read_text().replace("49.8g", "498g"))
    with pytest.raises(ValueError):
        check_roundtrip(tmp_path / "copy")


def test_no_synthetic_seal_or_heldout_overlap_even_with_valid_json(tmp_path):
    from nutri.train.supervise import atomic_json
    from scripts.m2 import check_roles

    v = "fake"
    atomic_json(
        tmp_path / "audit/m2/reference-receipt.json",
        {
            "split": v,
            "roles": {
                "test": {"count": 40, "fields": 200},
                "validation": {"count": 30, "fields": 150},
            },
        },
    )
    with pytest.raises(ValueError):
        check_roles(tmp_path, v, {"validation": 30, "test": 40})
