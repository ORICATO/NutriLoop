"""The replay and training routes do not share data directories."""

import pytest


def test_training_controller_has_no_access_to_service_or_vault_environment(tmp_path):
    from scripts.m7_retrain import training_root

    home = tmp_path / ("a" * 64)
    home.mkdir()
    binding = "b" * 64
    root = training_root(home, binding, {})
    assert root == home / "m7/private/retrain" / binding
    for bad in ("..", "unknown", "A" * 64, "." * 64):
        with pytest.raises(ValueError):
            training_root(home, bad, {})
    for name in ("NUTRI_M7_VAULT", "NUTRI_M7_OPERATOR", "NUTRI_M7_MEDIA"):
        with pytest.raises(ValueError):
            training_root(home, binding, {name: "private"})
    for blocked in ("evaluation", "data/test", "data/validation", "m2/private/frozen"):
        p = root / blocked
        p.mkdir(parents=True)
        with pytest.raises(ValueError):
            training_root(home, binding, {})
        p.rmdir()
    (root / "data").rmdir()
    (root / "data").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        training_root(home, binding, {})


def test_post_train_evidence_requires_both_models_equal_and_real_updates():
    from scripts.m7_retrain import verify_updates

    block = dict(steps=10, changed_parameters=1, file_equal=True, parameters={"equal": True})
    assert verify_updates(dict(det=block, rec=block)) == dict(
        all_parameters_equal=True, all_files_equal=True
    )
    for bad in (
        {},
        {"det": block},
        {"det": dict(block, changed_parameters=0), "rec": block},
        {"det": block, "rec": dict(block, steps=0)},
    ):
        with pytest.raises(ValueError):
            verify_updates(bad)
    changed = dict(block, parameters={"equal": False}, file_equal=False)
    assert verify_updates(dict(det=changed, rec=block)) == dict(
        all_parameters_equal=False, all_files_equal=False
    )
    assert verify_updates(dict(det=dict(block, file_equal=False), rec=block)) == dict(
        all_parameters_equal=True, all_files_equal=False
    )


def test_user_retrain_is_explicit_and_is_not_triggered_by_normal_start():
    from scripts.assets import ROOT
    from scripts.bundle_contract import REQUIRED

    for name in ("retrain.cmd", "scripts/m7_retrain.py"):
        assert "project/" + name in REQUIRED
    text = (ROOT / "retrain.cmd").read_text()
    assert "scripts.m7_launch retrain" in text and "%*" not in text
    assert "retrain" not in (ROOT / "start.cmd").read_text()
