"""M1 cannot be signed off by an import, a stale device result, or a passing subset."""

import json
import shutil

import pytest


def test_replayable_m1_artifacts():
    from scripts.verify_m1 import BUNDLE, verify

    status = verify(BUNDLE)
    assert status["eligible_for_training"] == 0 and status["next"] == "M2"
    assert status["priority"] == 328 and status["confirmed_budget"] is False
    assert status["synthetic_f1_swapped"] == pytest.approx(0.60)


@pytest.mark.parametrize(
    "filename,key,value",
    [
        ("host.json", "device", "cpu"),
        ("quality.json", "formal_split_frozen", True),
        ("quality.json", "registered_for_training", 1),
        ("dev-cells.json", "human_reviewed", True),
        ("platform.json", "fastapi_testclient", False),
        ("synthetic-fields.json", "training_eligible", True),
    ],
)
def test_receipt_must_be_consistent(tmp_path, filename, key, value):
    from scripts.verify_m1 import BUNDLE, verify

    dest = tmp_path / "audit"
    shutil.copytree(BUNDLE, dest)
    path = dest / filename
    data = json.loads(path.read_text())
    data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify(dest)


def test_no_missing_or_skipped_tests():
    from scripts.verify_m1 import test_counts

    assert test_counts(".. [100%]\n3 passed in 1.17s\n") == 3
    for s in ["1 failed, 2 passed in 1.0s", "3 passed, 1 skipped in 9.2s", "no tests ran in 0.1s"]:
        with pytest.raises(ValueError):
            test_counts(s)
