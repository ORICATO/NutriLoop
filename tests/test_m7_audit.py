"""Offline audit must reject stale or mixed receipts without opening any test reference."""

import json
from copy import deepcopy

import pytest

from scripts.assets import ROOT


def trial():
    return json.loads((ROOT / "evidence/m7/rehearsal.json").read_text())


def test_rehearsal_does_not_claim_that_two_test_builds_are_the_same_zip():
    from scripts.audit_m7 import audit

    item = trial()
    out = audit(item)
    assert out["scope"] == "local_rehearsal"
    assert out["test_images"] == 40 and out["training_images"] == 30
    assert out["tasks"] == 1 and out["new_training_from_demo"] == 0
    assert out["distinct_builds"] == 2 and not out["target_verified"]
    with pytest.raises(ValueError):
        audit(dict(item, scope="local_release"))


@pytest.mark.parametrize(
    "path,bad",
    [
        (("workflow", "task", "result_sha"), "a" * 64),
        (("workflow", "task", "eligible"), True),
        (("workflow", "stats", "events"), 2),
        (("manual_review", "reviewer"), "AI"),
        (("archive_isolation", "hosts", "cpu", "reference_enabled"), True),
        (("dry_run", "replay_without_authorized_vault"), 200),
        (("retraining", "training_images"), 31),
        (("retraining", "locked_images"), 1),
        (("retraining", "components", "rec", "parameters", "different_values"), 1),
        (("replays", "cpu", "pass_order"), ["forward"]),
        (("replays", "cpu", "checks", "field_equal"), False),
        (("replays", "gpu", "image_ids_sha256"), "0" * 64),
        (("replays", "gpu", "replayed", "field_f1"), 1.0),
        (("replays", "gpu", "delta", "fn"), -1),
        (("replays", "gpu", "release"), "d" * 64),
        (("browsers", "gpu-ref", "script_errors"), ["broken"]),
        (("operator_store_copied",), True),
    ],
)
def test_invalid_qa_evidence_is_rejected(path, bad):
    from scripts.audit_m7 import audit

    item = deepcopy(trial())
    now = item
    for k in path[:-1]:
        now = now[k]
    now[path[-1]] = bad
    with pytest.raises(ValueError):
        audit(item)
