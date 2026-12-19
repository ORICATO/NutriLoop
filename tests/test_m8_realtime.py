from copy import deepcopy

import pytest


def test_protocol_checks_empty_prediction_geometry_and_model(five):
    from nutri.studio.codec import encode
    from scripts.m8_realtime import compare_outputs

    tasks = [dict(data=dict(image_id=x)) for x in ("T01", "T02", "T03", "T04")]
    proposals = {
        t["data"]["image_id"]: encode(five, 350, 250) if i < 3 else []
        for i, t in enumerate(tasks)
    }
    observed = [
        dict(model_version="net", result=r, score=0.0) for r in proposals.values()
    ]
    x = compare_outputs(tasks, observed, proposals, "net")
    assert x["with_hints"] == 3 and x["no_hints"] == 1 and x["items"] == 4
    for delta in (dict(model_version="older"), dict(result=[])):
        changed = deepcopy(observed)
        changed[0].update(delta)
        with pytest.raises(ValueError):
            compare_outputs(tasks, changed, proposals, "net")
    with pytest.raises(ValueError):
        compare_outputs(
            [*tasks[:3], dict(data=dict(image_id="P02"))], observed, proposals, "net"
        )
    with pytest.raises(ValueError):
        compare_outputs(tasks, observed[:-1], proposals, "net")
    assert "千焦" not in str(x)
