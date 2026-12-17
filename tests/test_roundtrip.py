import json

import pytest


def test_a16_uses_real_off_candidates_not_ground_truth():
    from scripts.assets import HOME
    from scripts.roundtrip import suggestions

    src = json.loads((HOME / "audit/inventory.json").read_text())
    row = next(x for x in src if x["uid"] == "A4242")
    before, notes, score = suggestions(row)
    assert 0 < score <= 1 and len(before) == len(notes) == 17
    changes = {(a.text, b.text) for a, b in zip(before, notes) if a.text != b.text}
    assert ("49.8gp", "49.8g") in changes and ("每100gp", "每100g") in changes
    with pytest.raises(ValueError):
        suggestions(dict(row, audit_viewed=False))
    with pytest.raises(ValueError):
        suggestions(dict(row, uid="A9999"))
