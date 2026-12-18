"""Even a manifest-consistent, fabricated derivative must not replace approved content."""

from dataclasses import replace

import pytest
from PIL import Image


def test_two_training_views_are_checked_against_the_same_review(tmp_path, five):
    from test_snapshot import fixture

    from nutri.data.snapshot import build_diagnostic, verify_snapshot
    from nutri.experiment.derivatives import verify_derivatives

    r = fixture(tmp_path, five)
    snap = build_diagnostic([r], home=tmp_path)
    manifest = verify_snapshot(snap.root)
    actual = verify_derivatives(snap.root, manifest, {"demo-01": r}, {}, check_fields=False)
    assert (
        actual["checked_images"] == 1
        and actual["checked_texts"] == 16
        and actual["checked_boxes"] == 17
    )
    with pytest.raises(ValueError):
        verify_derivatives(
            snap.root,
            manifest,
            {"demo-01": replace(r, approval={"fake": 1})},
            {},
            check_fields=False,
        )
    files = (
        ("annotations.jsonl", lambda s: s.replace("8.4 克", "84 克")),
        ("rec_train.txt", lambda s: s.replace("8.4 克", "84 克")),
        ("labels/demo-01.txt", lambda s: str((int(s[0]) + 1) % 5) + s[1:]),
        ("labels/demo-01.txt", lambda s: s.replace(s.split()[1], "0.00001", 1)),
    )
    for name, tamper in files:
        p = snap.root / name
        old = p.read_text()
        assert tamper(old) != old
        p.write_text(tamper(old))
        with pytest.raises(ValueError):
            verify_derivatives(snap.root, manifest, {"demo-01": r}, {}, check_fields=False)
        p.write_text(old)
    rel = (snap.root / "rec_train.txt").read_text().splitlines()[0].split("\t")[0]
    with Image.open(snap.root / rel) as cropped:
        size = cropped.size
    Image.new("RGB", size, "black").save(snap.root / rel)
    with pytest.raises(ValueError):
        verify_derivatives(snap.root, manifest, {"demo-01": r}, {}, check_fields=False)
