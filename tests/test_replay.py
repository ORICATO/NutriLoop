"""Release gates use toy artifacts only. No test has a reason to touch a locked answer."""

from __future__ import annotations

import json

import pytest


def tiny(tmp_path):
    from nutri.release.replay import freeze_index

    from scripts.assets import sha

    root = tmp_path / "registry"
    root.mkdir()
    (root / "det.pt").write_bytes(b"fixture detected")
    (root / "rec.data").write_bytes(b"fixture recognised")
    hashes = {"registry/" + p.name: sha(p) for p in root.iterdir()}
    body = dict(
        scope="locked",
        models=[dict(name="M0-s17", model="old")],
        hashes=dict(home=hashes, project={}),
        policy={"warmup": 5},
    )
    return body, freeze_index(tmp_path, body)


def test_unsealed_cannot_read_answers_or_replay(tmp_path):
    from nutri.release.replay import replay

    with pytest.raises(PermissionError):
        replay("M0-s17", "a" * 64, home=tmp_path)
    assert not (tmp_path / "evaluation").exists()


@pytest.mark.parametrize(
    "corruption", ["rewrite", "swap", "delete", "alias", "unknown", "wrong_key", "link"]
)
def test_guard_rejects_unlisted_or_modified_before_inference(tmp_path, corruption):
    from nutri.release.replay import authorize, replay

    body, key = tiny(tmp_path)
    assert authorize(tmp_path, "M0-s17", key) == body
    label = "M0-s17"
    if corruption == "rewrite":
        p = tmp_path / "audit/m6/seal.json"
        o = json.loads(p.read_text())
        o["body"]["policy"]["warmup"] = 0
        p.write_text(json.dumps(o))
    if corruption == "swap":
        (tmp_path / "registry/det.pt").write_bytes(b"another set")
    if corruption == "delete":
        (tmp_path / "registry/rec.data").unlink()
    if corruption == "alias":
        label = "../M0-s17"
    if corruption == "unknown":
        label = "unregistered"
    if corruption == "wrong_key":
        key = "0" * 64
    if corruption == "link":
        src = tmp_path / "registry/det.pt"
        alt = tmp_path / "same"
        src.rename(alt)
        src.symlink_to(alt)
    with pytest.raises(PermissionError):
        replay(label, key, home=tmp_path)
    assert not (tmp_path / "evaluation").exists()


def test_seal_once_and_reject_outside_reference(tmp_path):
    from nutri.release.replay import authorize, freeze_index

    body, key = tiny(tmp_path)
    assert freeze_index(tmp_path, body) == key
    with pytest.raises((PermissionError, ValueError)):
        freeze_index(tmp_path, dict(body, policy={"warmup": 9}))
    assert authorize(tmp_path, "M0-s17", key) == body
    with pytest.raises((PermissionError, ValueError)):
        freeze_index(
            tmp_path / "other",
            dict(body, hashes=dict(home={"../registry/det.pt": "x"}, project={})),
        )
