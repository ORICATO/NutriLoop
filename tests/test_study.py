"""Enforce blind, one-view, two-arm offline timing."""

import zipfile

import pytest


def samples(folder):
    from PIL import Image

    from scripts.assets import sha

    rows = {}
    for i in range(12):
        uid = "T%02d" % i
        p = folder / (uid + ".png")
        Image.new("RGB", (350, 250), (160 + i, 211, 248)).save(p)
        rows[uid] = dict(
            uid=uid,
            revision=0,
            width=350,
            height=250,
            path=p,
            asset_sha256=sha(p),
            message="",
            regions=[
                dict(
                    region_id="table",
                    image_id=uid,
                    kind="table",
                    text="",
                    readability="readable",
                    box=[1, 1, 348, 245],
                )
            ],
            reference="MUST_NOT_APPEAR",
        )
    return rows


def test_envelopes_hide_all_suggestions_on_manual_items(tmp_path):
    from nutri.handoff.study import inspect_study, issue

    rows = samples(tmp_path)
    private = tmp_path / "private"
    seen = {}
    for actor in ("02", "03"):
        z = issue(rows, "split", "model", actor, private, tmp_path)
        assert issue(rows, "split", "model", actor, private, tmp_path) == z
        key = (private / (actor + ".key")).read_text()
        header = inspect_study(z, key)
        assert header["mode"] == "timing" and header["actor"] == actor
        assert "MUST_NOT_APPEAR" not in str(header)
        for r in header["tasks"]:
            seen.setdefault(r["uid"], []).append(r["condition"])
            assert bool(r["regions"]) == (r["condition"] == "assisted")
        with zipfile.ZipFile(z) as f:
            html = f.read("START.html").decode()
            assert "fetch(" not in html and key not in html and "开始计时" in html
            assert "connect-src 'none'" in html and "修改已保存" not in html
    assert all(set(pair) == {"manual", "assisted"} for pair in seen.values())
    with pytest.raises(ValueError):
        issue(rows, "split", "model", "01", private, tmp_path)


def test_require_real_returns_consistent_with_manifest(tmp_path):
    from nutri.handoff.study import inspect_study, issue, validate_response

    rows = samples(tmp_path)
    private = tmp_path / "private"
    archive = issue(rows, "s", "m", "02", private, tmp_path)
    header = inspect_study(archive, (private / "02.key").read_text())
    reply = {k: header[k] for k in ("id", "mode", "actor", "split")}
    reply["items"] = [
        dict(
            annotator="02",
            uid=r["uid"],
            revision=0,
            condition=r["condition"],
            active_ms=5000,
            wait_ms=30,
            pause_ms=50,
            total_ms=5080,
            confirmed=True,
            regions=rows[r["uid"]]["regions"],
            pauses=1,
            restores=0,
        )
        for r in header["tasks"]
    ]
    assert len(validate_response(header, reply)) == 12
    import copy

    for change in (
        {"annotator": "03"},
        {"active_ms": 0},
        {"confirmed": False},
        {"condition": "unknown"},
        {"uid": "other"},
        {"regions": []},
    ):
        wrong = copy.deepcopy(reply)
        wrong["items"][0].update(change)
        with pytest.raises(ValueError):
            validate_response(header, wrong)
    with pytest.raises(ValueError):
        validate_response(header, dict(reply, items=reply["items"][:-1]))
