import copy

import pytest


def test_roster_preserves_started_items_and_fair_counts():
    from collections import Counter

    from nutri.handoff.roster import assign

    uids = [f"I{i:04d}" for i in range(70)]
    started = {uids[8]: "01", uids[12]: "01", uids[57]: "01"}
    roster = assign("v1", uids, started)
    assert Counter(roster["authors"].values()) == {"01": 24, "02": 23, "03": 23}
    assert all(roster["authors"][x] == a for x, a in started.items())
    assert all(roster["authors"][x] == "01" for x in sorted(set(uids) - set(started))[:21])
    assert roster == assign("v1", uids[::-1], started)
    assert all(
        roster["reviewers"][u] != "" and roster["reviewers"][u] != roster["authors"][u]
        for u in uids
    )
    with pytest.raises(ValueError):
        assign("v1", uids[:-1], started)
    with pytest.raises(ValueError):
        assign("v1", uids, {u: "01" for u in uids[:25]})


def test_tampering_or_wrong_password_cannot_open_an_offline_return():
    from nutri.handoff.crypto import read_return, seal, secret_key, unseal, write_return

    key = secret_key()
    blob = seal(key, b"nutrition", b"fixture")
    assert unseal(key, blob, b"fixture") == b"nutrition"
    assert b"nutrition" not in blob
    for k, data, aad in [
        (secret_key(), blob, b"fixture"),
        (key, blob[:-1] + bytes([blob[-1] ^ 1]), b"fixture"),
        (key, blob, b"other"),
    ]:
        with pytest.raises(ValueError):
            unseal(k, data, aad)
    test = {"actor": "02", "id": "batch", "items": []}
    f = write_return(key, test)
    assert read_return(key, f) == test
    with pytest.raises(ValueError):
        read_return(secret_key(), f)


def test_no_local_task_overlap_and_independent_reviewer(five, tmp_path):
    from test_m2_review_cases import Interrupted, example

    from nutri.handoff.roster import roster_for
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import Book

    plan = roster_for("v", {"demo-01": "02"})
    client = Interrupted()
    b = Book(tmp_path, "v", {"validation": client}, {"demo-01": (example(), 11)}, roster=plan)
    assert not b.pending("01", "label") and b.pending("02", "label") == ["demo-01"]
    with pytest.raises(ValueError):
        b.label("demo-01", "01", 0, link_rows(five), True)
    b.label("demo-01", "02", 0, link_rows(five), True)
    assert not b.pending("02", "review") and not b.pending("01", "review")
    assert b.pending("03", "review") == ["demo-01"]
    with pytest.raises(ValueError):
        b.review("demo-01", "02", 1, True, "")
    b.review("demo-01", "03", 1, True, "")
    assert b.counts()["approved"] == 1


def test_replay_duplicate_and_changed_return_guards(five, tmp_path):
    from dataclasses import asdict

    from test_m2_review_cases import Interrupted, example

    from nutri.handoff.roster import roster_for
    from nutri.handoff.workflow import apply_return
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import Book

    b = Book(
        tmp_path,
        "v",
        {"validation": Interrupted()},
        {"demo-01": (example(), 11)},
        roster=roster_for("v", {"demo-01": "02"}),
    )
    batch = dict(id="batch", mode="label", actor="02", split="v", jobs={"demo-01": 0})
    entries = [asdict(t) for t in link_rows(five)]
    msg = dict(
        id="batch",
        mode="label",
        actor="02",
        split="v",
        items=[{"uid": "demo-01", "revision": 0, "regions": entries, "confirmed": True}],
    )
    for key, value in (("actor", "03"), ("mode", "review"), ("id", "unknown"), ("split", "v2")):
        with pytest.raises(ValueError):
            apply_return(b, batch, dict(msg, **{key: value}))
    unallowed = copy.deepcopy(msg)
    unallowed["items"][0]["uid"] = "other"
    with pytest.raises(ValueError):
        apply_return(b, batch, unallowed)
    with pytest.raises(ValueError):
        apply_return(b, batch, dict(msg, items=msg["items"] * 2))
    broken = copy.deepcopy(msg)
    broken["items"][0]["confirmed"] = False
    with pytest.raises(ValueError):
        apply_return(b, batch, broken)
    assert b.counts()["submitted"] == 0
    assert apply_return(b, batch, msg) == dict(applied=1, already_applied=0)
    assert apply_return(b, batch, msg) == dict(applied=0, already_applied=1)
    different = copy.deepcopy(msg)
    different["items"][0]["regions"][2]["text"] = "X"
    with pytest.raises(ValueError):
        apply_return(b, batch, different)
    assert b.counts()["submitted"] == 1
    rev = dict(id="review", mode="review", actor="03", split="v", jobs={"demo-01": 1})
    reply = dict(
        id="review",
        mode="review",
        actor="03",
        split="v",
        items=[dict(uid="demo-01", revision=1, accept=True, message="")],
    )
    assert apply_return(b, rev, reply)["applied"] == 1
    assert b.counts()["approved"] == 1
    assert apply_return(b, rev, reply)["already_applied"] == 1
    assert apply_return(b, batch, msg)["already_applied"] == 1
