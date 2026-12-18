"""Only explicit, revision-bound AI corrections may re-enter the real reviewer queue."""

from dataclasses import asdict, replace

import pytest


def test_returned_text_can_be_repaired_but_never_auto_approved(tmp_path, five):
    from test_m2_review_cases import Interrupted, example

    from nutri.experiment.review import RoundBook, submit_returned
    from nutri.studio.codec import link_rows
    from nutri.studio.cold import import_drafts

    uid = "demo-01"
    sample = replace(example(), usage="pool", batch="R1")

    class Platform(Interrupted):
        def task(self, tid):
            task = super().task(tid)
            task["data"].update(dataset="split", source_digest=sample.sanitized_sha256)
            return task

    c = Platform()
    book = RoundBook(tmp_path / "log", "split", {"pool": c}, {uid: (sample, 11)}, 1, [uid])
    rows = link_rows(five)
    book.draft(uid, rows)
    proposal = dict(
        uid=uid,
        image_sha256=sample.sanitized_sha256,
        prior_revision=2,
        regions=[asdict(replace(r, text="9.4 克") if r.region_id == "a2" else r) for r in rows],
    )
    with pytest.raises(ValueError):
        submit_returned(book, [proposal])
    book.confirm(
        dict(uid=uid, operator="01", revision=1, accept=False, message="核对", active_ms=1730)
    )
    assert book.counts()["returned"] == 1 and book.durations() == {uid: 1730}
    # Restarting the desk with the original draft folder may not resubmit a rejected label.
    assert import_drafts(book, tmp_path / "absent", new_only=True) == 0
    for bad in (
        dict(prior_revision=1),
        dict(image_sha256="other"),
        dict(uid="else"),
        dict(confirmed=True),
    ):
        with pytest.raises(ValueError):
            submit_returned(book, [dict(proposal, **bad)])
    assert submit_returned(book, [proposal]) == [uid]
    assert book.pending("01", "review") == [uid] and book.counts()["approved"] == 0
    assert "9.4 克" in book.state(uid)["payload"] and c.posts == 2
    with pytest.raises(ValueError):
        submit_returned(book, [proposal])
    book.confirm(
        dict(
            uid=uid,
            operator="01",
            revision=3,
            accept=True,
            confirmed=True,
            message="",
            regions=proposal["regions"],
            active_ms=2200,
        )
    )
    assert book.counts()["approved"] == 1 and book.durations() == {uid: 3930}
    with pytest.raises(ValueError):
        submit_returned(book, [proposal])
