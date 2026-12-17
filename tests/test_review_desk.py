"""Exercise the same folder and encrypted inbox workflow the group owner will use."""

import json

import pytest


def inbox(tmp_path, five):
    from test_review_edits import request_case

    from nutri.data.intake import store_bytes
    from nutri.handoff.archive import member_key
    from nutri.handoff.crypto import write_return
    from scripts.offline_review import setup

    c, book, batch, reply, _ = request_case(tmp_path, five)
    desk, private = tmp_path / "desk", tmp_path / "private"
    setup(desk)
    private.mkdir()
    batch["id"] = reply["id"] = "5" * 24
    key = member_key(private, batch["actor"])
    store_bytes(private / "batches" / (batch["id"] + ".json"), json.dumps(batch).encode())
    reply["items"][0]["message"] = "<img onerror=alert(0)>小数点"
    file = desk / "回传放这里" / "feedback.nlreturn"
    file.write_bytes(write_return(key, reply))
    return c, book, private, desk, file, key, reply


def test_owner_files_and_import_journal(tmp_path, five):
    from scripts.offline_review import history_page, receive

    c, book, private, desk, file, key, reply = inbox(tmp_path, five)
    assert len(list(desk.glob("*.cmd"))) >= 3
    assert not list((desk / "待分发").iterdir())
    assert key not in history_page(book)
    assert receive(book, private, desk, dry_run=True)[0]["applied"] == 1
    assert not (private / "receipts").exists() and c.posts == 1
    assert receive(book, private, desk, dry_run=False)[0]["applied"] == 1
    assert receive(book, private, desk, dry_run=False)[0]["already_applied"] == 1
    page = history_page(book)
    for expected in ["8.4 克", "9.4 克", "238", "demo-01", "小数点", "01", "02"]:
        assert expected in page
    assert "<img" not in page and key not in page
    assert c.posts == 2 and len(list((private / "receipts").glob("*.json"))) == 1
    assert (desk / "仅组长保留" / "复核修改记录.html").read_text() == page


def test_check_all_deliveries_before_writing(tmp_path, five):
    from nutri.handoff.crypto import write_return
    from scripts.offline_review import receive

    c, book, private, desk, file, key, reply = inbox(tmp_path, five)
    invalid = file.parent / "wrong.nlreturn"
    invalid.write_bytes(b"bad")
    with pytest.raises(ValueError):
        receive(book, private, desk, dry_run=False)
    assert c.posts == 1 and book.counts()["submitted"] == 1
    reply["items"][0]["message"] = "另一个版本"
    invalid.write_bytes(write_return(key, reply))
    with pytest.raises(ValueError, match="同一成员|多份"):
        receive(book, private, desk, dry_run=False)
    assert c.posts == 1 and book.counts()["submitted"] == 1


def test_missing_key_cannot_regenerate_on_import(tmp_path, five):
    from scripts.offline_review import receive

    c, book, private, desk, file, key, reply = inbox(tmp_path, five)
    secret = private / (reply["actor"] + ".key")
    secret.rename(private / "missing")
    with pytest.raises(ValueError):
        receive(book, private, desk, dry_run=True)
    assert not secret.exists()
    assert c.posts == 1


def test_replaced_encrypted_file_rejected_before_application(tmp_path, five):
    from nutri.handoff.crypto import write_return
    from scripts.handoff import apply_file
    from scripts.offline_review import receive

    c, book, private, desk, file, key, reply = inbox(tmp_path, five)
    verified = receive(book, private, desk, dry_run=True)[0]
    reply["items"][0]["message"] = "另一份进度"
    file.write_bytes(write_return(key, reply))
    with pytest.raises(ValueError, match="文件.*变化"):
        apply_file(book, private, file, False, expected_sha=verified["file_sha256"])
    with pytest.raises(ValueError, match="文件.*变化"):
        receive(book, private, desk, dry_run=False)
    assert book.counts()["submitted"] == 1 and c.posts == 1
    assert receive(book, private, desk, dry_run=True)[0]["applied"] == 1
    assert receive(book, private, desk, dry_run=False)[0]["applied"] == 1


def test_edit_file_reports_both_outcomes_and_progress(tmp_path, five):
    from nutri.handoff.crypto import write_return
    from scripts.handoff import apply_file

    _, book, private, desk, file, key, reply = inbox(tmp_path, five)
    assert apply_file(book, private, file, True)["outcomes"] == dict(
        approved=1, returned=0, assigned=1
    )
    row = reply["items"][0]
    row["accept"] = False
    del row["regions"], row["confirmed"]
    file.write_bytes(write_return(key, reply))
    assert apply_file(book, private, file, True)["outcomes"] == dict(
        approved=0, returned=1, assigned=1
    )


def test_submission_only_book_does_not_recover_a_pending_write(tmp_path, five):
    from test_review_edits import request_case

    from scripts.offline_review import require_clean

    c, book, batch, reply, _ = request_case(tmp_path, five)
    require_clean(book.root)
    with book.db() as db:
        db.execute("INSERT INTO outbox VALUES('demo-01',1,'01','t','[]')")
    with pytest.raises(ValueError, match="尚未"):
        require_clean(book.root)
    assert c.posts == 1
