"""Verify the reviewer can edit a real rectangle and text, import and resume offline."""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

from nutri.handoff.archive import inspect_zip, issue
from nutri.handoff.review import collect_plan
from nutri.studio.reference import Book
from nutri.studio.service import provision
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT
from scripts.handoff import apply_file
from tests.ui_review import sample_set


def run():
    from playwright.sync_api import expect, sync_playwright

    with tempfile.TemporaryDirectory(dir=HOME / "m2/tmp") as tmp, sync_playwright() as pw:
        h = Path(tmp)
        samples, entries = sample_set(h)
        chrome = next(
            (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1234").rglob(
                "chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(headless=True, executable_path=str(chrome))
        errors = []
        net = []
        private = h / "private"
        with provision(
            h / "platform", "offlinereview", samples, entries, ls_port=18812, desk_port=18813
        ) as (book, secret):
            for uid in samples:
                book.label(uid, "01", 0, entries[uid][1], True)
            roster = collect_plan(book, entries)
            book = Book(book.root, book.split, book.clients, book.jobs, roster=roster)
            from nutri.handoff.review import verify_live
            from scripts.offline_review import publish, receive, setup

            desk = h / "send"
            setup(desk)
            for uid in samples:
                verify_live(book, uid)
            issued = publish(book, entries, private, desk)
            assert issued["originals_verified"] == 2 and len(issued["packets"]) == 2

            def interact(op, should_approve):
                info = issue(book, entries, private, h / "send", op, "review")
                start = h / ("review" + op)
                with zipfile.ZipFile(info["archive"]) as z:
                    z.extractall(start)
                key = (private / (op + ".key")).read_text().strip()
                meta = inspect_zip(info["archive"], key)
                assert meta.get("edit_review") is True
                uid = meta["tasks"][0]["uid"]
                original = book.state(uid)
                result = desk / "回传放这里" / (op + ".nlreturn")

                def launch():
                    ctx = browser.new_context(
                        viewport={"width": 1440, "height": 920}, accept_downloads=True
                    )
                    ctx.set_offline(True)
                    pg = ctx.new_page()
                    pg.set_default_timeout(10000)
                    pg.on("pageerror", lambda e: errors.append(str(e)))
                    pg.on(
                        "request",
                        lambda req: net.append(req.method)
                        if req.url.startswith(("http:", "https:"))
                        else None,
                    )
                    pg.goto((start / "START.html").as_uri())
                    pg.locator("#packet").set_input_files(start / "tasks.nlpack")
                    return ctx, pg

                ctx, pg = launch()
                pg.locator("#pin").fill("A" * 43)
                pg.locator("#unlock").click()
                expect(pg.locator("#offlineError")).to_contain_text("口令不符")
                pg.locator("#pin").fill(key)
                pg.locator("#unlock").click()
                pg.wait_for_selector("#confirm:enabled")
                amount = pg.locator('[data-region="a2"] input')
                expect(amount).to_be_editable()
                expect(amount).to_have_value("84 克")
                if should_approve:
                    pg.locator("#confirm").check()
                    amount.fill("8.4 克")
                    expect(pg.locator("#confirm")).not_to_be_checked()
                    # The paper basis is a mass per 100 g, not a serving per 30 g.
                    assert pg.evaluate("""() => {
                      const r=structuredClone(entries);r.find(x=>x.kind==='basis').text='每30克';
                      try{checkLocal(r)}catch{return true}return false;
                    }""")
                    pg.locator("#add").click()
                    pg.once("dialog", lambda d: d.accept())
                    pg.locator("#resetOriginal").click()
                    expect(amount).to_have_value("84 克")
                    pg.locator("#undo").click()
                    pg.locator("#add").click()
                    assert pg.evaluate("entries.length===new Set(entries.map(r=>r.region_id)).size")
                    pg.locator("#undo").click()
                    pg.locator("#undo").click()
                    amount.click()
                    expect(amount).to_have_value("8.4 克")
                    area = pg.locator("#canvas").bounding_box()
                    x, y = area["x"], area["y"]
                    factor = min((area["width"] - 54) / 700, (area["height"] - 94) / 500)
                    x += area["width"] / 2 - 420 * factor
                    y += (area["height"] - 46) / 2 - 320 * factor
                    # Pull the bottom right corner, then exercise restore, undo and a fresh draw.
                    pg.mouse.move(x + 550 * factor, y + 290 * factor)
                    pg.mouse.down()
                    pg.mouse.move(x + 505 * factor, y + 291 * factor, steps=4)
                    pg.mouse.up()
                    assert pg.evaluate("current().box[2]") < 510
                    expect(pg.locator("#changeCount")).to_contain_text("1")
                    pg.locator("#resetSelected").click()
                    expect(amount).to_have_value("84 克")
                    assert pg.evaluate("current().box[2]") == 550
                    expect(pg.locator("#changeCount")).to_contain_text("0")
                    pg.locator("#undo").click()
                    expect(amount).to_have_value("8.4 克")
                    assert pg.evaluate("current().box[2]") < 510
                    pg.mouse.move(x + 396 * factor, y + 239 * factor)
                    pg.mouse.down()
                    pg.mouse.move(x + 510 * factor, y + 293 * factor, steps=5)
                    pg.mouse.up()
                    assert abs(pg.evaluate("current().box[0]") - 396) <= 1
                    pg.screenshot(
                        path=str(ROOT / "outputs/m2/editable-review-check.png"), full_page=True
                    )
                    pg.locator("#confirm").check()
                    pg.locator("#submit").click()
                else:
                    pg.locator("#reason").fill("关键区域需要重看")
                    pg.locator("#return").click()
                expect(pg.locator("#empty")).to_contain_text("本批已保存")
                with pg.expect_download() as downloaded:
                    pg.locator("#switch").click()
                downloaded.value.save_as(result)
                data = result.read_bytes()
                assert len(data) < 32000 and key.encode() not in data
                ctx.close()
                ctx, pg = launch()
                pg.locator("#pin").fill(key)
                pg.locator("#resume").set_input_files(result)
                pg.locator("#unlock").click()
                expect(pg.locator("#empty")).to_contain_text("本批已保存")
                pg.locator("#resumePick").select_option(uid)
                pg.wait_for_selector("#confirm:enabled")
                if should_approve:
                    expect(pg.locator('[data-region="a2"] input')).to_have_value("8.4 克")
                else:
                    expect(pg.locator("#reason")).to_have_value("关键区域需要重看")
                ctx.close()
                assert sum(r["applied"] for r in receive(book, private, desk, dry_run=True)) == 1
                assert book.state(uid)["state"] == "submitted"
                assert sum(r["applied"] for r in receive(book, private, desk, dry_run=False)) == 1
                assert apply_file(book, private, result, False)["already_applied"] == 1
                assert book.state(uid)["state"] == ("approved" if should_approve else "returned")
                if should_approve:
                    with book.db() as db:
                        changes = db.execute(
                            "select diff from review_changes where uid=?", (uid,)
                        ).fetchone()[0]
                        saved = db.execute(
                            "select payload from actions where uid=? and revision=1", (uid,)
                        ).fetchone()[0]
                    item = json.loads(changes)["a2"]
                    assert saved == original["payload"]
                    assert item["before"]["text"] == "84 克" and item["after"]["text"] == "8.4 克"
                    assert item["before"]["box"][2] == 550
                    assert abs(item["after"]["box"][2] - 510) <= 1
                    c = book.clients[samples[uid].usage]
                    c.reviews = book.proofs(samples[uid].usage)
                    assert len(c.export_reviewed(c.project_id)) == 1
                print(
                    "Verified",
                    op,
                    "corrected and approved" if should_approve else "returned",
                    len(data),
                    "bytes",
                    flush=True,
                )

            interact("02", True)
            interact("03", False)
            view = browser.new_page()
            view.context.set_offline(True)
            view.goto((desk / "仅组长保留" / "复核修改记录.html").as_uri())
            view.locator("summary").filter(has_text="修正后通过").click()
            expect(view.locator("tr.changed")).to_contain_text("84 克")
            expect(view.locator("tr.changed")).to_contain_text("8.4 克")
            view.close()
            assert not errors and not net, (errors, net)
            result = dict(
                scenario="browser review with two synthetic images and two disposable Label Studio projects",
                real_tasks_changed=0,
                mode="editable_review",
                offline_http_requests=len(net),
                browser_errors=len(errors),
                wrong_key_rejected=True,
                edit_text=True,
                redraw_box=True,
                resize_corner=True,
                undo_and_reset=True,
                original_preserved=True,
                history_verified=True,
                owner_controls_verified=True,
                restore_in_new_context=True,
                approval=True,
                return_with_comment=True,
                duplicate_import_skipped=True,
                browser=browser.version,
            )
            print(result)
            atomic_json(HOME / "audit/m2/offline-review-check.json", result)
        browser.close()


if __name__ == "__main__":
    run()
