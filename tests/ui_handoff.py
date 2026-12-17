"""Offline browser ↔ encrypted replies ↔ public Label Studio. All inputs are synthetic."""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

from nutri.handoff.archive import issue
from nutri.handoff.crypto import read_return
from nutri.handoff.roster import roster_for
from nutri.handoff.workflow import apply_return
from nutri.studio.service import provision
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT
from tests.ui_review import sample_set


def exercise():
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
            h / "platform", "offlineQA", samples, entries, ls_port=18812, desk_port=18813
        ) as (book, secret):
            book.roster = roster_for(book.split, {"exercise1": "02", "exercise2": "03"})

            def interact(op, mode):
                info = issue(book, entries, private, h / "send", op, mode)
                start = h / (op + mode)
                with zipfile.ZipFile(info["archive"]) as z:
                    z.extractall(start)
                key = (private / (op + ".key")).read_text().strip()
                batch = json.loads((private / "batches" / (info["id"] + ".json")).read_text())
                result = start / "reply.nlreturn"

                def launch():
                    ctx = browser.new_context(
                        viewport={"width": 1440, "height": 900}, accept_downloads=True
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
                if mode == "label":
                    pg.locator('[data-region="a2"] input').fill("8.4 克")
                else:
                    expect(pg.locator('[data-region="a2"] input')).to_have_value("8.4 克")
                    assert (
                        pg.locator('[data-region="a2"] input').get_attribute("readonly") is not None
                    )
                pg.screenshot(path=str(ROOT / f"outputs/m2/offline-{mode}.png"), full_page=True)
                pg.locator("#confirm").check()
                pg.locator("#submit").click()
                expect(pg.locator("#empty")).to_contain_text("本批已保存")
                with pg.expect_download() as downloaded:
                    pg.locator("#switch").click()
                downloaded.value.save_as(result)
                data = result.read_bytes()
                assert len(data) < 32000 and b"8.4" not in data and key.encode() not in data
                ctx.close()
                # A separate, offline browser context restores the encrypted progress.
                ctx, pg = launch()
                pg.locator("#pin").fill(key)
                pg.locator("#resume").set_input_files(result)
                pg.locator("#unlock").click()
                expect(pg.locator("#empty")).to_contain_text("本批已保存")
                ctx.close()
                obj = read_return(key, data)
                assert apply_return(book, batch, obj, dry_run=True)["applied"] == 1
                assert apply_return(book, batch, obj)["applied"] == 1
                assert apply_return(book, batch, obj)["already_applied"] == 1
                print("Verified", op, mode, len(data), "bytes", flush=True)

            interact("02", "label")
            interact("03", "label")
            interact("03", "review")
            assert book.counts()["submitted"] == 1 and book.counts()["approved"] == 1
            assert not errors and not net, (errors, net)
            result = dict(
                scenario="three offline packets / two private synthetic projects",
                source="synthetic",
                human_credit=0,
                local_only=True,
                network_requests=0,
                wrong_key_rejected=True,
                encrypted_restore=True,
                ocr_edit=True,
                independent_review=True,
                repeat_import_no_duplicates=True,
                browser=browser.version,
            )
            print(result)
            atomic_json(HOME / "audit/m2/offline-demo.json", result)
        browser.close()


if __name__ == "__main__":
    exercise()
