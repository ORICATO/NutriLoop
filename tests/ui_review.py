"""Two entirely disposable projects. Browser editing, rejection, resumption and export QA."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from nutri.data.intake import ingest, media_path
from nutri.fields.fixtures import synthetic
from nutri.studio.backend import serve
from nutri.studio.codec import link_rows
from nutri.studio.seal import seal_book, verify_reference
from nutri.studio.service import provision
from nutri.studio.ui import review_app
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT


def sample_set(h):
    rows, entries = {}, {}
    for i, role in enumerate(("validation", "test"), 1):
        uid = f"exercise{i}"
        raw = h / f"{i}.png"
        picture = Image.new("RGB", (840, 640), ("#315650" if i == 1 else "#364478"))
        draw = ImageDraw.Draw(picture)
        font = ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc", size=29)
        draw.rounded_rectangle((62, 60, 778, 578), radius=10, fill="#fff9ee")
        draw.text((97, 86), "项目", fill="#1f2c32", font=font)
        draw.text((632, 86), "NRV%", fill="#1f2c32", font=font)
        for j in range(5):
            draw.line((90, 151 + 80 * j, 748, 151 + 80 * j), fill="#53605e", width=2)
        regions = []
        for r in link_rows(synthetic()):
            a, b, c, d = r.box
            box = (a * 2 + 70, b * 2 + 70, c * 2 + 70, d * 2 + 70)
            if r.text:
                draw.text((box[0] + 2, box[1]), r.text, fill="#182929", font=font)
            regions.append(
                replace(r, image_id=uid, box=box, text="84 克" if r.region_id == "a2" else r.text)
            )
        picture.save(raw)
        s = ingest(
            raw,
            dict(
                source_id="demo",
                image_id=uid,
                product_group=f"fixture{i}",
                source_split="train",
                language="zh",
                scope="package",
                handoff="local",
                revision="r",
                usage=role,
            ),
            [],
            home=h / role,
        )
        rows[uid] = s
        entries[uid] = (media_path(h / role, s), regions, 1.0)
    return rows, entries


def exercise():
    from playwright.sync_api import expect, sync_playwright

    out = ROOT / "outputs/m2"
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=HOME / "m2/tmp") as tmp, sync_playwright() as pw:
        h = Path(tmp)
        rows, entries = sample_set(h)
        chrome = next(
            (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1234").rglob(
                "chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(headless=True, executable_path=str(chrome))
        errors = []
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(12000)
        page.on("pageerror", lambda e: errors.append(str(e)))

        def enter(op, work):
            if not page.locator("#who").is_visible():
                page.locator("#switch").click()
            page.locator(f'[data-op="{op}"]').click()
            page.locator("#do" + work).click()
            page.wait_for_selector("#confirm:enabled")

        def submit():
            page.locator("#confirm").check()
            page.locator("#submit").click()

        with provision(
            h / "platform", "qa-only", rows, entries, ls_port=18812, desk_port=18813
        ) as (book, secret):
            with serve(review_app(book, entries, secret, 18813), 18813):
                page.goto("http://127.0.0.1:18813", wait_until="networkidle")
                enter("01", "Label")
                page.wait_for_load_state("networkidle")
                page.locator('[data-region="a2"] input').focus()
                expect(page.locator("#pos")).to_have_text("17 个框")
                expect(page.locator("#header input")).to_have_value("每100克")
                page.screenshot(path=str(out / "label-check.png"), full_page=True)
                page.locator("#clearBox").click()
                submit()
                expect(page.locator("#message")).to_contain_text("缺框")
                page.locator("#undo").click()
                expect(page.locator("#confirm")).not_to_be_checked()
                page.locator('[data-region="a2"] input').fill("8.4 克")
                submit()
                expect(page.locator("#ident")).to_contain_text("exercise2")
                page.wait_for_selector("#confirm:enabled")
                submit()
                expect(page.locator("#empty")).to_be_visible()
                expect(page.locator("#status")).to_contain_text("待复核 2")
                assert not book.pending("01", "review")
                print("browser saved", book.counts(), flush=True)
        with provision(
            h / "platform", "qa-only", rows, entries, ls_port=18812, desk_port=18813
        ) as (book, secret):
            assert book.counts()["submitted"] == 2
            with serve(review_app(book, entries, secret, 18813), 18813):
                page.reload(wait_until="networkidle")
                enter("02", "Review")
                assert (
                    page.locator('[data-region="a2"] input').get_attribute("readonly") is not None
                )
                page.screenshot(path=str(out / "review-check.png"), full_page=True)
                submit()
                expect(page.locator("#ident")).to_contain_text("exercise2")
                page.wait_for_selector("#confirm:enabled")
                page.locator("#reason").fill("请检查蛋白质小数点")
                page.locator("#return").click()
                expect(page.locator("#status")).to_contain_text("退回 1")
                enter("01", "Label")
                expect(page.locator("#ret")).to_contain_text("小数点")
                page.locator('[data-region="a2"] input').fill("8.4 克")
                submit()
                expect(page.locator("#status")).to_contain_text("待复核 1")
                enter("03", "Review")
                submit()
                expect(page.locator("#status")).to_contain_text("已通过 2 / 2")
                assert not errors, errors
                assert book.counts()["approved"] == 2
                summary = seal_book(book, h)
                for role, base in [
                    ("test", "evaluation/locked"),
                    ("validation", "data/validation"),
                ]:
                    info = verify_reference(h / base / "qa-only")
                    assert info["fields"] == 5 and info["count"] == 1
                    results = [
                        json.loads(line)
                        for line in (h / base / "qa-only" / "fields.jsonl").read_text().splitlines()
                    ]
                    assert results[1]["value"] == "8.4"
                print("browser review complete", book.counts(), flush=True)
                result = dict(
                    scope="two_synthetic_exercises_only",
                    human_reviewed=False,
                    label_studio_projects=2,
                    submitted_before_restart=2,
                    restored_after_restart=2,
                    returns=1,
                    approved_in_sandbox=2,
                    passed_browser_checks=True,
                    script_errors=errors,
                    browser=browser.version,
                    roles=summary["roles"],
                    real_tasks_created=0,
                )
                atomic_json(HOME / "audit/m2/browser-demo.json", result)
        browser.close()


if __name__ == "__main__":
    exercise()
