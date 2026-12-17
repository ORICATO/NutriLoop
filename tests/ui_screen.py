"""Manual QA helper. Only A16 is rendered. All votes live in an ephemeral database."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from nutri.screen.app import make_app
from nutri.screen.queue import Queue
from nutri.studio.backend import serve
from scripts.assets import HOME, ROOT


def main():
    report = json.loads((HOME / "audit/m2/roundtrip.json").read_text())
    sha = report["sanitized_sha256"]
    photo = HOME / "data/media" / sha[:2] / (sha + ".png")
    items = [
        dict(
            uid=f"D{i:04d}",
            path=photo,
            sha256=sha,
            product_group=str(i),
            duplicate_group=str(i),
            width=1280,
            height=1700,
            priority=True,
        )
        for i in range(1, 10)
    ]
    target = ROOT / "outputs/m2"
    target.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as work, sync_playwright() as pw:
        q = Queue(Path(work) / "sample.db", items, target=7)
        with serve(make_app(q, 18811), 18811):
            chrome = next(
                (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1234").rglob(
                    "chrome-headless-shell"
                )
            )
            browser = pw.chromium.launch(headless=True, executable_path=str(chrome))
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto("http://127.0.0.1:18811", wait_until="networkidle")
            page.locator('[data-op="01"]').click()
            page.wait_for_selector("#accept:enabled")
            page.wait_for_load_state("networkidle")
            page.screenshot(path=str(target / "screen-check.png"), full_page=True)
            page.locator("#rotate").click()
            page.locator("#mask").click()
            rect = page.locator("#canvas").bounding_box()
            assert rect and rect["height"] > 350
            page.mouse.move(rect["x"] + rect["width"] / 2 - 120, rect["y"] + 115)
            page.mouse.down()
            page.mouse.move(rect["x"] + rect["width"] / 2 - 45, rect["y"] + 170)
            page.mouse.up()
            page.locator("#accept").click()
            from playwright.sync_api import expect

            expect(page.locator("#kept")).to_have_text("1")
            page.wait_for_selector("#accept:enabled")
            assert q.votes()["D0001"]["turns"] == 1 and len(q.votes()["D0001"]["masks"]) == 1
            page.locator("#undo").click()
            expect(page.locator("#kept")).to_have_text("0")
            page.wait_for_selector("#reject:enabled")
            page.locator("#reject").click()
            assert "请选择" in page.locator("#saved").inner_text()
            page.locator("#reasons button").first.click()
            page.keyboard.press("2")
            expect(page.locator("#summary")).to_contain_text("不合格 1")
            page.locator("#switch").click()
            page.locator('[data-op="02"]').click()
            page.wait_for_selector("#accept:enabled")
            page.keyboard.press("3")
            expect(page.locator("#summary")).to_contain_text("待商量 1")
            assert q.votes()["D0002"]["operator"] == "02"
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_load_state("networkidle")
            page.screenshot(path=str(target / "screen-mobile.png"), full_page=True)
            assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
            print("Isolated browser check", q.summary(), "errors", errors)
            assert not errors
            browser.close()


if __name__ == "__main__":
    main()
