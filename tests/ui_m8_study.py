"""Use real Chromium with isolated fixtures only; never access the formal participant server."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from scripts.assets import ROOT

with sync_playwright() as pw:
    chrome = next(
        (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1234").rglob(
            "chrome-headless-shell"
        )
    )
    browser = pw.chromium.launch(headless=True, executable_path=str(chrome))
    ctx = browser.new_context(
        viewport={"width": 1440, "height": 948}, accept_downloads=True
    )
    pg = ctx.new_page()
    pg.set_default_timeout(15000)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)[:130]))
    pg.on(
        "console", lambda e: errors.append(e.text[:160]) if e.type == "error" else None
    )
    out = ROOT / "outputs/m8/screens"
    out.mkdir(exist_ok=True, parents=True)
    import io
    import tempfile

    from fastapi import FastAPI
    from fastapi.responses import Response
    from PIL import Image

    sys.path.insert(0, str(ROOT / "tests"))
    from test_m8_study import case

    from nutri.fields.fixtures import synthetic
    from nutri.screen.app import local_only
    from nutri.studio.backend import serve
    from scripts.m8_study import study_api

    with tempfile.TemporaryDirectory() as tmp:
        book, clients, plan = case(Path(tmp), synthetic())
        app = FastAPI()
        local_only(app, 8879, read_ports=(8880,), max_bytes=524288)

        @app.get("/i/{uid}")
        def picture(uid: str):
            buf = io.BytesIO()
            Image.new("RGB", (350, 250), "ivory").save(buf, format="PNG")
            return Response(buf.getvalue(), media_type="image/png")

        study_api(app, book)
        with serve(app, 8879):
            base = "http://127.0.0.1:8879"
            pg.goto(base)
            pg.get_by_text("全组已保存 0 / 24 份").wait_for(timeout=3000)
            pg.locator("#refresh").click()
            pg.locator("#team article").first.wait_for()
            assert pg.locator("#team a").count() == 3
            fallback = browser.new_context(java_script_enabled=False)
            landing = fallback.new_page()
            landing.goto(base)
            assert [
                e.get_attribute("href") for e in landing.locator("#team a").all()
            ] == ["/desk/02", "/desk/03", "/desk/01"]
            fallback.close()
            pg.locator("#team a").first.click()
            pg.get_by_text("独立盲标", exact=False).first.wait_for()
            pg.wait_for_timeout(410)
            print(
                pg.locator("#title").inner_text(), pg.locator("#message").inner_text()
            )
            assert pg.locator(".gridRow input").count() == 15
            assert all(not x.input_value() for x in pg.locator(".gridRow input").all())
            pg.locator("#pause8").click()
            pg.locator("#resume8").click()
            pg.locator("[data-region=n1] input").fill("能量")
            pg.locator("#switch").click()
            pg.locator("#team a").first.click()
            pg.get_by_text("独立盲标", exact=False).first.wait_for()
            assert pg.locator("[data-region=n1] input").input_value() == "能量"
            # Use the temporary browser fixture only. No production URL or service.
            from dataclasses import asdict

            from nutri.studio.codec import link_rows

            data = [
                dict(asdict(r), image_id=pg.locator("#title").inner_text().split()[-1])
                for r in link_rows(synthetic())
            ]
            pg.evaluate("(records)=>{entries=records;layout();viewport();draw()}", data)
            pg.locator("#confirm").check()
            pg.locator("#numbers").check()
            pg.locator("#submit").click()
            pg.wait_for_timeout(600)
            print(pg.locator("#message").inner_text(), book.counts())
            assert book.counts()["02"] == 1
            pg.goto(base)
            pg.get_by_text("全组已保存 1 / 24 份").wait_for(timeout=3000)
            pg.goto(base + "/desk/03")
            pg.get_by_text("独立盲标", exact=False).first.wait_for()
            assert all(not x.input_value() for x in pg.locator(".gridRow input").all())
            print("PASS blind, pause, restore, submit and next actor")

    browser.close()
    assert not errors, errors
