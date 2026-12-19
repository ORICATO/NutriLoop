"""Isolated browser contract. Run from the project root with the local Playwright runtime."""

import json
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
    out = ROOT / "outputs/m8/screens"
    out.mkdir(exist_ok=True, parents=True)
    import csv
    import io
    import tempfile

    from PIL import Image

    sys.path.insert(0, str(ROOT / "tests"))
    from test_feedback import queue_case
    from test_m8_status import snapshot, variant

    from nutri.fields.fixtures import synthetic
    from nutri.service.api import make_app
    from nutri.studio.backend import serve

    with tempfile.TemporaryDirectory() as tmp:
        db, _ = queue_case(Path(tmp) / "q")

        class Probe:
            model_id = "state1"
            deployment_id = "build-state1"
            metrics = {"runs": []}

        shots = {}
        for i, key in enumerate(
            ("reference", "amount", "duplicate", "missing", "zero")
        ):
            img = io.BytesIO()
            Image.new("RGB", (350, 250), (200, 240 - i, 232)).save(img, "PNG")
            data = snapshot(variant(synthetic(), key))
            shots[key] = db.record_prediction(img.getvalue(), data, source="demo")
        endpoint = "http://127.0.0.1:8878"
        app = make_app(
            db, Probe(), {}, port=8878, blocked=set(), assets=ROOT / "outputs/m8/desk"
        )
        with serve(app, 8878):
            for key, f in shots.items():
                pg.goto(endpoint + "/?request=" + f["request_id"])
                row = pg.locator("[data-nutrient=sodium]")
                row.wait_for()
                print(
                    key,
                    row.inner_text().replace("\n", ","),
                    row.get_attribute("data-row-status"),
                    flush=True,
                )
                row.click()
                assert pg.locator(".frow .amber").count() == (0 if key == "zero" else 1)
                for format in ("CSV", "JSON"):
                    pg.get_by_role("button", name="导出", exact=True).click()
                    with pg.expect_download() as download:
                        pg.get_by_role("button", name=format, exact=False).click()
                    path = download.value.path()
                    if format == "CSV":
                        data = list(csv.DictReader(open(path, encoding="utf-8-sig")))[
                            -1
                        ]
                    else:
                        item = json.loads(path.read_text())["fields"][-1]
                assert (
                    row.get_attribute("data-row-status")
                    == item["row_status"]
                    == data["状态"]
                )
                assert (
                    item["reference_status"] == data["NRV状态"]
                    and item["amount_status"] == data["含量状态"]
                )
                if key == "duplicate":
                    pg.locator("[data-box=n6]").click()
                    assert "n6" in pg.locator(".crop").inner_text()
                    pg.get_by_role("button", name="有误，反馈").click()
                    assert pg.locator("dialog [value=duplicate_box]").is_checked()
                    assert pg.locator("dialog .primary").is_disabled()
                    pg.locator("dialog [value=cross_row]").check()
                    pg.locator("dialog [data-region-id=a5] input").check()
                    pg.locator("dialog [value=protein]").check()
                    pg.locator("dialog .consent input").check()
                    pg.locator("dialog .primary").click()
                    pg.locator(".response").wait_for()
                    e = db.details(f["image_sha256"])["events"][0]
                    assert (
                        e["error_types"] == ["duplicate_box", "cross_row"]
                        and set(e["region_ids"]) == {"a5", "n6"}
                        and set(e["nutrients"]) == {"sodium", "protein"}
                    )
            print(
                "UI contract passed on 5 cases; single synthetic event recorded on temp queue only"
            )
    browser.close()
    assert not errors, errors
