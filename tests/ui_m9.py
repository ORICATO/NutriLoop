"""Chromium smoke tests against a local FastAPI fixture and the anonymous offline report."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from nutri.fields.fixtures import synthetic
from nutri.service.api import make_app
from scripts.assets import ROOT
from test_m9_live import reviewed

BASE = "http://127.0.0.1:8811"
OUT = ROOT / "outputs/m9"


def check_width(page):
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")


def live(browser, width, home, errors):
    q, it, _, first, _ = reviewed(home, synthetic())
    model = it.model
    model.model_id = first["model"]
    model.deployment_id = first["deployment_id"]
    model.optimization = {"models": [model.model_id]}
    model.metrics = dict(title="测试环境", runs=[])
    app = make_app(q, model, {}, blocked=set(), iterations=it, assets=OUT / "desk")
    page = browser.new_page(viewport=dict(width=width, height=970))
    page.set_default_timeout(12000)
    page.on("pageerror", lambda e: errors.append(str(e)[:140]))
    with TestClient(app, base_url=BASE) as client:

        def local(route):
            req = route.request
            url = urlsplit(req.url)
            if not req.url.startswith(BASE + "/") or (
                req.method != "GET" and url.path != "/api/iterations/recommend"
            ):
                errors.append("unexpected browser request " + url.path)
                route.abort()
                return
            headers = {"Origin": BASE, "Content-Type": "application/json"}
            response = client.request(
                req.method, req.url, content=req.post_data_buffer, headers=headers
            )
            if response.status_code >= 400:
                errors.append(str(response.status_code) + " " + url.path)
            route.fulfill(
                status=response.status_code,
                body=response.content,
                content_type=response.headers.get("content-type", "application/octet-stream"),
            )

        page.route("**/*", local)
        page.goto(BASE + "/?tab=iterations")
        button = page.get_by_role("button", name="查看推荐")
        button.wait_for()
        quantity = page.get_by_label("推荐上限")
        quantity.fill("0")
        expect(button).to_be_disabled()
        quantity.fill("1")
        button.click()
        expect(page.locator(".reason")).to_contain_text("检测 5 项")
        expect(page.locator(".choice input")).not_to_be_checked()
        page.get_by_role("button", name="用推荐替换勾选").click()
        expect(page.locator(".choice input")).to_be_checked()
        check_width(page)
        page.screenshot(path=OUT / f"qa/live-{width}.png", full_page=True)
        page.get_by_role("button", name="反馈队列", exact=True).last.click()
        page.get_by_role("button", name="查看来源").click()
        expect(page.locator(".editbox").last).to_contain_text("训练建议")
        check_width(page)
        assert not it.list()
    page.close()


def offline(browser, width, path, errors):
    page = browser.new_page(viewport=dict(width=width, height=980), accept_downloads=True)
    page.set_default_timeout(6500)
    page.on("pageerror", lambda e: errors.append(str(e)[:140]))
    page.on(
        "request",
        lambda r: errors.append("offline page requested network")
        if r.url.startswith(("http://", "https://"))
        else None,
    )
    page.goto(path.resolve().as_uri())
    page.get_by_text("预定主对照", exact=True).wait_for()
    page.get_by_text("补充核验 · AI 目视参考", exact=True).wait_for()
    check_width(page)
    assert page.locator(".scroller").evaluate_all(
        "nodes => nodes.every(n => n.scrollWidth <= n.clientWidth+1)"
    ), "A score or budget column is outside the mobile viewport"
    page.screenshot(path=OUT / f"qa/effects-{width}.png", full_page=True)
    default = page.locator('[data-test="delta"]').inner_text()
    for title in ("开发验证 · 30 款", "原解析", "B 组对 A 组"):
        page.get_by_role("button", name=title, exact=True).click()
        page.get_by_text("补充诊断", exact=True).wait_for()
        check_width(page)
    page.get_by_role("group", name="评估轮次").get_by_text("90 张 · 固定步数", exact=True).click()
    page.get_by_role("button", name="回到主对照").click()
    page.get_by_text("预定主对照", exact=True).wait_for()
    assert page.locator('[data-test="delta"]').inner_text() == default
    with page.expect_download() as downloaded:
        page.get_by_role("button", name="导出汇总").click()
    source = path.parent / "summary.json"
    assert json.loads(downloaded.value.path().read_bytes()) == json.loads(source.read_bytes())
    page.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--offline", type=Path)
    args = parser.parse_args()
    (OUT / "qa").mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium, headless=True)
        for width in (1440, 960, 390, 360):
            with tempfile.TemporaryDirectory() as tmp:
                live(browser, width, Path(tmp), errors)
            if args.offline:
                offline(browser, width, args.offline, errors)
        browser.close()
    assert not errors, errors
    print("M9 browser checks passed at 1440, 960, 390 and 360 px. No live queue or model accessed.")


if __name__ == "__main__":
    main()
