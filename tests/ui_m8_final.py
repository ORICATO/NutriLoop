"""Read-only acceptance of the public M8 screens and the single-file offline viewer."""

from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from nutri.experiment.rounds import read
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require

BASE = "http://127.0.0.1:8861"
STUDY = "http://127.0.0.1:8864"
EVIDENCE = ROOT / "evidence/m8"
WIDTHS = [1440, 960, 390]


def summary(page, keys):
    page.locator(".verification .big").wait_for(timeout=8000)
    require(
        page.locator(".strata .group").count() == 5
        and "93.62%" in page.locator(".big").inner_text(),
        "开发验证对照缺失",
    )
    page.locator(".choice button").last.click()
    require(
        "20 个字段" in page.locator(".numbers.head").inner_text()
        and "87.18%" in page.locator(".big").inner_text(),
        "外部核验对照缺失",
    )
    with page.expect_download() as dl:
        page.get_by_role("button", name="导出核验数据").click()
    downloaded = json.loads(dl.value.path().read_text())
    require(
        set(downloaded) == set(keys)
        and all(d == read(EVIDENCE / (k + ".json")) for k, d in downloaded.items()),
        "下载和匿名统计不符",
    )
    page.locator(".choice button").first.click()
    page.locator(".changes summary").click()
    require(page.locator(".changes details tbody tr").count() == 5, "解析对照不全")
    width_ok(page)


def width_ok(page):
    require(
        page.evaluate("document.body.scrollWidth <= window.innerWidth + 1"),
        "整页横向溢出",
    )


def main():
    actual = read(EVIDENCE / "trace.json")
    profile = read(EVIDENCE / "validation.json")
    keys = (
        "validation",
        "groups",
        "independent",
        "trace",
        "controls",
        "exploration",
        "fit",
        "fallback",
    )
    offline = ROOT / "outputs/m8/offline/NutriLoop-M8.html"
    chrome = next(
        (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1234").rglob(
            "chrome-headless-shell"
        )
    )
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=str(chrome))
        ctx = browser.new_context(accept_downloads=True)
        page = ctx.new_page()
        page.set_default_timeout(10000)
        page.on("pageerror", lambda e: errors.append(str(e)[:90]))
        page.on(
            "console",
            lambda e: errors.append(e.text[:90]) if e.type == "error" else None,
        )

        def no_write(route):
            req = route.request
            if req.method == "GET" and req.url.startswith(
                (BASE + "/", STUDY + "/", "file://")
            ):
                route.continue_()
            else:
                errors.append("non-local or non-read request")
                route.abort()

        page.route("**/*", no_write)
        page.goto(STUDY)
        page.get_by_text("全组已保存 24 / 24 份").wait_for()
        require(page.locator("#team a[href]").count() == 0, "保存后不应继续领取")

        def example(which):
            rec = page.request.get(BASE + "/api/requests?limit=50&q=" + which).json()
            for x in rec:
                if (
                    which not in (x.get("demo_id"), x.get("supplement_id"))
                    or x["model"] != profile["model"]
                ):
                    continue
                snap = page.request.get(
                    BASE + "/api/requests/" + x["request_id"]
                ).json()
                if snap.get("parser_version") == profile["parser"]:
                    return x["request_id"]
            raise ValueError("没有相符演示快照")

        examples = {u: example(u) for u in ("A1866", "A1146", "P04")}
        for w in WIDTHS:
            page.set_viewport_size({"width": w, "height": 958})
            page.goto(BASE + "/?tab=revision")
            summary(page, keys)
            for uid, rid in examples.items():
                page.goto(BASE + "/?request=" + rid)
                page.locator("[data-nutrient=sodium]").wait_for()
                if uid == "A1866":
                    require(
                        "0毫克" in page.locator("[data-nutrient=sodium]").inner_text()
                        and "16.30%" in page.locator(".gate-warning").inner_text(),
                        "零值或阈值解释错误",
                    )
                if uid == "P04":
                    require(
                        page.locator(".frow .amber").count() == 5
                        and page.locator("[data-raw]").count() >= 2,
                        "金额或重量误入百分比",
                    )
                if uid == "A1146":
                    require(page.locator(".frow .amber").count() == 0, "配行复现失败")
                    page.locator(".extra summary").click()
                    require(page.locator(".aside button").count() > 0, "附加候选缺失")
                width_ok(page)
            page.goto(BASE + "/?tab=queue")
            page.locator(".queue article").filter(has_text="P07").get_by_role(
                "button", name="查看来源"
            ).click()
            page.locator(".check-fit").wait_for()
            require(
                "23 框" in page.locator(".editbox").inner_text()
                and "22 框" in page.locator(".editbox").inner_text()
                and "未发布" in page.locator(".lineage").inner_text(),
                "来源或训练诊断不完整",
            )
            width_ok(page)
            page.goto(BASE + "/?tab=iterations")
            job = page.locator(".job").filter(has_text=actual["job"][:12])
            job.locator(".guard-table summary").click()
            require(
                job.locator(".guard-line").count() == 11
                and "未通过" in job.inner_text(),
                "准入信息不全",
            )
            width_ok(page)
            print("read-only", w, flush=True)
        ctx.set_offline(True)
        for w in (1440, 390):
            page.set_viewport_size({"width": w, "height": 948})
            page.goto(offline.as_uri())
            summary(page, keys)
        require(not errors, "出现页面或请求错误 " + str(errors[:2]))
        browser.close()
    report = dict(
        no_posts=True,
        widths=WIDTHS,
        study=24,
        demos=2,
        boundary=1,
        trace=1,
        offline=True,
        downloads_checked=len(keys),
        offline_sha256=sha(offline),
        frontend=sha(ROOT / "outputs/m8/desk/index.html"),
        script=sha(Path(__file__)),
    )
    atomic_json(HOME / "audit/m8/browser.json", report)
    print(report)


if __name__ == "__main__":
    main()
