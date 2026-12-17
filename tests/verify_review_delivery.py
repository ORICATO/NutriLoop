"""Read-only acceptance of the exported ZIPs. Never press confirm, save or return.
Only aggregate results leave the temporary directory and the in-memory browser.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

from nutri.handoff.archive import inspect_zip
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha
from scripts.offline_review import DESK, session


def run():
    from playwright.sync_api import sync_playwright

    manifest = json.loads((DESK / "仅组长保留" / "分发清单.json").read_text())
    inspected = set()
    stats = []
    errors = []
    network = []
    with session("status") as (book, _, private), sync_playwright() as pw:
        assert manifest["split"] == book.split and manifest["plan"] == book.roster["version"]
        counts = book.counts()
        assert counts == manifest["before"]
        chrome = next(
            (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1234").rglob(
                "chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(headless=True, executable_path=str(chrome))
        for record in manifest["packets"]:
            actor = record["member"]
            archive = DESK / "待分发" / record["file"]
            assert archive.stat().st_size == record["bytes"] and sha(archive) == record["sha256"]
            code = (DESK / "仅组长保留" / f"成员{actor}_单独发送的口令.txt").read_text().strip()
            assert code == (private / (actor + ".key")).read_text().strip()
            meta = inspect_zip(archive, code)
            assert meta["actor"] == actor and meta["edit_review"] is True
            ids = {r["uid"] for r in meta["tasks"]}
            assert not inspected & ids and len(ids) == record["items"]
            assert ids == set(book.pending(actor, "review"))
            with tempfile.TemporaryDirectory(dir=HOME / "m2/tmp") as tmp:
                folder = Path(tmp)
                with zipfile.ZipFile(archive) as z:
                    assert code.encode() not in z.read("START.html") + z.read("README.txt")
                    assert "确认通过并保存" in z.read("README.txt").decode("utf-8-sig")
                    for name in ("START.html", "tasks.nlpack"):
                        z.extract(name, folder)
                ctx = browser.new_context(
                    viewport={"width": 1366, "height": 768}, accept_downloads=False
                )
                ctx.set_offline(True)
                pg = ctx.new_page()
                pg.set_default_timeout(30000)
                pg.on("pageerror", lambda _: errors.append("js"))
                pg.on(
                    "request",
                    lambda req: network.append(req.method)
                    if req.url.startswith(("http:", "https:"))
                    else None,
                )
                pg.goto((folder / "START.html").as_uri())
                pg.locator("#packet").set_input_files(folder / "tasks.nlpack")
                # Never include the key in an assertion, console output, screenshot or trace.
                pg.evaluate("v=>document.getElementById('pin').value=v", code)
                pg.locator("#unlock").click()
                visited = set()
                fields = 0
                for index, t in enumerate(meta["tasks"]):
                    pg.wait_for_function(
                        "i=>!!task&&task.uid===offline.meta.tasks[i].uid&&loaded&&!busy", arg=index
                    )
                    state = pg.evaluate("""() => {
                      const raw=originalRegions();
                      const rows=entries.filter(r=>r.box||r.text||!r.row_id?.startsWith("extra")||r.kind!=="reference_pct");
                      let valid=true;
                      try{checkLocal(rows)}catch{valid=false}
                      const visible=[...document.querySelectorAll('[data-region]')].filter(el=>el.offsetWidth>0).map(e=>e.dataset.region);
                      return {uid:task.uid, fields:raw.length, valid, complete:raw.every(r=>visible.includes(r.region_id))&&rows.length===raw.length,
                        unchanged:changedRegions().size===0&&!dirty&&!$("confirm").checked&&offline.done.size===0,
                        editable:editReview&&!$("draw").disabled&&!$("edit").hidden&&
                          [...document.querySelectorAll(".cell input")].every(e=>!e.readOnly&&!e.disabled),
                        pngLoaded:pic.naturalWidth===task.width&&pic.naturalHeight===task.height,
                        fits:document.documentElement.scrollWidth<=window.innerWidth+1};
                    }""")
                    uid = state.pop("uid")
                    n = state.pop("fields")
                    assert uid == t["uid"] and uid not in visited and n == len(t["regions"])
                    assert all(state.values()), state
                    visited.add(uid)
                    fields += n
                    if index + 1 < len(ids):
                        pg.locator("#skip").click()
                assert visited == ids and pg.evaluate("offline.done.size") == 0
                ctx.close()
            inspected.update(ids)
            stats.append(
                dict(member=actor, images=len(ids), regions=fields, zip_sha256=record["sha256"])
            )
            print("成员", actor, "断网逐张核验完成", len(ids), "张", fields, "个区域", flush=True)
        assert not errors and not network
        assert inspected == set(book.roster["open"]) and book.counts() == counts
        summary = dict(
            source="read-only verification of the two encrypted review deliveries",
            browser=browser.version,
            offline_http_requests=len(network),
            browser_errors=len(errors),
            photos_loaded=len(inspected),
            regions_displayed=sum(r["regions"] for r in stats),
            editable_check=True,
            overlap=0,
            review_decisions_created=0,
            counts_before_and_after=counts,
            deliveries=stats,
        )
        browser.close()
        atomic_json(HOME / "audit/m2/offline-review-delivery-check.json", summary)
        print("独立复核提交 0，网络请求 0，重复任务 0，全部图片加载成功。")


if __name__ == "__main__":
    run()
