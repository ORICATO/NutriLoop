"""The local web tab and offline standalone use one renderer and the same published payload."""

import json

import pytest


def test_no_remote_scripts_or_executable_markup_in_offline_payload():
    from scripts.m6_evidence import render

    data = {"test": "</script><img src=x onerror=alert(1)>", "scope": "locked"}
    page = render(data)
    marker = '<script type="application/json" id="ledgerData">'
    assert page.count(marker) == 1
    assert json.loads(page.split(marker)[1].split("</script>")[0]) == data
    assert "<img src=x" not in page and "<script src=" not in page
    assert "__M6_" not in page and "export function" not in page and "function mountLedger" in page


def test_full_view_and_local_tab_keep_summary_replay_and_csv_accessible():
    from scripts.assets import ROOT

    main = (ROOT / "web/Main.vue").read_text()
    app = (ROOT / "web/Ledger.vue").read_text()
    js = (ROOT / "web/m6/ledger.js").read_text()
    assert "进化账本" in main and "ledger_available" in main and "'ledger'" in main
    assert "/api/ledger" in app and "/api/replay" in app and "seal_hash" in app
    for title in ("等预算对照", "误差归因", "精度与时延", "历史重放"):
        assert title in js
    for table in ("ledger", "groups", "errors", "paired", "field-counts", "timings"):
        assert table + ".csv" in js
    assert "eval(" not in js and "new Function" not in js


def test_launcher_does_not_repeat_a_failed_post_or_change_deployment(monkeypatch):
    from scripts.m6_demo import demo

    calls = []

    class Sim:
        def get(self, url, **opts):
            calls.append(url)

            class OK:
                def raise_for_status(self):
                    pass

                def json(self):
                    return dict(ledger_available=True)

            return OK()

        def post(self, url, **opts):
            calls.append(url)
            assert opts["json"] == dict(model_id="M0-s17", seal_hash="current")
            raise TimeoutError("already started")

    with pytest.raises(TimeoutError):
        demo(Sim(), "current")
    assert len(calls) == 2 and calls[-1].endswith("/api/replay")
