"""The live demo is optional. This guide and every evidence link must also work offline."""

import json
from html.parser import HTMLParser

from scripts.assets import ROOT


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []
        self.external_scripts = []

    def handle_starttag(self, name, attrs):
        attrs = dict(attrs)
        if name == "a":
            self.paths.append(attrs["href"])
        if name == "script" and attrs.get("src"):
            self.external_scripts.append(attrs["src"])


def test_local_guide_has_evidence_for_each_stage_and_no_remote_assets():
    page = ROOT / "docs/M7-闭环演示地图.html"
    body = page.read_text()
    links = Links()
    links.feed(body)
    assert not links.external_scripts
    assert all(f'data-stage="{i}"' in body for i in range(1, 6))
    assert all(f'id="step-{i}"' in body for i in range(1, 6))
    assert len(set(links.paths)) >= 10
    for p in links.paths:
        if p.startswith("http://127.0.0.1:8841/") or p.startswith("#"):
            continue
        data = (page.parent / p.split("#")[0]).resolve()
        assert data.is_relative_to(ROOT) and data.is_file(), p
    review = json.loads((ROOT / "evidence/m7/human-review.json").read_text())
    assert all(str(review[k]) in body for k in ("image", "deployment", "request"))
    assert "不进入训练" in body
    triple = json.loads((ROOT / "evidence/m6/reproduction.json").read_text())
    assert all(k in body for k in (triple["config"], triple["dataset"], triple["source"]["commit"]))
    assert "−0.11" in body and "95%" in body
