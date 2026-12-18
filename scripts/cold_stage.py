"""Run a loopback M3 review session and export only when the full batch was approved."""

from __future__ import annotations

import argparse
import json
import os
import time

from nutri.data.freeze import sample_from
from nutri.data.snapshot import Reviewed, build_snapshot, verify_snapshot
from nutri.handoff.workflow import regions_for
from nutri.studio.backend import serve
from nutri.studio.client import digest
from nutri.studio.cold import (
    STAGES,
    assigned,
    export_approved,
    import_drafts,
    provision_batch,
    stage_dir,
)
from nutri.studio.cold_ui import cold_app
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha


def load_reviewed(home, stage):
    rows = json.loads((stage_dir(home, stage) / "reviewed.json").read_text())
    allowed = assigned(home, stage)
    records = []
    for row in rows:
        s = sample_from(row["sample"])
        if s != sample_from(allowed[s.image_id]):
            raise ValueError("复核图和真实分区冲突")
        regs = tuple(regions_for(s.image_id, row["regions"]))
        auth = row["approval"]
        if (
            auth["decision"] != "approved"
            or auth["operator"] == auth["reviewer"]
            or auth["regions_sha256"] != digest(row["regions"])
        ):
            raise ValueError("复核凭证无效")
        records.append(Reviewed(s, regs, auth))
    if sorted(r.sample.image_id for r in records) != sorted(allowed):
        raise ValueError("复核集合不符")
    return records


def finish(book, home=HOME):
    reviewed = export_approved(book, home)
    stage = book.stage
    report = dict(
        stage=stage,
        split=book.split,
        approved=len(reviewed),
        project_id=next(iter(book.clients.values())).project_id,
        reviewed_sha256=sha(book.root.parent / "reviewed.json"),
        counts=book.counts(),
        independent_review=True,
    )
    if stage != "timing":
        parent = None
        if stage == "prefill":
            previous = json.loads((home / "audit/m3/start.json").read_text())
            parent = previous["dataset"]
            verify_snapshot(home / "data/versions" / parent)
            reviewed = load_reviewed(home, "start") + reviewed
        ids = [r.sample.image_id for r in reviewed]
        version = build_snapshot(parent, reviewed, ids, home=home)
        report.update(dataset=version.version, parent=parent, stats=version.stats)
    atomic_json(home / "audit/m3" / (stage + ".json"), report)
    print("独立复核完成", report, flush=True)
    return report


def run(stage, action, home=HOME):
    os.umask(0o077)
    with provision_batch(stage, home) as (book, entries, secret, model):
        if action == "submit":
            count = import_drafts(book, book.root.parent / "drafts")
            print("初标已写入", count, flush=True)
        print(stage, book.counts(), flush=True)
        if action == "status":
            return
        if action == "export" or book.counts()["approved"] == len(entries):
            return finish(book, home)
        if action in ("serve", "submit"):
            app = cold_app(book, entries, secret, model)
            with serve(app, 8813):
                print("NutriLoop M3 · http://127.0.0.1:8813/", flush=True)
                while True:
                    time.sleep(1.5)
                    if book.counts()["approved"] == len(entries):
                        time.sleep(3)
                        return finish(book, home)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    p.add_argument("action", choices=("submit", "serve", "status", "export"))
    opts = p.parse_args()
    run(opts.stage, opts.action)
