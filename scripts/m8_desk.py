"""Development workbench on ports 8861–8863. Never rebind or republish M7."""

from __future__ import annotations

import os
import threading

import numpy as np
import uvicorn

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.evaluate import validation_reference
from nutri.experiment.rounds import read
from nutri.fields.refine import VERSION, render
from nutri.release.deploy import Deployments
from nutri.release.registry import native_catalog
from nutri.release.runtime import GPU
from nutri.service.api import blocked_digests, make_app, media_app
from nutri.service.campus import CampusInbox, signing_key
from nutri.service.evolve import evolve
from nutri.service.inference import images_for
from nutri.service.iteration import Iterations, Protection
from nutri.service.queue import FeedbackQueue
from nutri.studio.backend import serve
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, credentials
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m5 import audit as audit_decision
from scripts.bundle_contract import require
from scripts.m7_desk import DeliveryRegistry
from scripts.m8_groups import factors, group_guard, groups
from scripts.m8_intake import SCOPE, load_intake, supplements
from scripts.m8_validation import assess, guard

PORT = 8861
STATION = SCOPE / "workbench"
BENCH = ROOT / "evidence/m8/validation.json"
SOURCE_FILES = {
    "nutri/fields/refine.py",
    "nutri/fields/layout.py",
    "nutri/fields/parse.py",
    "scripts/m8_validation.py",
}


def checked_version(receipt):
    """Do not display an acceptance claim for changed parser or old scores."""
    selected = read(ROOT / "evidence/m5/selection.json")
    base = receipt["ablation"]["baseline"]
    current = receipt["ablation"]["full"]
    gpu = receipt["gpu"]
    timed = [
        dict(
            receipt["ablation"][m],
            p95_ms=float(np.percentile(gpu["timing"][m]["ms"], 95)),
        )
        for m in ("baseline", "full")
    ]
    verdict = guard(*timed)
    require(
        receipt["scope"] == "validation"
        and not receipt["locked_data_used"]
        and receipt["parser"] == VERSION
        and receipt["model"] == selected["parent"]
        and receipt["version"] == selected["validation"]
        and set(receipt["code"]) == SOURCE_FILES
        and all(
            sha(ROOT / name) == expected for name, expected in receipt["code"].items()
        )
        and [t["order"] for t in gpu["order_checks"]] == ["forward", "reverse"]
        and all(
            t["metrics"] == dict(baseline=base, full=current)
            for t in gpu["order_checks"]
        )
        and all(len(t["ms"]) == 60 for t in gpu["timing"].values())
        and gpu["decision"] == verdict
        and verdict["passed"],
        "新版需要与当前代码完全匹配的验证回执",
    )
    return dict(
        version=VERSION,
        models=[receipt["model"]],
        validation=current,
        baseline=base,
        code=digest(receipt["code"]),
        stage="M8",
        isolated=True,
    )


def additional_guard(gate, verdict):
    if verdict["passed"]:
        return gate
    return dict(
        gate,
        passed=False,
        reasons=[*gate["reasons"], *["新解析未通过 " + s for s in verdict["reasons"]]],
    )


def enable_fallback(policy, receipt):
    """Only a fully verified CPU measurement may opt its own W16 model into v2."""
    require(
        receipt["parent"] == policy["models"][0]
        and receipt["parser"] == policy["version"],
        "兼容版需对应相同父模型和解析版本",
    )
    info = receipt["runs"]["w16"]["summary"]
    require(info["device"] == "cpu" and info["mode"] == "w16", "兼容版设备不符")
    if receipt["gate"]["passed"] is not True:
        return policy
    return dict(
        policy,
        models=[*policy["models"], info["model"]],
        compatibility=dict(
            model=info["model"], validation=info["full"], auto_publish=False
        ),
    )


def check_candidate_groups(proof):
    """A stored flag alone cannot substitute for the paired group counts."""
    return bool(
        proof
        and proof.get("checks", {}).get("passed") is True
        and proof["checks"] == group_guard(proof["previous"], proof["score"])
    )


def score_job(gate, parent, record, location):
    """Never promote on a v1-only gain. Only current validation is consulted."""
    from nutri.train.pair import read_card

    images, refs, version = validation_reference(HOME)
    require(version == record["version"] == parent["version"], "训练任务的验证版本不符")
    data = read(location / "predictions.json")
    card = read_card(parent["id"], HOME)
    prior = HOME / "runs/m3" / card["binding"] / "validation"
    require(
        sha(prior / "predictions.json")
        == read(prior / "metrics.json")["outputs_sha256"]
        and sha(location / "predictions.json") == record["outputs_sha256"],
        "分组比较的预测摘要不符",
    )
    past = read(prior / "predictions.json")
    strata = factors(HOME)
    old_groups = groups(past, refs, strata)["full"]
    new_groups = groups(data, refs, strata)["full"]
    group_verdict = group_guard(old_groups, new_groups)
    scores = assess(data, refs, ("full",))["full"]
    overhead = []
    for row in data.values():
        parsed = render(row)
        overhead.append(parsed["elapsed_ms"])
    scores["p95_ms"] = float(np.percentile(overhead, 95))
    if parent["id"] == read(BENCH)["model"]:
        base = read(BENCH)
        previous = dict(
            base["ablation"]["full"], p95_ms=base["gpu"]["timing"]["full"]["p95_ms"]
        )
    else:
        previous = assess(past, refs, ("full",))["full"]
        previous["p95_ms"] = float(
            np.percentile([render(p)["elapsed_ms"] for p in past.values()], 95)
        )
    verdict = guard(previous, scores)
    return additional_guard(additional_guard(gate, verdict), group_verdict), dict(
        structured=dict(
            score=scores,
            previous=previous,
            checks=verdict,
            conditions=dict(
                previous=old_groups, score=new_groups, checks=group_verdict
            ),
            parser=VERSION,
            source=sha(BENCH),
        )
    )


class ResearchRegistry(DeliveryRegistry):
    """Reuse only verified model files. Persist admission and queue state separately."""

    def __init__(self, demos):
        self.home = HOME
        self.gpu = GPU(HOME)
        audit_decision(ROOT / "evidence/m5")
        selected = native_catalog(HOME)
        require(
            selected == read(ROOT / "evidence/m5/selection.json"), "历史发布资料变化"
        )
        self.load_rows(selected, read(ROOT / "evidence/m5/benchmark.json"), True)
        self.warm_image = ("A4962", demos["A4962"][1])
        self.initial_id = "M8-R0-43-" + self.initial[:10]
        self._catalog_lock = threading.RLock()
        self._jobs = STATION / "iterations/iterations.sqlite"
        self.validated = checked_version(read(BENCH))
        receipt = ROOT / "evidence/m8/fallback.json"
        if receipt.is_file():
            from scripts.m8_benchmark import load_acceptance

            self.validated = enable_fallback(self.validated, load_acceptance(receipt))
        if self._jobs.is_file():
            for job in self._approved_jobs():
                self.add_candidate(
                    job["trained"], job["result"]["parent_model"], job["id"]
                )

    def add_candidate(self, key, parent, job_id):
        job = next(t for t in self._approved_jobs() if t["id"] == job_id)
        x = job["result"].get("structured", {})
        require(
            x
            and x["source"] == sha(BENCH)
            and x["parser"] == VERSION
            and x["checks"] == guard(x["previous"], x["score"])
            and x["checks"]["passed"]
            and check_candidate_groups(x.get("conditions")),
            "缺少 M8 新解析守门依据",
        )
        entry = super().add_candidate(key, parent, job_id)
        if key not in self.validated["models"]:
            self.validated["models"].append(key)
        return entry


def run():
    os.umask(0o077)
    # Keep the original archived M8 web bundle intact when the campus UI is available.
    assets = ROOT / "outputs/campus/desk"
    if not (assets / "index.html").is_file():
        assets = ROOT / "outputs/m8/desk"
    require((assets / "index.html").is_file(), "先构建 M8 网页")
    demos = {
        k: v
        for k, v in images_for("demo").items()
        if k in {"A1146", "A1866", "A3920", "A4631", "A4962", "A6009", "A6045"}
    }
    protected = Protection.frozen()
    added = supplements(guard=protected)
    reg = ResearchRegistry(demos)
    model = Deployments(STATION / "release", reg)
    if len(model.history) == 1:
        model.promote(reg.parent, model.deployment_id)
    model.optimization = reg.validated
    auth = credentials(STATION / "studio")
    try:
        with local_studio(
            STATION / "studio/instance",
            PORT + 1,
            credentials=(auth["token"], auth["password"]),
        ) as client:
            _find_project(client, "NutriLoop M8 · new local feedback")
            db = FeedbackQueue(
                STATION / "feedback",
                client,
                bytes.fromhex(auth["media"]),
                media_port=PORT + 2,
            )
            it = Iterations(db, model, STATION / "iterations", protected)
            it.known_groups = {
                h: (u, r["group"])
                for u, r in added.items()
                if r["role"] == "feedback_candidate"
                for h in (r["sha256"], r["sanitized_sha256"])
            }
            it.assess_candidate = score_job
            try:
                item = verify_snapshot(
                    HOME / "data/versions" / reg.get(reg.parent)["dataset"]
                )
                check, _, _ = validation_reference(HOME)
                require(
                    item["stats"]["images"] == 50 and len(check) == 30, "原始资料不齐"
                )
            except (ValueError, OSError):
                it.training_notice = "训练资料不完整，仅可登记真实反馈。"
            else:
                it.handler = evolve
            app = make_app(
                db,
                model,
                demos,
                port=PORT,
                blocked=blocked_digests(HOME),
                iterations=it,
                assets=assets,
                supplements=added,
                campus=CampusInbox(
                    db,
                    signing_key(),
                    {key: reg.get(key) for key in reg.validated["models"]},
                    demos,
                ),
            )
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host="127.0.0.1",
                    port=PORT,
                    access_log=False,
                    log_level="warning",
                )
            )
            done = threading.Event()

            def idle():
                while not done.wait(12):
                    model.idle()

            with serve(media_app(db, PORT + 2, studio_port=PORT + 1), PORT + 2):
                threading.Thread(target=idle, daemon=True).start()
                atomic_json(
                    HOME / "audit/m8/boot.json",
                    dict(
                        when=now(),
                        port=PORT,
                        project=client.project_id,
                        model=model.model_id,
                        device=model.device,
                        deployment=model.deployment_id,
                        parser=VERSION,
                        validation=sha(BENCH),
                        batch=load_intake()["version"],
                        notice=getattr(it, "training_notice", ""),
                    ),
                )
                print("Ready", model.model_id[:10], model.device, VERSION, flush=True)
                try:
                    server.run()
                finally:
                    done.set()
    finally:
        model.close()


if __name__ == "__main__":
    run()
