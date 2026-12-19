"""Final read-only cross-check of current services, Git receipts and legacy hashes.

Checks the M7 delivery by file digests only. No sealed media, old reference
answers or individual locked predictions are input to this procedure.
"""

from __future__ import annotations

import argparse

from nutri.experiment.rounds import read
from nutri.studio.reference import now
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_benchmark import load_acceptance
from scripts.m8_check import (
    base_checks,
    check_controls,
    check_devices,
    check_exploration,
    check_fit,
    check_hashes,
    check_trace,
)
from scripts.m8_control import query
from scripts.m8_intake import load_intake
from scripts.m8_results import existing_book, verified
from scripts.m8_trace import proof
from scripts.verify_m1 import code_digest

EVIDENCE = ROOT / "evidence/m8"


def verify_chain(trace, status, it, current, compare):
    registered = trace["feedback"][0]
    slots = [j for j in it["jobs"] if j["id"] == trace["job"]]
    require(
        len(slots) == 1 and it["settings"]["auto_publish"] is False,
        "任务重复或发布策略改变",
    )
    job = slots[0]
    require(
        job["count"] == 1
        and current["reviewer"] == "01"
        and current["decision"] == "reviewed"
        and current["disposition"] == "consumed"
        and current["job"] == job["id"]
        and current["review_id"] == registered["review_id"]
        and [current["review_id"]] == job["reviews"]
        and all(current[k] == registered[k] for k in ["task", "revision"])
        and trace["trained_model"] == current["trained_model"] == job["trained"]
        and job["dataset"] == trace["child_dataset"]
        and trace["state"] == job["state"] == current["job_state"] == "rejected"
        and not job["result"]["gate"]["passed"]
        and job["auto_publish"] is False
        and status["deployment_id"] == trace["deployment"]
        and status["model"] == trace["parent_model"] == job["parent"]
        and status["device"] == "gpu"
        and status["stats"]["ingested"] >= 1
        and compare["registered"]
        and compare["trained"]
        and not compare["published"]
        and len(compare["approved"]) == 5
        and compare.get("diagnostic")
        and compare["diagnostic"]["scope"] == "training_image_only",
        "批准、训练、验证、诊断或未发布状态不能相互印证",
    )
    return dict(
        released=False,
        automatic=False,
        reviewed=True,
        registered=True,
        trained=True,
        rejected=True,
        deployment=status["deployment_id"],
        model=status["model"],
        job=job["id"],
        box_delta={k: compare["edits"][k] for k in ("before", "after", "removed")},
    )


def verify_tests(summary, ids, base):
    require(
        ids["exit"] == 0
        and ids["selected"] == ids["passed"]
        and len(set(ids["passed"])) == len(ids["passed"]) == summary["tests_passed"]
        and len(set(base["passed"])) == summary["previous_cases"]
        and summary["new_cases"] == summary["tests_passed"] - summary["previous_cases"]
        and summary["skipped"] == summary["failed"] == 0
        and set(base["passed"]) <= set(ids["passed"]),
        "历史用例发生缺失、重复或跳过",
    )
    return len(ids["passed"])


def legacy():
    sealed = read(ROOT / "evidence/m6/seal.json")["body"]["hashes"]["project"]
    check_hashes(ROOT, sealed)
    old = ROOT.parent / "提交包/NutriLoop-M7"
    rows = (old / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    names = {
        "NutriLoop-M7-课程提交.zip",
        "NutriLoop-M7-离线核对.zip",
        "先读我.md",
        "验收记录.json",
    }
    hashes = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in rows if line}
    require(
        names == set(hashes)
        and hashes["NutriLoop-M7-课程提交.zip"]
        == "0cb1c39d08fb1e3123bcbdfb7977b67e3afb2cd7ebb56586f951c03c9a9de352",
        "原交付清单不同",
    )
    check_hashes(old, hashes)
    return dict(
        sealed_m6_files=len(sealed),
        unchanged=True,
        m7_hashes=hashes,
        locked_media_opened=False,
    )


def software():
    folder = HOME / "audit/m8"
    suite = read(folder / "final-software.json")
    log = folder / "final-test-identities.json"
    prior = read(ROOT / "outputs/m7/software-48f9a6670411/final-test-identities.json")
    require(
        suite["code_sha256"] == code_digest()
        and sha(log) == suite["suite_sha256"]
        and len(prior["passed"]) == 582,
        "软件验收与当前实现或旧版用例不符",
    )
    return dict(
        previous=582,
        passed=verify_tests(suite, read(log), prior),
        skipped=0,
        failed=0,
        code=suite["code_sha256"],
    )


def active():
    status = query(8861, "/api/status")
    trace = read(EVIDENCE / "trace.json")
    item = next(r for r in load_intake()["records"] if r["id"] == "P07")
    period = query(8864, "/progress")
    with existing_book() as book:
        require(
            len(verified(book)) == 24
            and book.batch
            == period["batch"]
            == read(EVIDENCE / "independent.json")["protocol"]["batch"]
            and all(n == 0 for n in period["available"].values()),
            "人工记录不完整",
        )
    require(proof("P07") == trace["feedback"][0], "真实核准记录变化")
    it = query(8861, "/api/iterations")
    key = "/api/queue/" + item["sanitized_sha256"]
    current = query(8861, key + "/trace")
    comparison = query(8861, key + "/comparison")
    require(
        trace["feedback"][0]["model"] == status["model"]
        and comparison.get("diagnostic", {}).get("after")
        == read(EVIDENCE / "fit.json")["after"],
        "训练图复查版本不同",
    )
    digest = verify_chain(trace, status, it, current, comparison)
    fallback = load_acceptance(EVIDENCE / "fallback.json")
    cpu = fallback["runs"]["w16"]["summary"]["model"]
    require(
        (cpu in status["optimization"]["models"]) == fallback["gate"]["passed"],
        "CPU 解析资格与进程不符",
    )
    return dict(
        live=digest,
        counts=period["counts"],
        queue=status["stats"],
        current_cpu_compatibility=fallback["gate"]["passed"],
        parser=status["optimization"]["version"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-only", action="store_true")
    args = p.parse_args()
    old = legacy()
    if args.legacy_only:
        print(
            old["sealed_m6_files"],
            "sealed code files and",
            len(old["m7_hashes"]),
            "M7 artifacts verified",
        )
        return
    v = base_checks()
    data = {
        k: read(EVIDENCE / (k + ".json"))
        for k in ("controls", "exploration", "trace", "fit", "fallback", "runtime")
    }
    check_controls(data["controls"], v["version"])
    check_exploration(data["exploration"], v["version"])
    check_trace(data["trace"], v)
    check_fit(data["fit"], data["trace"])
    check_devices(data["fallback"], data["runtime"], v)
    web = read(HOME / "audit/m8/browser.json")
    require(
        web["no_posts"]
        and web["widths"] == [1440, 960, 390]
        and web["offline"]
        and web["offline_sha256"] == sha(ROOT / "outputs/m8/offline/NutriLoop-M8.html")
        and web["frontend"]
        == sha(ROOT / "outputs/m8/desk/index.html")
        == data["runtime"]["frontend"],
        "网页与运行测试不是同一版",
    )
    result = dict(
        when=now(),
        scope="current_workstation",
        defence_device_confirmed=False,
        legacy=old,
        software=software(),
        services=active(),
        browser=web,
        code=sha(ROOT / "scripts/m8_accept.py"),
    )
    atomic_json(HOME / "audit/m8/acceptance.json", result)
    print(
        "verified",
        result["software"]["passed"],
        "service",
        result["services"]["live"]["deployment"],
    )


if __name__ == "__main__":
    main()
