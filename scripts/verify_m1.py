"""M1 acceptance. Refresh tools run only in the foreground on explicit request."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from datetime import datetime

from nutri.train.supervise import atomic_json
from nutri.train.window import SHANGHAI
from scripts.assets import HOME, INDEX, ROOT, sha
from scripts.audit_data import INSPECTION, verify_inputs
from scripts.doctor import validate_gpu_receipt

BUNDLE = ROOT / "evidence/m1"
REPLAY = (
    "quality.json",
    "sample-review.csv",
    "sources.csv",
    "rights.csv",
    "screening.csv",
    "development-exclusions.csv",
    "synthetic-fields.json",
)
DYNAMIC = ("host.json", "platform.json", "dev-cells.json")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def test_counts(log):
    line = log.strip().splitlines()[-1] if log.strip() else ""
    matched = re.fullmatch(r"([1-9][0-9]*) passed(?:, [0-9]+ warnings?)? in .+", line)
    if not matched:
        raise ValueError(f"验收要求全量运行且无跳过 {line}")
    return int(matched[1])


def verify(folder):
    def load(name):
        return json.loads((folder / name).read_text())

    def rows(name):
        with (folder / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    probes = validate_gpu_receipt(folder / "host.json")
    host = load("host.json")
    for env in ["web", "ls", "det", "rec"]:
        receipt = host["environments"][env]
        require(
            receipt["ok"] and receipt["lock_sha256"] == sha(ROOT / "locks" / (env + ".txt")),
            "环境锁不一致",
        )
    platform = load("platform.json")
    ls = platform["label_studio"]
    require(
        platform["fastapi_testclient"] and ls["http"] == 200 and ls["stopped"] and ls["ok"],
        "平台启动关闭验证未通过",
    )
    q = load("quality.json")
    require(
        q["stage"] == "M1"
        and not q["formal_split_frozen"]
        and q["human_reviewed"] == 0
        and q["registered_for_training"] == 0,
        "不能提前认定正式样本或数据分区",
    )
    require(
        q["notes_sha256"] == sha(INSPECTION)
        and len(rows("sample-review.csv")) == q["inspection"]["images"] == 40,
        "图像抽查清单不一致",
    )
    require(len(rows("sources.csv")) == 3 and len(rows("rights.csv")) >= 6, "缺少来源或许可记录")
    screening = rows("screening.csv")
    excluded = rows("development-exclusions.csv")
    blocked = {r["product_group"] for r in excluded}
    ready = [r for r in screening if r["priority"] == "True"]
    require(
        len(screening) == q["raw_images"]["unviewed"]
        and len({r["duplicate_group"] for r in ready}) == q["raw_images"]["priority_groups"]
        and all(r["assigned"] == "False" and r["product_group"] not in blocked for r in screening),
        "审计与可用候选重叠或记录不一致",
    )
    dev = load("dev-cells.json")
    require(
        dev["device"] == "gpu:0"
        and not dev["human_reviewed"]
        and not dev["eligible_for_training"]
        and dev["training_steps"] == 0
        and dev["model_sha256"] == INDEX["models"][1]["sha256"]
        and dev["config_sha256"] == sha(ROOT / "configs/dev_cells.json")
        and len(dev["records"]) == dev["compared"] == 48
        and dev["equal"] == sum(r["equal"] for r in dev["records"]),
        "开发图块记录不合格",
    )
    fields = load("synthetic-fields.json")
    swapped = fields["swapped"]
    require(
        fields["source"] == "synthetic"
        and not fields["training_eligible"]
        and fields["baseline"]["f1"] == 1
        and swapped["text"]["accuracy"] == 1
        and swapped["fields"]["f1"] == 0.6
        and fields["per_100g"] == "8.4"
        and fields["volume_as_mass"] is None,
        "合成字段诊断未通过",
    )
    return dict(
        next="M2",
        eligible_for_training=0,
        confirmed_budget=False,
        gpu_tensors={
            key: [r["updated_tensors"], r["resumed_updated_tensors"]] for key, r in probes.items()
        },
        public_records=q["files"],
        public_components=q["duplicates"]["connected_groups"],
        to_screen=len(screening),
        priority=len(ready),
        synthetic_f1_swapped=swapped["fields"]["f1"],
        develop_notes_equal=dev["equal"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh", action="store_true", help="重新执行 GPU 验收、数据复算和只读识别"
    )
    refresh = parser.parse_args().refresh
    audit = HOME / "audit"
    verify_inputs(BUNDLE / "objects.csv.gz", BUNDLE / "official-exclusions.json")
    verify(BUNDLE)
    if refresh:
        for mode in ("doctor", "platform", "audit", "read-cells", "fields"):
            subprocess.run(["bash", "scripts/lab.sh", mode], check=True)
    require(
        all((audit / n).is_file() for n in REPLAY + DYNAMIC), "缺本机验收文件。先按 README 逐项核查"
    )
    for name in REPLAY:
        require(sha(audit / name) == sha(BUNDLE / name), f"复算结果发生变化 {name}")
    current = verify(audit)
    env = {**os.environ, "NUTRI_GPU_RECEIPT": str(audit / "host.json")}
    proc = subprocess.run(
        ["bash", "scripts/lab.sh", "test", "--tb=short"],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (audit / "logs/acceptance.log").write_text(proc.stdout)
    print(proc.stdout[-1800:])
    proc.check_returncode()
    passed = test_counts(proc.stdout)
    result = dict(
        stage="M1",
        state="verified",
        when=datetime.now(SHANGHAI).isoformat(),
        refreshed=refresh,
        tests_passed=passed,
        actual=current,
        snapshot={
            n: sha(BUNDLE / n)
            for n in REPLAY + DYNAMIC + ("objects.csv.gz", "official-exclusions.json")
        },
        local_proof={n: sha(audit / n) for n in DYNAMIC},
        next_requirement="M2 单图标注往返、人工筛图和隔离分区。尚未开展正式微调。",
    )
    atomic_json(audit / "milestones.json", result)
    print("M1 PASS", current)


if __name__ == "__main__":
    main()
