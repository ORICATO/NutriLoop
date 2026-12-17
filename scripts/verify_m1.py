"""M1 acceptance. Refresh tools run only in the foreground on explicit request."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from nutri.train.supervise import atomic_json
from nutri.train.window import SHANGHAI
from scripts.assets import HOME, INDEX, ROOT, sha
from scripts.audit_data import INSPECTION, verify_inputs
from scripts.doctor import validate_gpu_receipt
from scripts.read_cells import normalize

BUNDLE = ROOT / "evidence/m1"
TEST_LIST = ROOT / "configs/m1-tests.txt"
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


def suite_environment(audit):
    """Prevent developer pytest flags from hiding entire test files."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", NUTRI_GPU_RECEIPT=str(audit / "host.json"))
    return env


def check_suite(required, selected, passed, count):
    # Compare identities as well as counts. Duplicating one passing test cannot
    # compensate for a missing GPU or isolation check.
    require(len(required) == len(set(required)) == count > 0, "验收测试数量或清单重复")
    require(
        sorted(required) == sorted(selected) == sorted(passed), "实际收集或通过的测试和 M1 清单不符"
    )
    return True


def run_suite(audit):
    env = suite_environment(audit)
    required = TEST_LIST.read_text().splitlines()
    targets = sorted({node.split("::")[0] for node in required})
    if not targets or not all(re.fullmatch(r"tests/test_[a-z0-9_]+\.py", p) for p in targets):
        raise ValueError("验收文件清单无效")
    # A unique receipt cannot accidentally reuse the log from a previous run.
    (audit / "logs").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=audit) as work:
        log = Path(work) / "items.json"
        env["NUTRI_M1_TEST_LOG"] = str(log)
        proc = subprocess.run(
            ["bash", "scripts/lab.sh", "test", "-p", "scripts.suite_log", "--tb=short", *targets],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (audit / "logs/acceptance.log").write_text(proc.stdout)
        print(proc.stdout[-1800:])
        proc.check_returncode()
        count = test_counts(proc.stdout)
        receipt = json.loads(log.read_text())
    require(receipt["exit"] == 0, "测试异常退出")
    check_suite(required, receipt["selected"], receipt["passed"], count)
    atomic_json(audit / "test-identities.json", receipt)
    return count


def verify_observations(dev, sample_rows):
    """Recompute every equality from the original visual notes in fixed cell order."""
    examples = json.loads((ROOT / "configs/dev_cells.json").read_text())["examples"]
    expected = []
    ids = {r["preview"]: r["uid"] for r in sample_rows}
    for ex in examples:
        require(ids.get(ex["preview"]) == ex["uid"], "开发样例与抽查商品不一致")
        for kind, note, _ in ex["cells"]:
            expected.append((ex["preview"], kind, note))
    require(
        dev["scope"] == "development_only" and dev["detection"] == "fixed_visual_boxes",
        "开发图块不能声称自动定位或正式评估",
    )
    matched = Counter()
    for exp, row in zip(expected, dev["records"], strict=True):
        require(
            (row["preview"], row["kind"], row["visual_note"]) == exp,
            "文字框顺序、类型或目视笔记不符",
        )
        equal = normalize(row["prediction"]) == normalize(exp[2])
        require(row["equal"] is equal, "文字匹配标记与逐项复算不符")
        if equal:
            matched[row["kind"]] += 1
    require(
        dict(matched) == dev["same_by_kind"] and sum(matched.values()) == dev["equal"],
        "文字计数与分类结果不一致",
    )


def verify_isolation(screening, excluded, samples, q):
    """Use every shared identity, including transitive duplicate groups."""
    for column in ("uid", "product_group", "sha256", "duplicate_group"):
        blocked = {r[column] for r in excluded}
        pool = {r[column] for r in screening}
        require(
            "" not in blocked | pool and blocked.isdisjoint(pool),
            f"筛查名单与隔离名单重叠 {column}",
        )
        require(len(pool) == len(screening), f"M1 候选重复 {column}")
    dev_only = {r["uid"]: r for r in excluded if r["reason"] == "development_only"}
    require(
        len(dev_only) == q["inspection"]["all_exposed_images"]
        and len(excluded) == len(dev_only) + q["excluded_records"]
        and sum(r["reason"] == "official_holdout" for r in excluded) == q["excluded_records"],
        "官方保留或开发隔离记录缺失",
    )
    require(len({r["uid"] for r in samples}) == len(samples), "抽查编号重复")
    for sample in samples:
        corresponding = dev_only.get(sample["uid"])
        require(
            corresponding is not None
            and sample["training_approved"] == "False"
            and all(corresponding[k] == sample[k] for k in ("product_group", "sha256")),
            "已抽查样例未隔离或身份不符",
        )


def code_digest():
    """Bind the receipt to the exact code, tests, configuration and dependency locks."""
    files = [ROOT / "pytest.ini"]
    for folder in ("nutri", "scripts", "tests", "locks", "configs"):
        files.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file() and p.suffix in {".py", ".sh", ".txt", ".json", ".yaml", ".csv"}
        )
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update((file.relative_to(ROOT).as_posix() + "\0" + sha(file) + "\n").encode())
    return digest.hexdigest()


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
    samples = rows("sample-review.csv")
    verify_isolation(screening, excluded, samples, q)
    ready = [r for r in screening if r["priority"] == "True"]
    require(
        len(screening) == q["raw_images"]["unviewed"]
        and len({r["duplicate_group"] for r in ready}) == q["raw_images"]["priority_groups"]
        and len(ready) == q["raw_images"]["priority_images"]
        and all(r["assigned"] == "False" for r in screening),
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
    verify_observations(dev, samples)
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
    passed = run_suite(audit)
    result = dict(
        stage="M1",
        state="verified",
        when=datetime.now(SHANGHAI).isoformat(),
        refreshed=refresh,
        tests_passed=passed,
        code_sha256=code_digest(),
        required_tests_sha256=sha(TEST_LIST),
        test_identities_sha256=sha(audit / "test-identities.json"),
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
