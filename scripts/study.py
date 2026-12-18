"""Owner tools for the isolated 12-image study. Only human files enter the analysis."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict

from nutri.data.intake import store_bytes
from nutri.handoff.crypto import read_return
from nutri.handoff.study import inspect_study, issue, validate_response
from nutri.service.inference import images_for
from nutri.studio.cold import active_split, stage_dir
from nutri.studio.timing import summarize_trials
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.cold_stage import load_reviewed
from scripts.handoff import export_key_file

DESK = ROOT / "outputs/M3-人工计时"
ACTORS = ("02", "03")


def publish(home=HOME, desk=DESK):
    stage = stage_dir(home, "timing")
    private = stage / "study"
    samples = images_for("timing", home)
    pred = json.loads((stage / "predictions.json").read_text())
    summary = json.loads((home / "audit/m3/initial-predictions.json").read_text())
    if (
        pred["model"] != summary["model"]
        or pred["split"] != active_split(home)
        or summary["timing"]["sha256"] != sha(stage / "predictions.json")
        or set(samples) != set(pred["predictions"])
    ):
        raise ValueError("计时任务与起步版本不符")
    tasks = {}
    for uid, (s, file) in samples.items():
        r = pred["predictions"][uid]
        if r["sha256"] != s.sanitized_sha256:
            raise ValueError("计时图片版本不符")
        tasks[uid] = dict(
            uid=uid,
            width=s.width,
            height=s.height,
            revision=0,
            asset_sha256=s.sanitized_sha256,
            path=file,
            regions=r["snapshot"]["editor"],
        )
    for name in ("仅组长保留", "待分发", "回传放这里"):
        (desk / name).mkdir(parents=True, exist_ok=True)
    records = []
    conditions = {u: set() for u in tasks}
    for actor in ACTORS:
        file = issue(tasks, pred["split"], pred["model"], actor, private, desk)
        export_key_file(private, actor, desk)
        key = (private / (actor + ".key")).read_text().strip()
        header = inspect_study(file, key)
        n = 0
        for t in header["tasks"]:
            u = t["uid"]
            conditions[u].add(t["condition"])
            expected = tasks[u]["regions"] if t["condition"] == "assisted" else []
            if t["regions"] != expected or t["asset_sha256"] != tasks[u]["asset_sha256"]:
                raise ValueError("手工图混入预填")
            n += len(t["regions"])
        record = dict(
            actor=actor,
            manual=6,
            assisted=6,
            suggested_regions=n,
            file=file.name,
            bytes=file.stat().st_size,
            sha256=sha(file),
        )
        print(file.name, record["bytes"], "bytes", n, "proposed regions", flush=True)
        records.append(record)
    if not all(v == {"manual", "assisted"} for v in conditions.values()):
        raise ValueError("试验不平衡")
    atomic_json(
        home / "audit/m3/timing-issued.json",
        dict(
            split=pred["split"],
            model=pred["model"],
            pairs=12,
            packets=records,
            independent_reference_included=False,
        ),
    )
    (desk / "组长说明.txt").write_text(
        "M3 计时任务，与先前的复核分开。每人仅发对应 ZIP 和本次口令，口令单独发送。\n"
        "02、03 各 12 张，每张只做一次。6 张手工、6 张校正。请独立完成，不交换图片和答案。\n"
        "完成 12 / 12 后，请两人各回传最后导出的 .nlreturn 文件，放在本目录的“回传放这里”。\n"
        "01 另在本机核定参考答案，不看 02、03 的操作结果。\n"
        "核对或合并均在组长电脑上执行。只有两人文件完整且 01 参考齐全，才能统计实际耗时和漏标率。\n",
        encoding="utf-8-sig",
        newline="\r\n",
    )
    for name, action in (
        ("01_核对计时文件", "check"),
        ("02_合并计时文件", "import"),
        ("03_统计配对结果", "summary"),
    ):
        (desk / (name + ".cmd")).write_bytes(
            (
                '@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0..\\.." || exit /b 1\r\n'
                f"wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh study {action}\r\npause\r\n"
            ).encode("ascii")
        )


def receive(action, home=HOME, desk=DESK):
    folder = stage_dir(home, "timing") / "study"
    found = {}
    for file in (desk / "回传放这里").iterdir():
        if file.suffix.lower() != ".nlreturn":
            continue
        if not file.is_file() or file.is_symlink() or file.stat().st_size > 12 * 1024**2:
            raise ValueError("计时文件异常")
        raw = file.read_bytes()
        if raw[6:8] not in (b"02", b"03"):
            raise ValueError("未知成员")
        op = raw[6:8].decode()
        if op in found:
            raise ValueError("同一成员请只留最后一份进度")
        head = json.loads((folder / (op + ".json")).read_text())
        if head["split"] != active_split(home):
            raise ValueError("计时分区不一致")
        reply = read_return((folder / (op + ".key")).read_text().strip(), raw)
        rows = validate_response(head, reply)
        target = folder / "received" / (op + ".nlreturn")
        if target.exists():
            accepted = read_return(
                (folder / (op + ".key")).read_text().strip(), target.read_bytes()
            )
            if accepted != reply:
                raise ValueError("已存在不同版本，禁止覆盖")
        found[op] = (target, raw)
        print(
            "成员",
            op,
            "已验证",
            len(rows),
            "张，含续做",
            sum(r["restores"] > 0 for r in rows),
            "张",
        )
    if not found:
        raise ValueError("暂未收到计时文件")
    if action == "import":
        for target, raw in found.values():
            if not target.exists():
                store_bytes(target, raw)
        print("已合并", len(found), "份计时文件。")
    else:
        print("仅核对，未合并。")


def summary(home=HOME, desk=DESK):
    folder = stage_dir(home, "timing") / "study"
    if not (home / "audit/m3/timing.json").exists() or not all(
        (folder / "received" / (op + ".nlreturn")).is_file() for op in ACTORS
    ):
        raise ValueError("尚需两位组员及成员 01 的参考，不能生成成绩")
    refs = load_reviewed(home, "timing")
    by_uid = {x.sample.image_id: [asdict(r) for r in x.regions] for x in refs}
    reference = {u: by_uid[u] for u in images_for("timing", home)}
    trials = []
    versions = set()
    for op in ACTORS:
        meta = json.loads((folder / (op + ".json")).read_text())
        versions.add(meta["model"])
        data = (folder / "received" / (op + ".nlreturn")).read_bytes()
        trials += validate_response(
            meta, read_return((folder / (op + ".key")).read_text().strip(), data)
        )
    if len(versions) != 1:
        raise ValueError("预标注模型有变化")
    result = summarize_trials(trials, reference)
    batch = json.loads((folder.parent / "predictions.json").read_text())
    if batch["model"] not in versions:
        raise ValueError("计时建议使用了不同的模型")
    from nutri.studio.comparison import from_batch

    comparison = from_batch(trials, reference, batch)
    atomic_json(home / "audit/m3/timing-comparison.json", comparison)
    atomic_json(desk / "仅组长保留" / "计时对照分析.json", comparison)
    # Pre-computation occurred before the operators received a packet. Do not
    # fold inference into either the active seconds or the local image wait.
    result["pregeneration_ms"] = {
        u: batch["predictions"][u]["snapshot"]["elapsed_ms"] for u in reference
    }
    with (desk / "仅组长保留" / "逐图配对差值.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(result["paired_deltas"][0]))
        writer.writeheader()
        writer.writerows(result["paired_deltas"])
    result.update(
        source="human_crossover",
        reviewer="01",
        model=versions.pop(),
        restores=sum(t["restores"] for t in trials),
        pauses=sum(t["pauses"] for t in trials),
        threshold=0.5,
    )
    rows = result.pop("rows")
    atomic_json(folder / "per-image.json", rows)
    with (desk / "仅组长保留" / "逐图计时.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result["measurements_sha256"] = sha(folder / "per-image.json")
    atomic_json(home / "audit/m3/timing-results.json", result)
    atomic_json(desk / "仅组长保留" / "计时结果.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["issue", "check", "import", "summary"])
    action = p.parse_args().action
    try:
        if action == "issue":
            publish()
        elif action == "summary":
            summary()
        else:
            receive(action)
    except (ValueError, KeyError, TypeError, OSError) as e:
        raise SystemExit(f"未完成。{str(e)[:180]}") from None
