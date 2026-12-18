"""Fast read-only status for the project operator. Full acceptance is a separate command."""

from __future__ import annotations

import sqlite3

from nutri.experiment.ledger import status
from nutri.experiment.rounds import directory, read
from scripts.assets import HOME


def counts(loc):
    # This is our workflow log, separate from Label Studio's private storage.
    path = loc / "actions/workflow.db"
    if not path.is_file():
        return {}
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        return dict(db.execute("select state,count(*) from latest group by state"))


def lines(home=HOME):
    yield "NutriLoop · M4 三轮等预算对照"
    yield "A 分层随机，B 反馈优先。每轮 40 款候选，三种子各选 20 款。"
    for n in (1, 2, 3):
        loc = directory(n, home)
        work = status(n, home)
        c = counts(loc)
        if not work["predictions"]:
            yield f"R{n} · 等待候选预测"
            continue
        total = len(read(loc / "locked.json")["union"]) if work["locked"] else None
        review = (
            f"复核 {c.get('approved', 0)}/{total}，退回 {c.get('returned', 0)}"
            if total
            else "待锁定名单"
        )
        done = "验证完成" if work["validated"] else "尚未验证"
        exported = "已回读" if work["approved"] else "未导出"
        yield (
            f"R{n} · 预测 {work['predictions']}/120，粗审 {work['coarse']}/40，"
            f"{review}，{exported}，模型 {work['trained']}/6，{done}"
        )
        ledger = home / "audit/m4" / ("R" + str(n)) / "ledger.json"
        if work["validated"] and ledger.is_file():
            row = read(ledger)
            yield (
                f"   验证字段 F1  A {row['means']['A']['field_f1']:.2%}，B {row['means']['B']['field_f1']:.2%}，"
                f"差值 {100 * row['comparison']['delta']:+.2f} 个百分点"
            )
    w = home / "audit/m4-training-window.json"
    if w.is_file() and read(w)["state"] == "active":
        state = read(w)
        folder = home / "runs/m3" / state["binding"]
        spec = read(folder / "spec.json")
        child = "rec" if (folder / "det/done.json").is_file() else "det"
        latest = folder / child / "latest.json"
        step = read(latest)["step"] if latest.exists() else 0
        yield (
            f"最近活动训练 R{spec['round']} {spec['strategy']} 种子 {spec['seed']} · {child} "
            f"已保存 {step} / {spec['recipe'][child]['baseline_steps']} 步"
        )
    yield "进度来自本机工作记录。完整复查请运行 bash scripts/lab.sh m4 --require-complete。"


if __name__ == "__main__":
    print("\n".join(lines()))
