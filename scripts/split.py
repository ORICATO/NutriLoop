"""Preview live aggregate counts. --freeze explicitly creates the irreversible role assignment."""

from __future__ import annotations

import argparse
import json
import os

from nutri.data.freeze import check_frozen, freeze, partition_summary
from nutri.data.split import PROFILES
from nutri.screen.queue import live_queue
from nutri.train.supervise import atomic_json
from scripts.assets import HOME


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES), default="public240")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    q = live_queue()
    report = partition_summary(q, args.profile)
    if args.freeze or q.frozen():
        result = (
            freeze(q, args.profile, args.seed)
            if args.freeze
            else check_frozen(q.path.parent / "frozen")
        )
        report.update(
            frozen=True, split_version=result["version"], counts=result["counts"], ready=True
        )
    else:
        report["frozen"] = False
    atomic_json(HOME / "audit/m2/screen-progress.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ready"]:
        print(f"待人工筛查。尚缺 {report['remaining']} 款合格商品，未创建正式分区。")
    elif not report["frozen"]:
        print("数量达标，核对后运行 split --profile public240 --freeze 冻结。")


if __name__ == "__main__":
    main()
