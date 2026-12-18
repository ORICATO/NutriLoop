"""Closed CLI. No overrides for the cohorts, test path, thresholds, seed or live model."""

from __future__ import annotations

import argparse
import json
import os

from nutri.experiment.rounds import read
from nutri.release.catalog import inventory
from nutri.release.replay import authorize, guard, replay, safe_artifact, seal
from scripts.assets import HOME, ROOT


def parser():
    p = argparse.ArgumentParser(allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("seal", help="锁定 M2 至 M5 的正式版本、复训凭据和评分规则")
    sub.add_parser("evaluate-locked", help="按已封存顺序完成全量评估，完整试次不覆盖")
    sub.add_parser("verify-locked", help="从已保存的逐图预测重算全部指标，不重新推理")
    sub.add_parser("verify-seal", help="仅检查封存版本，不打开测试答案")
    sub.add_parser("replay", help="使用原权重重放一份正式评估").add_argument("model")
    return p


def main():
    os.umask(0o077)
    args = parser().parse_args()
    if args.command == "seal":
        key = seal(*inventory())
        print("Frozen", key, "21 GPU + 4 CPU. Test reference stays closed.")
        return
    key = read(safe_artifact(ROOT, "evidence/m6/seal.json"))["seal"]
    if args.command == "verify-seal":
        from nutri.release.catalog import confirm_anchor

        confirm_anchor(HOME, authorize(HOME, "M0-s17", key), key)
        print("Verified", key)
    elif args.command == "replay":
        result = replay(args.model, key)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        guard(result["passed"], "重放存在非计时差异，原记录已保留")
    else:
        from nutri.experiment.locked import evaluate_locked

        result = evaluate_locked(key, check_only=args.command == "verify-locked")
        print(json.dumps(result["primary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
