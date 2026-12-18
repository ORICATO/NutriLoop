"""Operational guard for the *already completed* M6 record.

No code in the sealed evaluator is changed here. The standard CLI and web service
verify the committed trial files before running anything and check every direction of
a replay. New timing measurements always stay outside the original archive.
"""

from __future__ import annotations

import json
import os

from nutri.experiment.locked import evaluate_locked, finished, load_trial, signatures
from nutri.experiment.rounds import freeze_json, read
from nutri.release.replay import guard, safe_artifact
from nutri.release.replay import replay as sealed_replay
from scripts.assets import HOME, sha

# The seal predates inference. FORMAL is a separate checksum of the completed result files.
SEAL = "ba8a54e3853342aa444a85bbde6677b15b563ec08b5f9c3bb2e71c487a0d0a40"
FORMAL = "e772923df3fa160af9759cfce440f0eba4c558f3ea6e4f1621c60d08c7b527cf"


def original_files(home, key):
    guard(key == SEAL, "未登记的封存号")
    base, index = finished(home, key)
    guard(index["signature"] == FORMAL, "正式账本与已完成的评估不同")
    rows = read(base / "records.json")
    for r in rows:
        for trial in r["trials"]:
            prefix = r["name"] + "/" + trial["direction"] + "/"
            for filename, field in (
                ("predictions.json", "output_file"),
                ("receipt.json", "receipt"),
            ):
                guard(
                    sha(safe_artifact(base, prefix + filename)) == trial[field],
                    "历史试次缺失或已变化，需恢复原备份",
                )
    return rows


def verify_complete(home, key):
    # The first run used the sealed evaluator's resumable writer. All 29 trials
    # are committed now. A lost directory is corruption, not a pending trial.
    original_files(home, key)
    return evaluate_locked(key, home=home, check_only=True)


def match_trials(original, new):
    keys = (
        "direction",
        "output_digest",
        "field_digest",
        "order_digest",
        "batch",
        "threads",
        "warmup",
        "cores",
    )
    return bool(
        original
        and len(original) == len(new)
        and all(all(a[k] == b[k] for k in keys) for a, b in zip(original, new, strict=True))
    )


def certify_replay(home, old, receipt):
    """Compare forward and reverse observations, not just their aggregate scores."""
    key = receipt["seal"]
    guard(
        receipt["historical"] == FORMAL
        and key == SEAL
        and all(receipt[k] == old[k] for k in ("name", "version", "model", "device", "seal")),
        "重放与老版本绑定不同",
    )
    rid = receipt["request"]
    guard(len(rid) == 32 and all(c in "0123456789abcdef" for c in rid), "运行编号不正确")
    root = home / "m6/private/replays" / rid
    guard(
        root.resolve() == root and read(safe_artifact(root, "replay.json")) == receipt,
        "运行回执不匹配",
    )
    modes = ["forward", "reverse"] if old["device"] == "cpu" else ["forward"]
    guard(
        [r["direction"] for r in old["trials"]] == modes
        and len(receipt["new_outputs"]) == len(modes),
        "测量方向或记录不全",
    )
    current = []
    for direction, raw_sha in zip(modes, receipt["new_outputs"], strict=True):
        order = old["image_ids"] if direction == "forward" else old["image_ids"][::-1]
        stamp, outputs = load_trial(
            root / old["name"] / direction, old, key, old["version"], order, direction
        )
        guard(stamp["file_sha256"] == raw_sha, "重放文件与回执不一致")
        from nutri.studio.client import digest

        current.append(
            dict(
                direction=direction,
                order_digest=digest(order),
                **{k: stamp[k] for k in ("batch", "threads", "warmup", "cores")},
                **signatures(outputs),
            )
        )
    all_checks = dict(receipt["checks"])
    all_checks["output_equal"] &= all(
        a["output_digest"] == b["output_digest"] for a, b in zip(old["trials"], current)
    )
    all_checks["field_equal"] &= all(
        a["field_digest"] == b["field_digest"] for a, b in zip(old["trials"], current)
    )
    all_checks["all_passes_equal"] = match_trials(old["trials"], current)
    result = dict(receipt, checks=all_checks, passed=all(all_checks.values()), passes=current)
    # Preserve the original evaluator's receipt and separately certify the live result.
    freeze_json(home / "audit/m6/verified-replays" / (rid + ".json"), result)
    return result


def replay(model_id, seal_hash, *, home=HOME):
    rows = original_files(home, seal_hash)
    chosen = [r for r in rows if r["name"] == model_id]
    guard(len(chosen) == 1, "未登记的模型")
    receipt = sealed_replay(model_id, seal_hash, home=home)
    original_files(home, seal_hash)
    return certify_replay(home, chosen[0], receipt)


def main():
    from scripts.m6_evaluate import parser

    os.umask(0o077)
    args = parser().parse_args()
    if args.command == "replay":
        result = replay(args.model, SEAL)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        guard(result["passed"], "存在非计时差异，请核查各推理方向")
    else:
        guard(args.command in ("evaluate-locked", "verify-locked"), "仅接受既有结果核查")
        print(json.dumps(verify_complete(HOME, SEAL)["primary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
