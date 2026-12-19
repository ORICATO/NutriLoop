"""Run the shipped weights, never the developer's inference engine or HTTP service.

The only external input is an authorized, previously sealed M6 evaluation archive.
Only its official read-only evaluator can resolve the reference. No test photos or
answers are copied to the course ZIP or made available as web resources.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from nutri.experiment.locked import compare, locked_reference, measured, run_trial
from nutri.experiment.rounds import freeze_json, read
from nutri.release.catalog import POLICY, confirm_anchor
from nutri.release.finalized import FORMAL, SEAL, match_trials, original_files
from nutri.release.replay import authorize, guard, session
from nutri.studio.client import digest
from nutri.studio.reference import now
from scripts.assets import HOME, ROOT
from scripts.m7_check import load as release_manifest

CPU_ONLY = ("M-CPU-w16", "M-CPU-fp32", "M-CPU-int8")


def available_modes(mounted, native):
    if not mounted:
        return []
    if not native:
        return list(CPU_ONLY)
    return [r["name"] for r in read(ROOT / "evidence/m6/seal.json")["body"]["models"]]


def reference_ready(vault):
    if vault is None:
        return False
    # Inspect receipts only. A partial or different archive is not a valid replay source.
    try:
        root = Path(vault)
        return (
            root.is_absolute()
            and root.resolve() == root
            and read(root / "audit/m6/seal.json")["seal"] == SEAL
            and read(root / "m6/private/formal" / SEAL / "complete.json")["signature"] == FORMAL
            and (root / "evaluation/locked").is_dir()
        )
    except (ValueError, KeyError, TypeError, OSError):
        return False


def compact(r):
    m = r["metrics"]
    return dict(
        map50=m["map50"],
        text_accuracy=m["text"]["accuracy"],
        cer=m["text"]["cer"],
        field_f1=m["e2e"]["f1"],
        table_accuracy=m["table_accuracy"],
        nrv_accuracy=m["e2e"]["nrv_accuracy"],
        tp=m["e2e"]["tp"],
        fp=m["e2e"]["fp"],
        fn=m["e2e"]["fn"],
        **m["latency"]["elapsed_ms"],
    )


def replay_identity(home, delivery):
    """A single evaluation seal can be shipped in several different course builds."""
    record = read(home / "audit/m7/install.json")
    guard(
        home.name == record["package"] == delivery["version"]
        and record["commit"] == delivery["body"]["commit"],
        "重放运行目录、安装凭据与交付清单不一致",
    )
    return record["package"]


def replay_from_bundle(model_id, seal_hash, *, home=HOME, vault=None, native=False):
    guard(
        seal_hash == SEAL and reference_ready(vault) and model_id in available_modes(True, native),
        "未连接获授权的完整封存评估档案或该运行环境不支持此版本",
    )
    vault = Path(vault)
    guard(
        home.resolve() == home
        and home != vault
        and not (home / "evaluation").exists()
        and not home.is_relative_to(vault)
        and not vault.is_relative_to(home),
        "模型目录与评估档案必须分开",
    )
    with session(home):
        release = replay_identity(home, release_manifest(ROOT))
        # Authenticate the materialized bundle before the evaluator opens the independent reference.
        manifest = authorize(home, model_id, SEAL)
        confirm_anchor(home, manifest, SEAL)
        body, images, refs = locked_reference(vault, model_id, SEAL)
        guard(body == manifest and len(images) == 40 and set(images) == set(refs), "封存身份不同")
        (profile,) = [row for row in body["models"] if row["name"] == model_id]
        (baseline,) = [row for row in original_files(vault, SEAL) if row["name"] == model_id]
        version = body["holdout"]["version"]
        original = vault / "m6/private/formal" / SEAL
        guard(
            measured(profile, original, SEAL, version, refs) == baseline, "历史分母或预测已发生变化"
        )
        key = uuid.uuid4().hex
        result = home / "m7/private/replay" / key
        guard(not result.exists() and result.resolve() == result, "重放目录异常")
        for direction in POLICY[profile["device"] + "_passes"]:
            # All model and dictionary paths are under the independent home. The
            # reference files are only passed to the existing unmodified evaluator.
            run_trial(
                result / model_id / direction, profile, SEAL, version, images, refs, direction, home
            )
        current = measured(profile, result, SEAL, version, refs)
        checked = compare(baseline, current)
        checked["all_passes_equal"] = match_trials(baseline["trials"], current["trials"])
        for field, output in (("field_digest", "field_equal"), ("output_digest", "output_equal")):
            checked[output] = all(
                a[field] == b[field]
                for a, b in zip(baseline["trials"], current["trials"], strict=True)
            )
        guard(
            not (home / "evaluation").exists()
            and authorize(home, model_id, SEAL) == body
            and original_files(vault, SEAL)[body["models"].index(profile)] == baseline,
            "重放期间引用或历史记录改变",
        )
        final, after, checkrefs = locked_reference(vault, model_id, SEAL)
        guard(body == final and images == after and refs == checkrefs, "重放期间测试材料发生变化")
        guard(replay_identity(home, release_manifest(ROOT)) == release, "重放期间交付版本变化")
        a, b = compact(baseline), compact(current)
        record = dict(
            when=now(),
            release=release,
            scope="locked",
            seal=SEAL,
            version=version,
            historical=FORMAL,
            name=model_id,
            model=profile["model"],
            device=profile["device"],
            request=key,
            images=len(images),
            fields=current["metrics"]["e2e"]["reference_fields"],
            image_ids_sha256=digest(current["image_ids"]),
            counts_sha256=digest(current["counts"]),
            checks=checked,
            passed=all(checked.values()),
            files_preserved=True,
            old_outputs=[t["output_file"] for t in baseline["trials"]],
            new_outputs=[t["output_file"] for t in current["trials"]],
            original=a,
            replayed=b,
            delta={k: b[k] - a[k] for k in a},
            pass_order=[t["direction"] for t in current["trials"]],
            package_weights=profile["weights"],
            independent_model_home=True,
            reference_source="external_M6_readonly",
            scoring_code=body["evaluation_source"]["commit"],
            test_files_in_bundle=False,
        )
        freeze_json(result / "verified.json", record)
        freeze_json(home / "audit/m7/replay" / (key + ".json"), record)
        return record
