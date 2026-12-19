"""Offline, training-only reconstruction of the registered M0-s17 on a GPU.

The algorithms, checkpoint logic and foreground lease are those already verified
in M6. No evaluation reference is needed. Verification uses weight tensors only.
"""

from __future__ import annotations

import fcntl
import os
import re

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import freeze_json, read
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.train.pair import read_card
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m4_replay import target
from scripts.m6_retrain import (
    check_work,
    identity_for,
    repeat,
    verify_inputs,
    verify_params,
)


def training_root(home, binding, env):
    require(
        re.fullmatch("[0-9a-f]{64}", binding)
        and not any(env.get(k) for k in ("NUTRI_M7_VAULT", "NUTRI_M7_OPERATOR", "NUTRI_M7_MEDIA")),
        "复训不接收评估档案、标注服务或外部图片路径",
    )
    root = home / "m7/private/retrain" / binding
    require(
        home.resolve() == home
        and root.resolve() == root
        and not (home / "evaluation").exists()
        and not (home / "data/test").exists(),
        "训练副本必须位于独立的交付安装内",
    )
    check_work(root)
    if root.exists():
        # isolated_project creates these four links and verifies their exact targets.
        permitted = {"env", "weights", "vendor", "audit/gpu.lock"}
        for path in root.rglob("*"):
            if path.is_symlink():
                key = path.relative_to(root).as_posix()
                require(
                    key in permitted and path.resolve() == (home / key).resolve(),
                    "训练副本链接异常",
                )
    return root


def verify_updates(results):
    require(
        set(results) == {"det", "rec"}
        and all(r["steps"] > 0 and r["changed_parameters"] > 0 for r in results.values()),
        "双模型必须完成实际参数更新",
    )
    return dict(
        all_parameters_equal=all(v["parameters"]["equal"] is True for v in results.values()),
        all_files_equal=all(v["file_equal"] is True for v in results.values()),
    )


def retrain(home=HOME):
    """Repeat from the archived initialization. Never train on a model selected by a request."""
    release = read(ROOT / "DELIVERY.json")["version"]
    require(home.name == release and (home / "env").is_symlink(), "请从课程包独立入口启动")
    card, _, _ = target(0, "R0", 17, home)
    identity, dictionary = verify_inputs(home, card)
    original = read(ROOT / "evidence/m6/reproduction.json")
    require(
        card["id"] == original["original"]
        and card["binding"] == original["binding"]
        and card["dataset"] == original["dataset"]
        and digest(card["recipe"]) == original["config"]
        and card["source"] == original["source"]
        and all(sha(ROOT / path) == h for path, h in original["controller"].items()),
        "复训三元组或前台监督程序与已归档的 M6 原件不符",
    )
    work = training_root(home, card["binding"], os.environ)
    work.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (work / "owner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for label, value in (
            ("数据版本", card["dataset"]),
            ("配置摘要", original["config"]),
            ("历史提交", card["source"]["commit"]),
        ):
            print(label, value, flush=True)
        done = work / "trained.json"
        if not done.is_file():
            print("正在复训 30 张历史图，按原训练计划自动保存断点。", flush=True)
            repeat(home, work, card, identity, dictionary)
        else:
            print("已存在完成的本版独立副本，只校验训练记录和参数，不计作新训练。", flush=True)
        trained = read(done)
        replica = read_card(trained["model"], work)
        check_work(work)
        data = verify_snapshot(work / "data/versions" / card["dataset"])
        require(
            identity_for(replica) == identity
            and replica["id"] != card["id"]
            and trained["version"] == card["dataset"]
            and trained["binding"] == card["binding"]
            and trained["images"] == len(data["ids"]) == 30
            and trained["training_ids"] == digest(data["ids"])
            and not trained["locked_present"]
            and not trained["validation_present"]
            and data == verify_snapshot(home / "data/versions" / card["dataset"])
            and len(list((work / "data/versions").iterdir())) == 1,
            "训练输入或副本身份发生变化",
        )
        lease = read(work / "audit/m4-training-window.json")
        require(
            lease["state"] == "closed"
            and lease["binding"] == card["binding"]
            and lease["window"]["mode"] == "foreground",
            "GPU 训练窗口未确认",
        )
        params = verify_params(home, work, card, replica)
        comparison = verify_updates(params)
        receipt = home / "audit/m7/training.json"
        result = dict(
            release=release,
            name="M0-s17",
            device="gpu:0",
            original=card["id"],
            replica=replica["id"],
            training_images=30,
            validation_images=0,
            locked_images=0,
            scope="training_only",
            dataset=card["dataset"],
            config=original["config"],
            source=card["source"],
            binding=card["binding"],
            seed=17,
            dictionary=card["dictionary"],
            initial=card["initial"],
            completed=trained["finished"],
            components=params,
            **comparison,
        )
        # A repeated click rechecks the original receipt, leaving the evidence timestamp unchanged.
        if receipt.exists():
            saved = read(receipt)
            require(
                {k: v for k, v in saved.items() if k != "verified_at"} == result,
                "副本核对结果有变动",
            )
        else:
            freeze_json(receipt, dict(**result, verified_at=now()))
        for key, row in params.items():
            print(
                key,
                row["steps"],
                "步，已更新参数",
                row["changed_parameters"],
                "张量一致",
                row["parameters"]["equal"],
                "文件一致",
                row["file_equal"],
            )
        print("训练核对回执", receipt, flush=True)
        require(comparison["all_parameters_equal"], "复训参数不完全相同，请保留本机回执")
        print("R0-17 参数核对通过。此操作没有执行评估、替换历史模型或部署。")
        return result


if __name__ == "__main__":
    os.umask(0o077)
    retrain()
