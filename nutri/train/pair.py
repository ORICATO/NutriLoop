"""Reproducible, sequential, single-GPU training; the coordinator only needs the web environment."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from nutri.data.freeze import verify_training_selection
from nutri.data.intake import store_bytes
from nutri.data.snapshot import verify_snapshot
from nutri.studio.cold import active_split
from nutri.train.common import load_pointer, stable
from nutri.train.supervise import atomic_json, boot_id, remaining, run
from nutri.train.window import SHANGHAI, ForegroundWindow, TrainingWindow
from scripts.assets import HOME, INDEX, OCR_DIR, ROOT, sha, validate
from scripts.cold_stage import load_reviewed


@dataclass(frozen=True)
class Resume:
    dataset: str
    recipe: str
    source: str
    step: int
    total: int

    def resume_step(self, dataset, recipe, source, total):
        if (dataset, recipe, source, total) != (
            self.dataset,
            self.recipe,
            self.source,
            self.total,
        ) or not 0 <= self.step <= total:
            raise ValueError("数据、配方、代码或更新数已变化")
        return self.step


def check_dataset(manifest, mode):
    sizes = {"warm": 10, "baseline": 30}
    ids = manifest.get("ids", [])
    if (
        mode not in sizes
        or manifest.get("scope") != "training"
        or manifest.get("training_eligible") is not True
        or len(ids) != sizes[mode]
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("只能使用对应阶段的真实训练快照")


def training_data(home, mode):
    # All dependencies are checked before any child can see the device.
    if mode not in ("warm", "baseline"):
        raise ValueError("未知训练模式")
    stage = "start" if mode == "warm" else "prefill"
    receipt = json.loads((home / "audit/m3" / (stage + ".json")).read_text())
    if (
        not receipt["independent_review"]
        or receipt["split"] != active_split(home)
        or receipt["stage"] != stage
        or receipt["approved"] != (10 if stage == "start" else 20)
    ):
        raise ValueError("未通过人工复核")
    root = home / "data/versions" / receipt["dataset"]
    if root.parent.resolve() != (home / "data/versions").resolve() or root.is_symlink():
        raise ValueError("非法训练路径")
    manifest = verify_snapshot(root)
    check_dataset(manifest, mode)
    reviewed = load_reviewed(home, "start")
    if mode == "baseline":
        reviewed += load_reviewed(home, "prefill")
    verify_training_selection(home, reviewed, manifest["parent"])
    if (
        sorted(x.sample.image_id for x in reviewed) != manifest["ids"]
        or manifest["stats"] != receipt["stats"]
    ):
        raise ValueError("训练名单或来源不一致")
    for item in reviewed:
        uid = item.sample.image_id
        if manifest["files"]["images/" + uid + ".png"] != item.sample.sanitized_sha256:
            raise ValueError("训练图片摘要变化")
    for line in (root / "rec_train.txt").read_text().splitlines():
        rel, text = line.split("\t")
        if (
            not text
            or rel not in manifest["files"]
            or Path(rel).parent != Path("ocr/crops")
            or Path(rel).name.split("--")[0] not in manifest["ids"]
        ):
            raise ValueError("OCR 索引跨版本")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("快照不可含符号链接")
    return manifest


def archive_source(home=HOME):
    """Execute the saved source tree, so an edit during training cannot change it."""
    inputs = ["nutri", "scripts", "configs", "locks", "web", "pytest.ini"]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    if git("status", "--porcelain", "--", *inputs).strip():
        raise ValueError("训练前需要固定改动的程序、配置与依赖版本")
    rev = git("rev-parse", "HEAD").decode().strip()
    root = home / "registry/code" / rev
    root.mkdir(parents=True, exist_ok=True)
    data = git("archive", "--format=zip", rev, "--", *inputs)
    archive = root / "code.zip"
    if archive.exists() and archive.read_bytes() != data:
        raise ValueError("源码快照不一致")
    if not archive.exists():
        archive.write_bytes(data)
    with zipfile.ZipFile(archive) as z:
        if not (root / "tree").exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                z.extractall(tmp)
                Path(tmp).rename(root / "tree")
        for name in z.namelist():
            if not name.endswith("/") and (root / "tree" / name).read_bytes() != z.read(name):
                raise ValueError("执行副本与源码不一致")
    return dict(
        commit=rev,
        sha256=sha(archive),
        locks={k.name: sha(k) for k in sorted((ROOT / "locks").glob("*.txt"))},
    )


def validate_card(card):
    if not isinstance(card, dict) or not all(
        k in card
        for k in (
            "id",
            "dataset",
            "recipe",
            "source",
            "dictionary",
            "weights",
            "seed",
            "initial",
            "mode",
            "split",
        )
    ):
        raise ValueError("模型卡缺少版本信息")
    if stable({k: v for k, v in card.items() if k != "id"}) != card["id"]:
        raise ValueError("模型卡校验失败")
    if set(card["weights"]) != {"det", "rec"} or not card["source"].get("commit"):
        raise ValueError("检测、识别和代码必须成对出现")
    return card


def read_card(model_id, home=HOME):
    if len(model_id) != 64 or any(ch not in "0123456789abcdef" for ch in model_id):
        raise ValueError("模型 ID 无效")
    card = validate_card(
        json.loads((home / "registry/models" / model_id / "card.json").read_text())
    )
    if card["id"] != model_id:
        raise ValueError("模型引用不匹配")
    for name, r in card["weights"].items():
        path = home / r["path"]
        if (
            not path.resolve().is_relative_to((home / "runs").resolve())
            or not path.is_file()
            or sha(path) != r["sha256"]
        ):
            raise ValueError(f"{name} 权重摘要不一致")
    if (
        sha(home / "registry/code" / card["source"]["commit"] / "code.zip")
        != card["source"]["sha256"]
    ):
        raise ValueError("源码摘要不一致")
    if sha(home / "registry/models" / model_id / "dict.txt") != card["dictionary"]:
        raise ValueError("字典摘要变化")
    return card


@contextmanager
def gpu_window(binding, home=HOME, *, foreground=False):
    # M4 has an explicit overnight authorization. Preserve M3's independent, dated audit.
    path = home / "audit" / ("m4-training-window.json" if foreground else "training-window.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with (home / "audit/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        now = datetime.now(SHANGHAI)
        if not foreground and path.exists():
            last = json.loads(path.read_text())
            prior = TrainingWindow.from_dict(last["window"])
        else:
            prior = None
        # Same day retries and successive jobs share the original time limit.
        if foreground:
            w = ForegroundWindow.open(now, time.monotonic(), boot_id())
        elif prior and prior.started.date() == now.date():
            w = prior
        else:
            w = TrainingWindow.open(now, 6, time.monotonic(), boot_id())
        if remaining(w) < 16 * 60:
            raise TimeoutError("不足 15 分钟预留时间，训练未启动")
        stamp = dict(window=w.as_dict(), owner_pid=os.getpid(), binding=binding, state="active")
        atomic_json(path, stamp)
        try:
            yield w
            stamp["state"] = "closed"
        except BaseException:
            stamp["state"] = "paused"
            raise
        finally:
            stamp.update(ended=datetime.now(SHANGHAI).isoformat())
            atomic_json(path, stamp)
            atomic_json(
                home / "audit/windows" / f"{w.uid}-{binding[:14]}-{os.getpid()}.json", stamp
            )


def run_component(name, root, snapshot, settings, window, code, home=HOME, *, segment_planner=None):
    folder = root / name
    folder.mkdir(exist_ok=True)
    cfg = dict(
        settings[name],
        steps=settings[name][
            ("baseline" if settings["mode"] == "evolution" else settings["mode"]) + "_steps"
        ],
        seed=settings["seed"],
        ids=snapshot["ids"],
        interval=settings["checkpoint_interval"],
        folder=str(folder),
        binding=settings["binding"],
    )
    done = folder / "done.json"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "NVIDIA_VISIBLE_DEVICES": "0",
        "NUTRI_TRAIN_UID": window.uid,
        "NUTRI_FOREGROUND_TRAIN": "1" if window.mode == "foreground" else "0",
        "PYTHONPATH": str(code),
        "PYTHONHASHSEED": str(cfg["seed"]),
        "FLAGS_cudnn_deterministic": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "YOLO_OFFLINE": "true",
    }
    cmd = [
        home / "env" / name / "bin/python",
        "-u",
        "-m",
        "nutri.train.worker",
        str(folder / "job.json"),
    ]
    # R0 was archived before the foreground lease existed. Only the isolated
    # reproduction uses this launcher. M3, M4 and online jobs keep their own paths.
    if window.mode=="foreground" and settings["mode"]=="baseline":
        env.update(NUTRI_HOME=str(home),PYTHONNOUSERSITE="1",YOLO_CONFIG_DIR=str(home/"cache/yolo"))
        cmd[2:4]=[str(ROOT/"scripts/m6_supervisor.py")]
    # A planned process restart exercises the real resume path for both models.
    while not done.exists():
        _, start = load_pointer(folder, settings["binding"])
        until = cfg["steps"]
        if settings["mode"] == "warm" and start == 0:
            until = min(50, until)
        if segment_planner is not None:
            until = segment_planner(start, until, remaining(window), cfg["interval"])
        if remaining(window) < 900 + (until - start) * 1.5 + 40:
            raise TimeoutError("窗口余量不足，已保留最近检查点")
        spec = dict(
            framework=name,
            snapshot=snapshot["version"],
            recipe=dict(cfg, until=until),
            window=window.uid,
        )
        atomic_json(folder / "job.json", spec)
        log = folder / f"train-{start:04d}.log"
        print(name, "step", start, "→", until, flush=True)
        previous = Path.cwd()
        try:
            os.chdir(code)
            _, out = run(cmd, log, env, timeout=max(60, remaining(window) - 30), window=window)
        finally:
            os.chdir(previous)
        _, step = load_pointer(folder, settings["binding"])
        if step != until or (step == cfg["steps"] and not done.exists()):
            raise ValueError("训练段没有形成完整回执")
        print(out[-320:], flush=True)
    report = json.loads(done.read_text())
    weights = folder / report["weights"]
    if (
        report["binding"] != settings["binding"]
        or report["steps"] != cfg["steps"]
        or report["weight_sha256"] != sha(weights)
        or report["changed_parameters"] <= 0
        or report["device"] != "gpu:0"
        or report["profile_steps"] < 50
    ):
        raise ValueError("模型回执、权重或步数不符")
    return dict(
        path=str(weights.relative_to(home)),
        sha256=sha(weights),
        bytes=weights.stat().st_size,
        trace_sha256=sha(folder / "curve.json"),
        profile=report,
    )


def freeze_recipe(home, config, trial):
    if (
        trial.get("scope") != "validation"
        or trial.get("mode") != "warm"
        or trial.get("images") != 30
        or "gate" not in config
        or config.get("seeds") != [17, 43, 89]
        or config.get("validation", {}).get("version", trial["version"]) != trial["version"]
    ):
        raise ValueError("必须在正式基线前用固定验证集完成预实验")
    data = dict(
        config=config,
        trial_model=trial["model"],
        validation_version=trial["version"],
        recipe_sha256=stable(config),
    )
    store_bytes(
        home / "audit/m3/frozen-recipe.json",
        json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2).encode(),
    )
    return data


def confirmed_receipt(obj, dataset, mode, seeds, home):
    if (
        obj.get("dataset") != dataset
        or obj.get("mode") != mode
        or set(obj.get("models", {})) != {str(s) for s in seeds}
    ):
        raise ValueError("训练回执与数据或种子不匹配")
    for seed, model_id in obj["models"].items():
        card = read_card(model_id, home)
        if card["mode"] != mode or card["dataset"] != dataset or str(card["seed"]) != seed:
            raise ValueError("模型卡引用不符")
    return obj


def train_pair(snapshot, recipe, home=HOME, *, source=None, config=None):
    if snapshot != training_data(home, recipe["mode"]):
        raise ValueError("训练快照变更")
    conf = config or yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    if recipe["mode"] == "baseline":
        trial = json.loads((home / "audit/m3/warm-validation.json").read_text())["models"][0]
        freeze_recipe(home, conf, trial)
    seed = recipe["seed"]
    if seed not in conf["seeds"] or (recipe["mode"] == "warm" and seed != conf["warm_seed"]):
        raise ValueError("种子无效")
    for entry in INDEX["models"][:2]:
        if not validate(home / entry["path"], entry):
            raise ValueError("预训练权重不匹配")
    dictionary = home / "vendor" / OCR_DIR / "ppocr/utils/dict/ppocrv5_dict.txt"
    if sha(dictionary) != INDEX["paddle_files"]["ppocr/utils/dict/ppocrv5_dict.txt"]:
        raise ValueError("字典变动")
    source = source or archive_source(home)
    code = home / "registry/code" / source["commit"] / "tree"
    args = {**conf, "mode": recipe["mode"], "seed": seed}
    identity = dict(
        dataset=snapshot["version"],
        recipe=args,
        source=source,
        dictionary=sha(dictionary),
        initial=[r["sha256"] for r in INDEX["models"][:2]],
        mode=recipe["mode"],
        seed=seed,
        split=active_split(home),
    )
    binding = stable(identity)
    root = home / "runs/m3" / binding
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "spec.json", identity)
    weights = {}
    with gpu_window(binding, home) as window:
        for kind in ["det", "rec"]:
            weights[kind] = run_component(
                kind, root, snapshot, dict(args, binding=binding), window, code, home
            )
    card = dict(**identity, binding=binding, weights=weights)
    model_id = stable(card)
    dest = home / "registry/models" / model_id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "dict.txt").write_bytes(dictionary.read_bytes())
    atomic_json(dest / "card.json", dict(card, id=model_id))
    return read_card(model_id, home)


def main(mode):
    os.umask(0o077)
    snapshot = training_data(HOME, mode)
    conf = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    target = HOME / "audit/m3" / (mode + "-models.json")
    seeds = conf["seeds"] if mode == "baseline" else [conf["warm_seed"]]
    if target.is_file():
        confirmed_receipt(json.loads(target.read_text()), snapshot["version"], mode, seeds, HOME)
        print("已核对相同版本的模型，未重复训练", mode)
        return
    # All three seeds execute one immutable source tree even while the UI is developed.
    source = archive_source(HOME)
    models = {}
    for seed in seeds:
        result = train_pair(snapshot, dict(mode=mode, seed=seed), source=source, config=conf)
        models[str(seed)] = result["id"]
        print(mode, seed, result["id"], flush=True)
    receipt = dict(mode=mode, dataset=snapshot["version"], models=models)
    if target.exists() and json.loads(target.read_text()) != receipt:
        raise ValueError("已有不同模型版本，须另立配方，禁止覆盖")
    atomic_json(target, receipt)


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
