"""Build a side branch from approved records. Synthetic rehearsals can never be installed."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

from nutri.data.freeze import sample_from
from nutri.data.intake import media_path, safe_id, store_bytes
from nutri.data.snapshot import Reviewed, _write, verify_snapshot
from nutri.experiment.derivatives import verify_derivatives
from nutri.experiment.rounds import freeze_json, read
from nutri.experiment.train import verify_code
from nutri.fields.types import Sample
from nutri.handoff.workflow import regions_for
from nutri.release.gate import admit
from nutri.release.registry import native_row
from nutri.studio.client import annotation_hash, digest
from nutri.studio.codec import decode
from nutri.studio.reference import now, truth
from nutri.train.pair import read_card
from scripts.assets import ROOT, sha


def verified_additions(pairs, *, isolated):
    expected = "synthetic_fixture" if isolated else "live_unverified"
    source = "synthetic-only" if isolated else "live-reviewed"
    actor = "fixture-review" if isolated else "01"
    out = []
    for p, label in pairs:
        u = safe_id(p["uid"])
        if (
            p["review_id"] != digest({k: v for k, v in p.items() if k != "review_id"})
            or p["source"] != expected
            or p["actor"] != actor
            or p["revision"] != p["approval"] + 1
            or p["result_sha"] != annotation_hash(dict(id=p["annotation"], result=label))
        ):
            raise ValueError("复核来源或任务摘要不符")
        sample = Sample(
            u,
            p["product"],
            source,
            str(p["revision"]),
            "local",
            "zh",
            "package",
            "local",
            p["original_digest"],
            u,
            p["width"],
            p["height"],
            "feedback",
        )
        regs = tuple(
            sorted(decode(u, label, sample.width, sample.height), key=lambda x: x.region_id)
        )
        truth(sample, regs)
        proof = dict(
            decision="approved",
            operator="synthetic-generator" if isolated else "feedback",
            reviewer=actor,
            review_id=p["review_id"],
            task_id=p["task"],
            annotation_id=p["annotation"],
            revision=p["revision"],
            image_id=u,
            usage="feedback",
            regions_sha256=digest([asdict(r) for r in regs]),
            snapshot_sha256=p["snapshot"],
            result_sha=p["result_sha"],
        )
        out.append(Reviewed(sample, regs, proof))
    if not out or len({r.sample.product_group for r in out}) != len(out):
        raise ValueError("反馈商品空缺或重复")
    return out


def check_union(old, added, isolated):
    if (
        not old
        or not added
        or any(
            r.sample.usage not in {"cold", "pool", "feedback"}
            or r.sample.source_id == "synthetic-only"
            for r in old
        )
        or any(
            r.sample.usage != "feedback"
            or r.sample.source_id != ("synthetic-only" if isolated else "live-reviewed")
            for r in added
        )
    ):
        raise ValueError("非训练父集或新增样本来源混淆")
    rows = old + added
    if any(not r.approval or r.approval.get("decision") != "approved" for r in rows):
        raise ValueError("存在未获核准的记录")
    for k in ("image_id", "product_group", "sha256", "sanitized_sha256"):
        if len({getattr(r.sample, k) for r in rows}) != len(rows):
            raise ValueError("父子版本存在重复商品或图片")
    return sorted(r.sample.image_id for r in rows)


def isolated_project(work, home, source):
    """Link only runtime dependencies and the common GPU mutex. Copy the immutable worker archive."""
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    if work.is_symlink():
        raise ValueError("私有作业目录不能是链接")
    (work / "audit").mkdir(exist_ok=True)
    for rel in ("env", "weights", "vendor", "audit/gpu.lock"):
        dest = work / rel
        if not dest.is_symlink():
            dest.symlink_to(home / rel, target_is_directory=rel != "audit/gpu.lock")
        if dest.resolve() != (home / rel).resolve():
            raise ValueError("工作环境链接错误")
    verify_code(source, home)
    path = Path("registry/code") / source["commit"]
    store_bytes(work / path / "code.zip", (home / path / "code.zip").read_bytes())
    if not (work / path / "tree").exists():
        with (
            tempfile.TemporaryDirectory(dir=work / path) as tmp,
            zipfile.ZipFile(work / path / "code.zip") as z,
        ):
            if any(Path(k).is_absolute() or ".." in Path(k).parts for k in z.namelist()):
                raise ValueError("源码归档存在越界路径")
            z.extractall(tmp)
            Path(tmp).rename(work / path / "tree")
    verify_code(source, work)
    if any((work / k).exists() for k in ("evaluation", "data/test", "m2/private/frozen/test")):
        raise ValueError("增量工作目录不可包含测试集")


def child_snapshot(it, job, parent, work, home):
    """The service uses one canonical set of regions to generate the YOLO and CTC views."""
    location = home / "data/versions" / parent["dataset"]
    if location.is_symlink() or any(f.is_symlink() for f in location.rglob("*")):
        raise ValueError("父训练材料不能链接到其他分区")
    manifest = verify_snapshot(location)
    if (
        manifest["scope"] != "training"
        or manifest["training_eligible"] is not True
        or manifest["version"] != parent["dataset"]
    ):
        raise ValueError("父模型训练快照不符")
    previous = []
    for line in (location / "annotations.jsonl").read_text().splitlines():
        item = json.loads(line)
        s = sample_from(item["sample"])
        uid = safe_id(s.image_id)
        regs = tuple(regions_for(uid, item["regions"]))
        a = item["approval"]
        if (
            a["regions_sha256"] != digest([asdict(r) for r in regs])
            or a["image_id"] != uid
            or a["operator"] == a["reviewer"]
            or a["usage"] != s.usage
        ):
            raise ValueError("父训练记录的签名不一致")
        previous.append(Reviewed(s, regs, a))
    if [r.sample.image_id for r in previous] != manifest["ids"]:
        raise ValueError("父训练商品清单不符")
    # Reopen only real feedback inherited from earlier live iterations. Original
    # experiment labels stay frozen. The old version always retains its own files.
    retained = []
    inherited = []
    revised = []
    removed = []
    for prior in previous:
        if prior.sample.usage != "feedback":
            retained.append(prior)
            continue
        if prior.sample.source_id != "live-reviewed":
            raise ValueError("不能从合成训练集继承样本")
        uid = prior.sample.image_id
        current, label = it.inherited_review(uid, prior.sample.product_group)
        inherited.append(current)
        if current["revision"] < prior.approval["revision"]:
            raise ValueError("继承修订号早于父版本")
        if label is None:
            removed.append(uid)
            continue
        (approved,) = verified_additions([(current, label)], isolated=False)
        if current["revision"] == prior.approval["revision"]:
            if approved.approval != prior.approval:
                raise ValueError("同版本继承标注发生变化")
        else:
            revised.append(uid)
        retained.append(approved)
    pairs = it.confirm(job["id"], with_results=True)
    added = verified_additions(pairs, isolated=it.isolated)
    expected = check_union(retained, added, it.isolated)
    if sorted(r.approval["review_id"] for r in added) != job["reviews"]:
        raise ValueError("新增集合与排队任务不一致")
    for r in retained:
        store_bytes(
            media_path(work, r.sample),
            (location / "images" / (r.sample.image_id + ".png")).read_bytes(),
        )
    for r in added:
        store_bytes(media_path(work, r.sample), it.queue.image_path(r.sample.image_id).read_bytes())
    combined = retained + added
    snap = _write(parent["dataset"], combined, home=work, training=True)
    check = verify_snapshot(snap.root)
    if check["ids"] != expected or check["parent"] != parent["dataset"]:
        raise ValueError("子快照预算不一致")
    assets = verify_derivatives(snap.root, check, {r.sample.image_id: r for r in combined}, {})
    for key in manifest["files"]:
        # Only removed images and the explicitly re-reviewed labels/crops can differ.
        name = Path(key).stem.split("--", 1)[0]
        if name in removed or (name in revised and not key.startswith("images/")):
            continue
        if (
            key.startswith(("ocr/crops/", "images/", "labels/"))
            and check["files"].get(key) != manifest["files"][key]
        ):
            raise ValueError("增量收录改写了历史图像或标签")
    budget = dict(
        parent=manifest["version"],
        dataset=check["version"],
        assets=assets,
        prior_images=len(previous),
        images=len(expected),
        added_images=len(added),
        added_ids=sorted(r.sample.image_id for r in added),
        reviews=job["reviews"],
        approval_signatures=[r.approval["result_sha"] for r in added],
        isolated=it.isolated,
    )
    if inherited:
        budget.update(inherited=inherited, removed_ids=removed, revised_ids=revised)
    return check, budget


def validation_only(work, home, split):
    """Bring in the validation partition only once training has completed. Copy membership hashes only for the other partitions."""
    allow = [
        Path("audit/m2/milestone.json"),
        Path("audit/m2/reference-receipt.json"),
        Path("m2/private/frozen/manifest.json"),
    ]
    allow.extend(p.relative_to(home) for p in (home / "m2/private/frozen/parts").glob("*.json"))
    allow.extend(
        p.relative_to(home) for p in (home / "data/validation" / split).rglob("*") if p.is_file()
    )
    for rel in allow:
        if (home / rel).is_symlink() or not (home / rel).resolve().is_relative_to(home.resolve()):
            raise ValueError("验证引用越界")
        store_bytes(work / rel, (home / rel).read_bytes())


def execute(work, phase):
    """A separate supervised process sets NUTRI_HOME without changing the web server's environment."""
    log = work / (phase + ".log")
    env = dict(
        os.environ,
        NUTRI_HOME=str(work),
        NUTRI_JOB_PARENT=str(os.getpid()),
        PYTHONPATH=str(ROOT),
        YOLO_CONFIG_DIR=str(work / "cache/yolo"),
        CUDA_VISIBLE_DEVICES="",
        NVIDIA_VISIBLE_DEVICES="void",
    )
    with log.open("a") as stream:
        proc = subprocess.run(
            [work / "env/web/bin/python", "-u", "-m", "scripts.m5_worker", phase],
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError("迭代执行失败，请检查本机作业记录 " + phase + "。")


def materialize_candidate(work, home, card):
    """Publish content-addressed files for a verified, non-synthetic candidate, without moving the live pointer."""
    if card["mode"] != "iteration" or card["isolated"]:
        raise ValueError("合成自检不发布")
    if (
        sha(home / "registry/code" / card["source"]["commit"] / "code.zip")
        != card["source"]["sha256"]
    ):
        raise ValueError("候选训练程序没有存档")
    for rel in [
        Path("registry/models") / card["id"],
        Path("data/versions") / card["dataset"],
        Path("runs/m3") / card["binding"],
    ]:
        for p in (work / rel).rglob("*"):
            if p.is_file():
                store_bytes(home / p.relative_to(work), p.read_bytes())
    read_card(card["id"], home)


def evolve(it, job):
    registry = it.model.registry
    home = registry.home
    active = it.model.state()
    if active["id"] != job["deployment"] or active["model"] != job["parent"]:
        raise ValueError("排队后部署发生变化，请重新选择当前父版本")
    device = registry.get(job["parent"])
    parent_row = registry.get(device.get("parent") or device["id"])
    parent = read_card(parent_row["id"], home)
    source = read(home / "m4/private" / parent["split"] / "runtime.json")["source"]
    work = it.root / "runs" / safe_id(job["id"])
    isolated_project(work, home, source)
    check, budget = child_snapshot(it, job, parent, work, home)
    refresh = read(home / "audit/m3/frozen-recipe.json")
    cfg = refresh["config"]
    if digest(cfg) != refresh["recipe_sha256"] or any(
        parent["recipe"].get(k) != v for k, v in cfg.items()
    ):
        raise ValueError("增量训练必须沿用冻结配置")
    # Reinitialize both stages from their official weights for a cumulative-data update.
    recipe = dict(cfg, mode="evolution", seed=parent["seed"])
    identity = dict(
        dataset=check["version"],
        seed=parent["seed"],
        split=parent["split"],
        mode="iteration",
        source=source,
        recipe=recipe,
        initial=parent["initial"],
        dictionary=parent["dictionary"],
        parent_model=parent["id"],
        parent_dataset=parent["dataset"],
        review_digest=job["receipt"],
        isolated=it.isolated,
        job=job["id"],
        round=parent.get("round", 0),
        strategy="live",
    )
    if budget.get("inherited"):
        identity["inherited_digest"] = digest(budget["inherited"])
    freeze_json(work / "contract.json", dict(identity=identity, budget=budget))
    # Never keep the serving GPU holder open while the training job needs it.
    it.model.idle(0)
    it.transition(job["id"], "training", dataset=check["version"], budget=budget)
    it.confirm(job["id"])
    if not (work / "trained.json").exists():
        execute(work, "train")
    c = read_card(read(work / "trained.json")["model"], work)
    if (
        c["dataset"] != check["version"]
        or c["binding"] != digest(identity)
        or c["review_digest"] != job["receipt"]
        or c["parent_model"] != parent["id"]
    ):
        raise ValueError("训练与任务绑定不一致")
    it.confirm(job["id"])
    it.transition(job["id"], "validating", trained=c["id"], gpu_started=True)
    validation_only(work, home, parent["split"])
    if not (work / "validated.json").exists():
        execute(work, "validate")
    location = work / "runs/m3" / c["binding"] / "validation"
    record = read(location / "metrics.json")
    if (
        record["model"] != c["id"]
        or record["dataset"] != c["dataset"]
        or record["scope"] != "validation"
        or record["version"] != parent_row["version"]
        or record["device"] != "gpu:0"
        or record["images"] != 30
        or sha(location / "predictions.json") != record["outputs_sha256"]
        or read(work / "validated.json")["metrics"] != sha(location / "metrics.json")
    ):
        raise ValueError("验证结果不完整")
    profile = native_row(c, record)
    gate = admit(profile, parent_row, registry.limits)
    # New parsing paths must satisfy their own validation rule as well as the
    # established model-only gate. They cannot relax an earlier rejection.
    extra = {}
    if getattr(it,"assess_candidate",None):
        gate, extra = it.assess_candidate(gate,parent_row,record,location)
    if active["device"] != "gpu":
        if device["field_f1"] >= profile["field_f1"] or device["serious"] < profile["serious"]:
            gate["reasons"].append("相对服务中的 CPU 版本未获得有效提升")
            gate["passed"] = False
    if gate["passed"] and not it.isolated:
        it.confirm(job["id"])
        materialize_candidate(work, home, c)
    result = it.finish(
        job["id"],
        dict(
            model=c["id"],
            dataset=c["dataset"],
            parent_model=parent["id"],
            metrics=profile,
            gate=gate,
            validation=record["version"],
            timestamp=now(),
            **extra,
        ),
    )
    if gate["passed"] and not it.isolated:
        registry.add_candidate(c["id"], parent["id"], job["id"])
        if (
            job["auto_publish"]
            and it.options()["auto_publish"]
            and it.model.deployment_id == active["id"]
        ):
            it.model.promote(c["id"], active["id"])
            it.reconcile_publications()
            result = it.get(job["id"])
    return result
