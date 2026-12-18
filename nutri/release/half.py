"""Supplementary storage-only optimization. Keep FP32 activation math in the graph.

Run after the preplanned native/FP32/INT8 study, without rewriting any original trial.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from nutri.experiment.rounds import freeze_json, read
from nutri.release.gate import admit
from nutri.release.optimize import load_variant
from nutri.release.registry import folder_for
from nutri.studio.client import digest
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha


def pack(raw, dest):
    if dest.exists() or raw.resolve() == dest.resolve():
        raise ValueError("不可覆盖已导出的模型")
    m = onnx.load(str(raw))
    # Small constants (geometry, norms, thresholds) and all activation tensors remain FP32.
    eligible = {
        node.input[1]
        for node in m.graph.node
        if node.op_type in {"Conv", "MatMul", "Gemm"} and len(node.input) > 1
    }
    casts = []
    params = 0
    for i, init in enumerate(m.graph.initializer):
        if init.name not in eligible or init.data_type != TensorProto.FLOAT:
            continue
        w = numpy_helper.to_array(init)
        if w.size < 128 or not np.isfinite(w).all() or np.abs(w).max() > 65504:
            continue
        original = init.name
        new = "nutriloop_half_" + str(i)
        init.CopyFrom(numpy_helper.from_array(w.astype(np.float16), name=new))
        casts.append(
            helper.make_node(
                "Cast", [new], [original], to=TensorProto.FLOAT, name="restore_float_" + str(i)
            )
        )
        params += w.size
    if not params:
        raise ValueError("没有可以压缩的权重")
    nodes = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save_model(m, str(dest), save_as_external_data=False)
    return dict(
        packed_params=int(params),
        packed_tensors=len(casts),
        compute_dtype="float32",
        storage="float16",
        bytes=dest.stat().st_size,
    )


def convert(home=HOME):
    p = read(home / "audit/m5/selection.json")["parent"]
    info = read(home / "audit/m5/conversion.json")["fp32"]
    src = load_variant(info["id"], home)
    if src["parent"] != p or src["mode"] != "fp32":
        raise ValueError("FP32 父版本不符")
    pointer = home / "m5/variants/w16.json"
    if pointer.exists():
        artifact = load_variant(read(pointer)["id"], home)
        if artifact["exported_from"] != src["id"] or artifact["mode"] != "w16":
            raise ValueError("权重存储变体已变更")
        return artifact
    with tempfile.TemporaryDirectory(dir=home / "m5") as tmp:
        out = Path(tmp) / "w16"
        out.mkdir()
        root = folder_for(src["id"], home)
        checks = {}
        files = {}
        for k in ("det", "rec", "dictionary"):
            name = src["files"][k]["path"]
            if k == "dictionary":
                shutil.copyfile(root / name, out / name)
            else:
                checks[k] = pack(root / name, out / name)
            files[k] = dict(path=name, sha256=sha(out / name), bytes=(out / name).stat().st_size)
        body = {
            k: src[k]
            for k in ("parent", "dataset", "dictionary", "split", "config", "initial", "converter")
        }
        body.update(
            mode="w16",
            exported_from=src["id"],
            calibration=[],
            calibration_scope=None,
            operation="supplementary FP16 weights with FP32 compute",
            files=files,
            checks=checks,
            bytes=files["det"]["bytes"] + files["rec"]["bytes"],
            code={"nutri/release/half.py": sha(ROOT / "nutri/release/half.py")},
        )
        v = dict(**body, id=digest(body))
        target = folder_for(v["id"], home)
        atomic_json(out / "variant.json", v)
        if not target.exists():
            out.rename(target)
        artifact = load_variant(v["id"], home)
        freeze_json(pointer, dict(id=v["id"], parent=p))
        return artifact


def supplement(primary, home=HOME):
    from nutri.experiment.evaluate import evaluate_rows, validation_reference
    from scripts.m4_replay import field_digest
    from scripts.m5_bench import TIMINGS, summarize, summary, timing_code

    v = load_variant(read(home / "m5/variants/w16.json")["id"], home)
    baseline = primary["models"]["native"]
    if (
        v["mode"] != "w16"
        or v["parent"] != baseline["id"]
        or v["exported_from"] != primary["models"]["fp32"]["id"]
    ):
        raise ValueError("补测变体父版本错误")
    images, refs, version = validation_reference(home)
    runs = []
    inputs = []
    for i, way in enumerate(("forward", "reverse")):
        path = home / "m5/benchmark/w16" / way
        r = read(path / "receipt.json")
        data = read(path / "predictions.json")
        scores = evaluate_rows(data, refs)
        scores.pop("latency")
        if (
            r["model"] != v["id"]
            or r["code"] != timing_code()
            or r["version"] != version
            or r["mode"] != "w16"
            or r["order"] != sorted(images, reverse=bool(i))
            or r["cores"] != primary["cores"]
            or r["outputs"] != sha(path / "predictions.json")
            or r["field_signature"] != field_digest(data)
            or scores != r["scores"]
            or any(row["model"] != v["id"] or row["device"] != "cpu" for row in data.values())
            or r["times"] != [{k: data[u][k] for k in TIMINGS} for u in r["order"]]
        ):
            raise ValueError("补测结果重算不符")
        runs.append(r)
        inputs.append(
            dict(
                mode="w16",
                direction=way,
                receipt=sha(path / "receipt.json"),
                outputs=r["outputs"],
                load_ms=r["load_ms"],
                field_signature=r["field_signature"],
                **summary([t["elapsed_ms"] for t in r["times"]]),
            )
        )
    if runs[0]["field_signature"] != runs[1]["field_signature"]:
        raise ValueError("补测两次的逐图字段不同")
    weights = {k: v["files"][k]["sha256"] for k in ("det", "rec")}
    row = {
        **baseline,
        **summarize(runs),
        "mode": "w16",
        "id": v["id"],
        "parent": v["parent"],
        "bytes": v["bytes"],
        "weights": weights,
    }
    ruling = admit(row, baseline, read(home / "audit/m5/selection.json")["limits"])
    return dict(
        supplementary=True,
        primary=primary["signature"],
        profile=row,
        decision=ruling,
        trials=inputs,
        variant=v,
    )


def run(home=HOME):
    from scripts.m5_bench import trial

    primary = read(home / "audit/m5/benchmark.json")
    os.sched_setaffinity(0, primary["cores"])
    cv2.setNumThreads(4)
    with (home / "audit/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        variant = convert(home)
        print("W16", variant["bytes"], variant["checks"], flush=True)
        for reverse in (False, True):
            trial("w16", variant["id"], variant["parent"], reverse, home)
    result = supplement(primary, home)
    freeze_json(home / "audit/m5/supplement.json", result)
    print(result["decision"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    run()
