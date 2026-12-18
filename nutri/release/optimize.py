"""Offline conversion and static, parent-only calibration. No validation/test data reader here."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from nutri.data.intake import safe_id
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import freeze_json, read
from nutri.release.registry import folder_for, native_catalog, verify_files
from nutri.studio.client import digest
from nutri.train.pair import read_card
from nutri.train.preprocess import detector_view, rec_view
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha

FP32 = "fp32"
INT8 = "int8"
QUANT_OPS = ["Conv", "Gemm", "MatMul"]


def check_calibration(manifest, expected, ids):
    if (
        not isinstance(ids, (list, tuple))
        or not ids
        or not all(isinstance(u, str) for u in ids)
        or len(ids) != len(set(ids))
        or manifest.get("scope") != "training"
        or manifest.get("training_eligible") is not True
        or manifest.get("version") != expected
        or not set(ids) <= set(manifest.get("ids", []))
    ):
        raise ValueError("校准项必须只来自父模型的训练快照，且无重复")
    for uid in ids:
        safe_id(uid)
    return sorted(ids)


def calibration_inputs(root, manifest, ids, kind, cfg):
    """Actual training pixels only. Each product contributes full + table view, or four text cells."""
    for uid in ids:
        if kind == "det":
            pic = cv2.imread(str(root / "images" / (uid + ".png")))
            h, w = pic.shape[:2]
            labels = np.loadtxt(root / "labels" / (uid + ".txt"), ndmin=2)
            # Only use the training table for a second view, never any validation answer.
            [[x, y, bw, bh]] = labels[labels[:, 0] == 0, 1:]
            r = 0.5 + cfg["roi_margin"]
            table = pic[
                max(0, int((y - r * bh) * h)) : min(h, int((y + r * bh) * h) + 1),
                max(0, int((x - r * bw) * w)) : min(w, int((x + r * bw) * w) + 1),
            ]
            for im in (pic, table):
                arr, _ = detector_view(im, cfg["size"])
                yield (
                    np.ascontiguousarray(arr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
                    / 255
                )
        else:
            files = [path for path in manifest["files"] if path.startswith(f"ocr/crops/{uid}--")]
            for prefix in ("basis", "n", "a", "p"):
                pool = [p for p in files if Path(p).name.split("--")[1].startswith(prefix)]
                if not pool:
                    raise ValueError("训练校准图块类别不全")
                key = min(pool, key=lambda p: digest(["calib-crop-17", p]))
                yield rec_view(cv2.imread(str(root / key)))[None]


def quantize(model, output, inputs, count, workspace, kind):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    graph = workspace / (kind + "-prepared.onnx")
    quant_pre_process(
        input_model=str(model), output_model_path=str(graph), skip_symbolic_shape=True
    )
    info = onnx.load(str(graph))
    name = info.graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.count = 0
            self.source = iter(inputs)

        def get_next(self):
            x = next(self.source, None)
            if x is None:
                return None
            self.count += 1
            return {name: x}

    reader = Reader()
    # Signed per-channel QDQ on supported weight-bearing operators. Keep normalization
    # and the OCR softmax in floating point, and do not quantize the dynamic QK product.
    quantize_static(
        str(graph),
        str(output),
        reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=QUANT_OPS,
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        calibration_providers=["CPUExecutionProvider"],
        extra_options={"MatMulConstBOnly": True, "WeightSymmetric": True},
    )
    if reader.count != count:
        raise ValueError("校准样本数不符")
    onnx.checker.check_model(str(output))
    g = onnx.load(str(output))
    ops = Counter(node.op_type for node in g.graph.node)
    size = sum(
        int(np.prod(i.dims)) for i in g.graph.initializer if i.data_type == onnx.TensorProto.INT8
    )
    if not ops["QuantizeLinear"] or not ops["DequantizeLinear"] or size < 10000:
        raise ValueError("未生成实际的 INT8 权重")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    runtime = ort.InferenceSession(
        str(output), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    sample = np.zeros([1, 3, 960, 960] if kind == "det" else [1, 3, 48, 320], np.float32)
    (result,) = runtime.run(None, {runtime.get_inputs()[0].name: sample})
    if not np.isfinite(result).all():
        raise ValueError("量化后出现非数值")
    return dict(
        calibration_inputs=reader.count,
        shape=list(result.shape),
        int8_values=size,
        quantize_nodes=ops["QuantizeLinear"],
        dequantize_nodes=ops["DequantizeLinear"],
    )


def load_variant(key, home=HOME):
    folder = folder_for(key, home)
    location = folder / "variant.json"
    if folder.is_symlink() or location.is_symlink() or not location.is_file():
        raise ValueError("找不到已登记的变体")
    v = read(location)
    body = {k: val for k, val in v.items() if k != "id"}
    if digest(body) != key or v["id"] != key or v["mode"] not in {"fp32", "int8", "w16"}:
        raise ValueError("变体身份不符")
    src = read_card(v["parent"], home)
    if (
        v["dataset"] != src["dataset"]
        or v["dictionary"] != src["dictionary"]
        or v["split"] != src["split"]
        or v["config"] != digest(src["recipe"])
        or v["initial"] != {k: item["sha256"] for k, item in src["weights"].items()}
    ):
        raise ValueError("变体与原始模型不匹配")
    verify_files(folder, v["files"], src["dictionary"])
    return v


def export_variant(parent, mode, calibration_ids, home=HOME):
    if mode not in {FP32, INT8} or not isinstance(calibration_ids, (list, tuple)):
        raise ValueError("仅支持固定 ONNX 变体")
    selected = read(home / "audit/m5/selection.json")
    if parent != selected["parent"] or native_catalog(home) != selected:
        raise ValueError("父版本未经验证选定")
    c = read_card(parent, home)
    dataset = home / "data/versions" / c["dataset"]
    if dataset.is_symlink() or any(f.is_symlink() for f in dataset.rglob("*")):
        raise ValueError("校准数据不得链接其他分区")
    manifest = verify_snapshot(dataset)
    if mode == INT8:
        ids = check_calibration(manifest, c["dataset"], calibration_ids)
    else:
        if calibration_ids:
            raise ValueError("FP32 导出无需校准")
        ids = []
    link = home / "m5" / "variants" / (mode + ".json")
    if link.is_file():
        existing = load_variant(read(link)["id"], home)
        if existing["parent"] != parent or existing["calibration"] != ids:
            raise ValueError("已有不同导出，不能覆盖")
        return existing
    source = (
        load_variant(read(home / "m5/variants/fp32.json")["id"], home) if mode == INT8 else None
    )
    if source and (source["mode"] != FP32 or source["parent"] != parent):
        raise ValueError("量化源错误")
    base = home / "m5"
    base.mkdir(parents=True, exist_ok=True)
    logs = base / "logs"
    logs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as temp:
        tmp = Path(temp)
        out = tmp / "release"
        out.mkdir()
        checks = {}
        for kind in ("det", "rec"):
            print("export", mode, kind, flush=True)
            target = out / f"{kind}.onnx"
            if mode == FP32:
                log = logs / ("export-" + kind + ".log")
                with log.open("w") as stream:
                    job = subprocess.run(
                        [
                            home / "env" / kind / "bin/python",
                            "-m",
                            "scripts.export_graph",
                            kind,
                            parent,
                            str(out),
                        ],
                        cwd=ROOT,
                        env=dict(
                            os.environ,
                            NUTRI_HOME=str(home),
                            MKL_NUM_THREADS="4",
                            OMP_NUM_THREADS="4",
                            CUDA_VISIBLE_DEVICES="",
                        ),
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        timeout=420,
                    )
                if job.returncode:
                    raise RuntimeError(log.read_text(errors="replace")[-1500:])
                checks[kind] = read(target.with_suffix(".json"))
                target.with_suffix(".json").unlink()
            else:
                fp = folder_for(source["id"], home) / source["files"][kind]["path"]
                cfg = dict(c["recipe"]["predict"], size=c["recipe"]["det"]["size"])
                inputs = calibration_inputs(dataset, manifest, ids, kind, cfg)
                checks[kind] = quantize(
                    fp, target, inputs, len(ids) * (2 if kind == "det" else 4), tmp, kind
                )
            print(kind, checks[kind], flush=True)
        shutil.copyfile(home / "registry/models" / parent / "dict.txt", out / "dict.txt")
        files = {}
        for name, file in (("det", "det.onnx"), ("rec", "rec.onnx"), ("dictionary", "dict.txt")):
            files[name] = dict(path=file, sha256=sha(out / file), bytes=(out / file).stat().st_size)
        verify_files(out, files, c["dictionary"])
        metadata = dict(
            mode=mode,
            parent=parent,
            dataset=c["dataset"],
            dictionary=c["dictionary"],
            split=c["split"],
            config=digest(c["recipe"]),
            initial={k: item["sha256"] for k, item in c["weights"].items()},
            exported_from=source["id"] if source else parent,
            calibration=ids,
            calibration_scope="training" if ids else None,
            operation="QDQ S8S8, per-channel weights, MinMax" if ids else "FP32 opset 17",
            files=files,
            checks=checks,
            bytes=files["det"]["bytes"] + files["rec"]["bytes"],
            code={
                p: sha(ROOT / p) for p in ("scripts/export_graph.py", "nutri/release/optimize.py")
            },
            converter=dict(onnxruntime=version("onnxruntime"), onnx=version("onnx")),
        )
        obj = dict(**metadata, id=digest(metadata))
        dest = folder_for(obj["id"], home)
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(out / "variant.json", obj)
        if not dest.exists():
            out.rename(dest)
        load_variant(obj["id"], home)
        freeze_json(link, dict(id=obj["id"], parent=parent))
        return obj


def run(home=HOME):
    selected = native_catalog(home)
    freeze_json(home / "audit/m5/selection.json", selected)
    p = selected["parent"]
    c = read_card(p, home)
    manifest = verify_snapshot(home / "data/versions" / c["dataset"])
    ids = sorted(manifest["ids"], key=lambda k: digest(["m5-calibration-17", p, k]))[:16]
    report = {}
    for name in (FP32, INT8):
        v = export_variant(p, name, ids if name == INT8 else [], home)
        report[name] = dict(
            id=v["id"],
            size=v["bytes"],
            files=v["files"],
            checks=v["checks"],
            parent=p,
            code=v["code"],
            calibration_size=len(v["calibration"]),
            calibration_digest=digest(v["calibration"]),
            calibration_scope=v["calibration_scope"],
            dataset=v["dataset"],
            operation=v["operation"],
        )
    freeze_json(home / "audit/m5/conversion.json", report)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(run(), ensure_ascii=False))
