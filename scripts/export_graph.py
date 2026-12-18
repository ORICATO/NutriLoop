"""Run in the frozen det or rec environment. Only model artifacts are used for FP32 conversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from nutri.train.common import stable
from scripts.assets import HOME, sha


def detection(weights, file):
    import torch

    from nutri.train.det import build

    torch.set_num_threads(4)
    model = build("cpu")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    # Export the ordinary inference tensor, not raw levels or any postprocessing.
    class Scores(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.detector = model

        def forward(self, x):
            y = self.detector(x)
            return y[0] if isinstance(y, tuple) else y

    net = Scores().eval()
    x = torch.from_numpy(np.random.default_rng(17).random((1, 3, 960, 960), dtype=np.float32))
    with torch.no_grad():
        expected = net(x).detach().numpy()
        torch.onnx.export(
            net,
            x,
            str(file),
            input_names=["image"],
            output_names=["boxes"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    return x.numpy(), expected


def recognition(weights, file):
    import paddle

    from scripts.probe import paddle_recognizer

    paddle.set_device("cpu")
    model, _ = paddle_recognizer(paddle, load_weights=False)
    missing, extra = model.set_state_dict(paddle.load(str(weights)))
    if missing or extra:
        raise ValueError("识别权重不完整")
    model.eval()
    sample = np.random.default_rng(17).uniform(-1, 1, (1, 3, 48, 320)).astype("float32")
    with paddle.no_grad():
        expected = model(paddle.to_tensor(sample)).numpy()
    spec = paddle.static.InputSpec(shape=[1, 3, 48, 320], dtype="float32", name="image")
    paddle.onnx.export(model, str(file.with_suffix("")), input_spec=[spec], opset_version=17)
    return sample, expected


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["det", "rec"])
    p.add_argument("parent")
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    if len(a.parent) != 64 or any(c not in "0123456789abcdef" for c in a.parent):
        raise ValueError("模型编号错误")
    card = json.loads((HOME / "registry/models" / a.parent / "card.json").read_text())
    if stable({k: v for k, v in card.items() if k != "id"}) != a.parent:
        raise ValueError("历史模型摘要错误")
    f = card["weights"][a.kind]
    weights = HOME / f["path"]
    if (
        not weights.resolve().is_relative_to((HOME / "runs").resolve())
        or sha(weights) != f["sha256"]
    ):
        raise ValueError("权重路径或摘要错误")
    out = a.directory / (a.kind + ".onnx")
    if out.exists() or not out.parent.resolve().is_relative_to((HOME / "m5").resolve()):
        raise ValueError("仅允许向全新暂存区导出")
    x, gold = (detection if a.kind == "det" else recognition)(weights, out)
    onnx.checker.check_model(str(out))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    s = ort.InferenceSession(str(out), opts, providers=["CPUExecutionProvider"])
    (pred,) = s.run(None, {s.get_inputs()[0].name: x})
    if pred.shape != gold.shape or not np.isfinite(pred).all():
        raise ValueError("输出形状或数值异常")
    # Allow only floating point conversion noise on the seeded parity probe.
    delta = np.abs(pred - gold)
    if np.max(delta) > (0.015 if a.kind == "det" else 0.0002):
        raise ValueError(f"数值核查失败 {np.max(delta)}")
    check = dict(
        shape=list(pred.shape),
        max_abs_error=float(delta.max()),
        mean_abs_error=float(delta.mean()),
        sha256=sha(out),
        bytes=out.stat().st_size,
        reference="seeded_tensor_not_an_experiment_image",
    )
    out.with_suffix(".json").write_text(json.dumps(check, sort_keys=True))
    print(json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
