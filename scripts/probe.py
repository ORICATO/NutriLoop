"""One real optimizer update, checkpoint, restore and a second step on a synthetic batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from nutri.train.supervise import boot_id
from nutri.train.window import SHANGHAI, TrainingWindow
from scripts.assets import HOME, INDEX, OCR_DIR, sha, validate

VENDOR = HOME / "vendor" / OCR_DIR
CHARS = "能量蛋白质脂肪碳水化合物钠毫升千克每份0123456789.mgkJ%<"
SEED = 17


def optimizer_signature(state):
    """Hash every slot by key, dtype, shape and value before and after reload."""
    digest = hashlib.sha256()
    count = 0

    def visit(path, value):
        nonlocal count
        if isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(path + [str(key)], value[key])
            return
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        arr = np.ascontiguousarray(value)
        if arr.dtype.kind not in "iufb" or not np.isfinite(arr).all():
            raise ValueError(f"优化器状态有误 {path}")
        digest.update(json.dumps([path, arr.dtype.str, list(arr.shape)]).encode())
        digest.update(memoryview(arr).cast("B"))
        count += 1

    visit([], state)
    if not count:
        raise ValueError("优化器状态为空")
    return {"tensors": count, "sha256": digest.hexdigest()}


def optimizer_evidence(before, state):
    restored = optimizer_signature(state)
    if restored != before:
        raise ValueError("第二步开始前，优化器状态未完全恢复")
    return dict(
        optimizer_restored=True,
        optimizer_tensors=before["tensors"],
        optimizer_saved_sha256=before["sha256"],
        optimizer_loaded_sha256=restored["sha256"],
    )


def gpu_granted():
    """The child must belong to the currently running, explicitly authorized controller."""
    if not os.environ.get("NUTRI_WINDOW_ID"):
        return False
    record = json.loads((HOME / "audit/window.json").read_text())
    w = TrainingWindow.from_dict(record["window"])
    return (
        w.mode == "check"
        and record["state"] == "active"
        and record["owner_pid"] == os.getppid()
        and w.uid == os.environ.get("NUTRI_WINDOW_ID")
        and w.remaining(datetime.now(SHANGHAI), time.monotonic(), boot_id()) > 0
    )


def _yolo_probe(path, device):
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    dev = "cuda:0" if device == "gpu" else "cpu"
    if device == "gpu":
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
    # Transfer the compatible COCO backbone/neck to a fresh five-class detection head.
    parent = YOLO(str(HOME / "weights/yolo11n.pt")).model.float()
    architecture = parent.yaml.copy()

    def make():
        model = DetectionModel(architecture.copy(), nc=5, verbose=False)
        model.args = get_cfg()
        return model.float().to(dev)

    model = make()
    current = model.state_dict()
    pretrained = {
        k: v for k, v in parent.state_dict().items() if k in current and v.shape == current[k].shape
    }
    model.load_state_dict(pretrained, strict=False)
    del parent
    opt = torch.optim.SGD(model.parameters(), lr=1.0e-5, momentum=0.9)
    # The boxes have the same normalized convention as the future dataset. No public
    # annotations or real user photos are used for any parameter updates in M1.
    boxes = [
        [0.5, 0.5, 0.88, 0.82],
        [0.56, 0.19, 0.26, 0.08],
        [0.23, 0.45, 0.22, 0.09],
        [0.55, 0.45, 0.23, 0.09],
        [0.8, 0.45, 0.13, 0.09],
    ]
    imgs = torch.full((2, 3, 192, 192), 0.95, device=dev)
    for j, (x, y, w, h) in enumerate(boxes[1:]):
        imgs[
            :,
            :,
            int((y - h / 2) * 192) : int((y + h / 2) * 192) : 3,
            int((x - w / 2) * 192) : int((x + w / 2) * 192),
        ] = 0.05 * (j + 1)
    batch = {
        "img": imgs,
        "batch_idx": torch.arange(2, device=dev).repeat_interleave(5),
        "cls": torch.arange(5, device=dev).float().repeat(2).reshape(-1, 1),
        "bboxes": torch.tensor(boxes * 2, device=dev),
    }

    def update(net, optimizer):
        net.train()
        optimizer.zero_grad()
        loss = net(batch)[0].sum()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite detector loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        return loss.item(), norm.item()

    def infer(net):
        net.eval()
        with torch.inference_mode():
            pred = net(imgs)
            return (pred[0] if isinstance(pred, tuple) else pred).detach().cpu().numpy()

    before = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    loss, norm = update(model, opt)
    changed = sum(not torch.equal(v, before[k]) for k, v in model.named_parameters() if k in before)
    output = infer(model)
    original = optimizer_signature(opt.state_dict()["state"])
    save_start = time.perf_counter()
    torch.save({"net": model.state_dict(), "optimizer": opt.state_dict(), "step": 1}, path)
    load_start = time.perf_counter()
    loaded = torch.load(path, map_location=dev, weights_only=True)
    net = make()
    net.load_state_dict(loaded["net"])
    optimizer = torch.optim.SGD(net.parameters(), lr=1.0e-5, momentum=0.9)
    optimizer.load_state_dict(loaded["optimizer"])
    proof = optimizer_evidence(original, optimizer.state_dict()["state"])
    if device == "gpu":
        torch.cuda.synchronize()
    restored_at = time.perf_counter()
    check = infer(net)
    diff = float(np.max(np.abs(check - output)))
    previous = {k: v.detach().clone() for k, v in net.named_parameters() if v.requires_grad}
    loss2, _ = update(net, optimizer)
    resumed = sum(
        not torch.equal(v, previous[k]) for k, v in net.named_parameters() if k in previous
    )
    final = infer(net)
    return dict(
        model="YOLO11n",
        version=torch.__version__,
        cuda_build=torch.version.cuda,
        device="gpu" if next(net.parameters()).is_cuda else "cpu",
        loss=loss,
        grad_norm=norm,
        resumed_loss=loss2,
        pretrained_tensors=len(pretrained),
        updated_tensors=changed,
        resumed_step=loaded["step"],
        **proof,
        resumed_updated_tensors=resumed,
        save_s=load_start - save_start,
        restore_s=restored_at - load_start,
        inference_max_abs_diff=diff,
        shape=list(final.shape),
        finite=bool(np.isfinite(final).all()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "gpu" else None,
    )


def paddle_recognizer(paddle, load_weights=True):
    # Only the official mobile inference branch participates in this CTC smoke test.
    # Do not silently accept an unmatched backbone or an incompatible dictionary.
    sys.path.insert(0, str(VENDOR))
    from ppocr.modeling.backbones.rec_lcnetv3 import PPLCNetV3
    from ppocr.modeling.heads.rec_ctc_head import CTCHead
    from ppocr.modeling.necks.rnn import SequenceEncoder

    path = VENDOR / "ppocr/utils/dict/ppocrv5_dict.txt"
    vocab = [""] + path.read_text(encoding="utf8").splitlines() + [" "]
    missing = sorted(set(CHARS) - set(vocab))
    if missing:
        raise ValueError(f"字典缺少 {missing}")

    class Reader(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.backbone = PPLCNetV3(scale=0.95)
            self.head = paddle.nn.Layer()
            # Guidance is disabled so the CTC loss reaches the backbone without NRTR.
            self.head.ctc_encoder = SequenceEncoder(
                self.backbone.out_channels,
                "svtr",
                dims=120,
                depth=2,
                hidden_dims=120,
                kernel_size=[1, 3],
                use_guide=False,
            )
            self.head.ctc_head = CTCHead(120, len(vocab), fc_decay=1.0e-5)

        def forward(self, x):
            return self.head.ctc_head(self.head.ctc_encoder(self.backbone(x)))

    net = Reader()
    if load_weights:
        raw = paddle.load(str(HOME / "weights/PP-OCRv5_mobile_rec_pretrained.pdparams"))
        selected = {k: raw[k] for k in net.state_dict()}
        if any(p.shape != selected[k].shape for k, p in net.state_dict().items()):
            raise ValueError("OCR weight shape mismatch")
        absent, excess = net.set_state_dict(selected)
        if absent or excess:
            raise ValueError((absent, excess))
    return net, vocab


def _paddle_probe(path, device):
    import paddle

    paddle.set_device("gpu:0" if device == "gpu" else "cpu")
    paddle.seed(SEED)
    with paddle.utils.unique_name.guard():
        net, vocab = paddle_recognizer(paddle)
    # A deterministic numeric and Chinese fixture checks the actual CTC forward/backward.
    x = np.random.default_rng(SEED).uniform(-0.4, 0.4, (2, 3, 48, 160)).astype("float32")
    images = paddle.to_tensor(x)
    texts = ["蛋白质", "8.4克"]
    encoded = [
        [vocab.index(ch) for ch in line] + [0] * (max(map(len, texts)) - len(line))
        for line in texts
    ]
    labels = paddle.to_tensor(encoded, dtype="int32")
    lengths = paddle.to_tensor([len(t) for t in texts], dtype="int64")
    criterion = paddle.nn.CTCLoss(blank=0, reduction="none")

    def optimizer(m):
        return paddle.optimizer.Adam(
            learning_rate=1e-6,
            parameters=m.parameters(),
            grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0),
        )

    def update(m, opt):
        m.train()
        logits = m(images).transpose([1, 0, 2])
        loss = criterion(
            logits, labels, paddle.full([2], logits.shape[0], dtype="int64"), lengths
        ).mean()
        if not np.isfinite(loss.item()):
            raise ValueError("nonfinite OCR loss")
        loss.backward()
        grad = float(paddle.linalg.norm(m.head.ctc_head.fc.weight.grad).item())
        if not np.isfinite(grad):
            raise ValueError("nonfinite OCR gradients")
        opt.step()
        opt.clear_grad()
        return float(loss.item()), grad

    def predict(m):
        m.eval()
        with paddle.no_grad():
            return m(images).numpy()

    # Adam creates moment tensors lazily on the first step. Reset its naming scope
    # on each initialization so a fresh optimizer can read the original slot names.
    with paddle.utils.unique_name.guard():
        opt = optimizer(net)
        before = {k: v.numpy().copy() for k, v in net.named_parameters() if not v.stop_gradient}
        loss, norm = update(net, opt)
    changed = sum(
        not np.array_equal(v.numpy(), before[k]) for k, v in net.named_parameters() if k in before
    )
    output = predict(net)
    original = optimizer_signature(opt.state_dict())
    save_start = time.perf_counter()
    paddle.save({"net": net.state_dict(), "optimizer": opt.state_dict(), "step": 1}, str(path))
    load_start = time.perf_counter()
    saved = paddle.load(str(path))
    with paddle.utils.unique_name.guard():
        net, _ = paddle_recognizer(paddle, load_weights=False)
    missing, extra = net.set_state_dict(saved["net"])
    if missing or extra:
        raise RuntimeError((missing, extra))
    with paddle.utils.unique_name.guard():
        opt = optimizer(net)
        opt.set_state_dict(saved["optimizer"])
        proof = optimizer_evidence(original, opt.state_dict())
        if device == "gpu":
            paddle.device.cuda.synchronize()
        restored_at = time.perf_counter()
        check = predict(net)
        diff = float(np.max(np.abs(check - output)))
        previous = {k: v.numpy().copy() for k, v in net.named_parameters() if not v.stop_gradient}
        loss2, _ = update(net, opt)
        resumed = sum(
            not np.array_equal(v.numpy(), previous[k])
            for k, v in net.named_parameters()
            if k in previous
        )
    final = predict(net)
    return dict(
        model="PP-OCRv5_mobile_rec/CTC",
        version=paddle.__version__,
        cuda_build=paddle.version.cuda(),
        device=paddle.device.get_device().split(":")[0],
        loss=loss,
        grad_norm=norm,
        resumed_loss=loss2,
        pretrained_tensors=len(net.state_dict()),
        updated_tensors=changed,
        resumed_step=saved["step"],
        **proof,
        resumed_updated_tensors=resumed,
        save_s=load_start - save_start,
        restore_s=restored_at - load_start,
        inference_max_abs_diff=diff,
        shape=list(final.shape),
        finite=bool(np.isfinite(final).all()),
        dict_size=len(vocab),
        required_characters=CHARS,
        missing_characters=[],
        peak_allocated_bytes=int(paddle.device.cuda.max_memory_allocated())
        if device == "gpu"
        else None,
    )


def probe(framework: str, device="gpu") -> dict:
    if device not in ("cpu", "gpu"):
        raise ValueError("device")
    if device == "gpu" and not gpu_granted():
        raise PermissionError("未开启人工授权窗口")
    if device == "cpu":
        os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
    runner = {"torch": _yolo_probe, "paddle": _paddle_probe}[framework]
    entry = INDEX["models"][0 if framework == "torch" else 1]
    if not validate(HOME / entry["path"], entry):
        raise ValueError("权重摘要错误")
    start = time.perf_counter()
    (HOME / "cache").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME / "cache") as work:
        path = Path(work) / "probe.state"
        result = runner(path, device)
        result.update(
            framework=framework,
            steps=2,
            fixture="synthetic-only",
            weights_sha256=entry["sha256"],
            checkpoint_bytes=path.stat().st_size,
            checkpoint_sha256=sha(path),
            duration_s=round(time.perf_counter() - start, 3),
        )
    result.update(
        parameters_changed=result["updated_tensors"] > 0,
        reload_ok=result["inference_max_abs_diff"] < 1.0e-5,
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("framework", choices=("torch", "paddle"))
    ap.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    args = ap.parse_args()
    print(
        "PROBE="
        + json.dumps(probe(args.framework, args.device), ensure_ascii=False, allow_nan=False)
    )
