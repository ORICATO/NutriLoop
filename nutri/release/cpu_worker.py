"""One CPU detector or recognizer process. Both native and ONNX use identical inputs."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from nutri.service.model_worker import predict_det
from nutri.train.preprocess import crop_text, detector_view, project_back, rec_view
from scripts.assets import HOME, sha
from scripts.read_cells import decode


def postprocess(output, cfg, params, width, height):
    """The five class scores are independent. Preserve the best class per anchor and NMS per class."""
    if output.ndim != 3 or output.shape[:2] != (1, 9) or not np.isfinite(output).all():
        raise ValueError("检测图输出维数或数值异常")
    rows = output[0].T
    labels = np.argmax(rows[:, 4:], axis=1)
    scores = rows[np.arange(len(rows)), labels + 4]
    valid = np.flatnonzero(scores >= min(0.01, cfg["table_score"]))
    order = valid[np.argsort(-scores[valid], kind="stable")]
    box = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), axis=1)
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    result = []
    taken = 0
    while order.size and taken < cfg["max_regions"]:
        i, remaining = order[0], order[1:]
        taken += 1
        b = project_back(box[i], params, width, height)
        if b[2] - b[0] >= 3 and b[3] - b[1] >= 3:
            result.append(dict(kind=int(labels[i]), box=b, confidence=float(scores[i])))
        common = np.maximum(
            0,
            np.minimum(box[i, 2:], box[remaining, 2:]) - np.maximum(box[i, :2], box[remaining, :2]),
        )
        inter = common[:, 0] * common[:, 1]
        iou = inter / np.maximum(area[i] + area[remaining] - inter, 1e-10)
        order = remaining[(labels[remaining] != labels[i]) | (iou <= cfg["nms_iou"])]
    return result


class Ort:
    def __init__(self, path, cfg, vocab):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.name = self.net.get_inputs()[0].name
        self.cfg = cfg
        self.vocab = vocab

    def forward(self, x):
        (out,) = self.net.run(None, {self.name: x})
        return out

    def view(self, im):
        h, w = im.shape[:2]
        arr, p = detector_view(im, self.cfg["size"])
        x = np.ascontiguousarray(arr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        return postprocess(self.forward(x), self.cfg, p, w, h)

    def read(self, images, batch_size=1):
        results = []
        for image in images:
            y = self.forward(rec_view(image)[None])
            if (
                y.ndim != 3
                or y.shape[0] != 1
                or y.shape[2] != len(self.vocab)
                or not np.isfinite(y).all()
            ):
                raise ValueError("OCR 图输出或字典长度不符")
            results.append(decode(y[0], self.vocab))
        return results


def runner(spec):
    cfg = spec["config"]
    path = HOME / spec["file"]
    if not path.resolve().is_relative_to(HOME) or path.is_symlink() or sha(path) != spec["sha256"]:
        raise ValueError("CPU 运行文件不匹配")
    if spec["mode"] != "native":
        d = HOME / spec["dictionary_file"]
        if not d.resolve().is_relative_to(HOME) or sha(d) != spec["dictionary"]:
            raise ValueError("OCR 字典摘要不一致")
        return Ort(path, cfg, [""] + d.read_text().splitlines() + [" "])
    if spec["kind"] == "det":
        import torch

        from nutri.train.det import Detector

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        return Detector(path, cfg, device="cpu")
    import paddle

    from nutri.train.rec import Reader

    paddle.set_flags({"FLAGS_paddle_num_threads": 4})
    return Reader(path, device="cpu")


def answer(obj):
    print("NUTRI " + json.dumps(obj, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parent = int(os.environ["NUTRI_INFER_PARENT"])
    if parent != os.getppid() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("需要 CPU 父进程")
    spec = json.loads(sys.stdin.readline())
    os.sched_setaffinity(0, spec["cores"])
    if len(os.sched_getaffinity(0)) != 4:
        raise ValueError("CPU 核心配置不符")
    cv2.setNumThreads(4)
    net = runner(spec)
    cfg = spec["config"]
    src = Path(spec["buffer"])
    answer(dict(ready=True, cores=sorted(os.sched_getaffinity(0))))
    for line in sys.stdin:
        if os.getppid() != parent:
            break
        try:
            request = json.loads(line)
            im = np.load(src, allow_pickle=False, mmap_mode="r")
            start = time.perf_counter()
            if spec["kind"] == "det":
                out = predict_det(net, im, cfg)
            else:
                patches = [crop_text(im, b, cfg["crop_pad"]) for b in request["boxes"]]
                out = net.read(patches, 1)
                del patches
            elapsed = (time.perf_counter() - start) * 1000
            del im
            answer(dict(output=out, elapsed_ms=elapsed))
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            answer(dict(error=type(e).__name__))


if __name__ == "__main__":
    main()
