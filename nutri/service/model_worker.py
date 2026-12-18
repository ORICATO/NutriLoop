"""One interactive runner per framework, using local snapshots supplied by the parent."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

import cv2

from nutri.train.preprocess import crop_text
from scripts.assets import HOME, sha


def predict_det(runner, im, config):
    """The second pass is derived exclusively from the first-pass prediction."""
    h, w = im.shape[:2]
    raw = runner.view(im)
    table = next(
        (r for r in raw if r["kind"] == 0 and r["confidence"] >= config["table_score"]), None
    )
    if table and config["roi_second_pass"]:
        a, b, c, d = table["box"]
        mx, my = (c - a) * config["roi_margin"], (d - b) * config["roi_margin"]
        x1, y1 = max(0, int(a - mx)), max(0, int(b - my))
        x2, y2 = min(w, int(c + mx + 1)), min(h, int(d + my + 1))
        if min(x2 - x1, y2 - y1) >= 60 and (x2 - x1) * (y2 - y1) < w * h * 0.86:
            for r in runner.view(im[y1:y2, x1:x2]):
                if r["kind"] == 0:
                    continue
                r["box"] = [float(q + shift) for q, shift in zip(r["box"], [x1, y1, x1, y1])]
                r["view"] = "roi"
                raw.append(r)
    return raw


def main():
    if not os.environ.get("NUTRI_INFER_PARENT") or os.getppid() != int(
        os.environ["NUTRI_INFER_PARENT"]
    ):
        raise PermissionError("需由识别服务启动")
    spec = json.loads(sys.stdin.readline())
    path = HOME / spec["path"]
    if not path.resolve().is_relative_to((HOME / "runs").resolve()) or sha(path) != spec["sha256"]:
        raise ValueError("模型摘要不符")
    config = spec["config"]
    gpu = spec["device"] == "gpu"
    cv2.setNumThreads(2)
    if spec["kind"] == "det":
        import torch

        from nutri.train.det import Detector

        torch.set_num_threads(2)
        runner = Detector(path, config, "cuda:0" if gpu else "cpu")
    else:
        from nutri.train.rec import Reader

        runner = Reader(path, "gpu:0" if gpu else "cpu")
    print("NUTRI " + json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            if os.getppid() != int(os.environ["NUTRI_INFER_PARENT"]):
                break
            request = json.loads(line)
            im = cv2.imread(request["path"])
            if im is None:
                raise ValueError("图片解码失败")
            t = time.perf_counter()
            if spec["kind"] == "det":
                results = predict_det(runner, im, config)
            else:
                crops = [crop_text(im, b, config["crop_pad"]) for b in request["boxes"]]
                results = runner.read(crops, config["rec_batch"])
            response = dict(output=results, elapsed_ms=(time.perf_counter() - t) * 1000)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            response = {"error": type(e).__name__}
        print("NUTRI " + json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
