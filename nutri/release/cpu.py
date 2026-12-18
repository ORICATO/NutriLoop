"""Common four-thread CPU pipeline, with a private in-memory image buffer and two isolated runtimes."""

from __future__ import annotations

import os
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from nutri.release.optimize import load_variant
from nutri.release.registry import folder_for
from nutri.service.inference import Process, assemble, select_regions
from nutri.train.pair import read_card
from scripts.assets import HOME, ROOT


class CpuProcess(Process):
    def __init__(self, home, spec, folder):
        self.lines = queue.Queue()
        kind = spec["kind"]
        self.log = home / "m5/logs" / ("cpu-" + kind + ".log")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(
            os.environ,
            NUTRI_HOME=str(home),
            CUDA_VISIBLE_DEVICES="",
            NVIDIA_VISIBLE_DEVICES="void",
            NUTRI_INFER_PARENT=str(os.getpid()),
            PYTHONPATH=str(ROOT),
            MKL_NUM_THREADS="4",
            OMP_NUM_THREADS="4",
            FLAGS_paddle_num_threads="4",
            OPENBLAS_NUM_THREADS="1",
            OMP_WAIT_POLICY="PASSIVE",
            KMP_BLOCKTIME="0",
            YOLO_OFFLINE="true",
            NO_ALBUMENTATIONS_UPDATE="1",
        )
        name = kind if spec["mode"] == "native" else "web"
        with self.log.open("a") as err:
            self.p = subprocess.Popen(
                [home / "env" / name / "bin/python", "-u", "-m", "nutri.release.cpu_worker"],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                start_new_session=True,
                text=True,
                encoding="utf8",
            )
        threading.Thread(target=self._drain, daemon=True).start()
        try:
            answer = self.ask(spec)
            if not answer["ready"] or answer["cores"] != spec["cores"]:
                raise RuntimeError("初始化核心与请求不符")
        except BaseException:
            self.close()
            raise


class CpuPair:
    """A single package per request. OCR also uses batch 1 in every mode."""

    def __init__(self, parent, key=None, home=HOME):
        self.original = read_card(parent, home)
        self.cfg = dict(
            self.original["recipe"]["predict"], size=self.original["recipe"]["det"]["size"]
        )
        self.key = key or parent
        self.home = home
        self.mode = "native"
        self.files = self.original["weights"]
        self.cores = sorted(os.sched_getaffinity(0))[:4]
        if len(self.cores) != 4:
            raise ValueError("当前环境无法提供四个 CPU 核心")
        self.shared = tempfile.TemporaryDirectory(prefix="nutri-", dir="/dev/shm")
        self.path = Path(self.shared.name) / "image.npy"
        self.children = {}
        self.lock = threading.Lock()
        if key:
            self.variant = load_variant(key, home)
            if self.variant["parent"] != parent:
                raise ValueError("CPU 模型引用了其他父版本")
            self.mode = self.variant["mode"]
            self.files = self.variant["files"]

    def __enter__(self):
        try:
            for k in ("det", "rec"):
                f = self.files[k]
                base = (
                    folder_for(self.key, self.home).relative_to(self.home)
                    if self.mode != "native"
                    else Path(".")
                )
                spec = dict(
                    kind=k,
                    mode=self.mode,
                    config=self.cfg,
                    cores=self.cores,
                    buffer=str(self.path),
                    file=str(base / f["path"]),
                    sha256=f["sha256"],
                    dictionary=self.original["dictionary"],
                    dictionary_file=str(base / "dict.txt"),
                )
                self.children[k] = CpuProcess(self.home, spec, self.path.parent)
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        for c in self.children.values():
            c.close()
        self.children.clear()
        self.shared.cleanup()

    def __exit__(self, *exc):
        self.close()

    def recognize(self, path, uid, reference_boxes=()):
        with self.lock:
            start = time.perf_counter()
            im = cv2.imread(str(path))
            if im is None:
                raise ValueError("无法读取图片")
            got = time.perf_counter()
            np.save(self.path, im, allow_pickle=False)
            del im
            t = time.perf_counter()
            try:
                boxes = self.children["det"].ask({})
                selected = select_regions(boxes["output"], self.cfg)
                rois = [r["box"] for r in selected if r["kind"] != 0]
                result = self.children["rec"].ask(dict(boxes=rois))
                before = time.perf_counter()
                output = assemble(uid, selected, result["output"])
                end = time.perf_counter()
                output.update(
                    model=self.key,
                    device="cpu",
                    io_ms=(got - start) * 1000,
                    transfer_ms=(t - got) * 1000,
                    det_ms=boxes["elapsed_ms"],
                    rec_ms=result["elapsed_ms"],
                    parse_ms=(end - before) * 1000,
                    elapsed_ms=(end - t) * 1000,
                    request_ms=(end - start) * 1000,
                    raw=select_regions(boxes["output"], self.cfg, raw=True),
                )
                # Manual-box diagnostics run only after the real request stopwatch stops.
                if reference_boxes:
                    output["reference_ocr"] = self.children["rec"].ask(dict(boxes=reference_boxes))[
                        "output"
                    ]
                return output
            finally:
                self.path.unlink(missing_ok=True)
