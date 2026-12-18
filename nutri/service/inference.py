"""Exact paths only. M3 accepts no test or pool role and never uses public answers for inference."""

from __future__ import annotations

import fcntl
import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import asdict, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from nutri.data.freeze import part, sample_from
from nutri.data.intake import media_path
from nutri.fields.parse import NAMES, compact, parse
from nutri.fields.types import NUTRIENTS, REGION_KINDS, Region
from nutri.studio.codec import encode
from nutri.studio.cold import active_split, assigned, stage_dir
from nutri.studio.seal import verify_reference
from nutri.studio.timing import iou
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json, stop_child
from scripts.assets import HOME, ROOT, sha


def images_for(purpose, home=HOME):
    if purpose not in {"prefill", "timing", "demo", "validation"}:
        raise ValueError("该用途不能进入当前识别入口")
    ver = active_split(home)
    root = home / "m2/private/frozen"
    if purpose == "validation":
        val = home / "data/validation" / ver
        receipt = json.loads((home / "audit/m2/reference-receipt.json").read_text())
        if verify_reference(val)["version"] != receipt["roles"]["validation"]["version"]:
            raise ValueError("验证版本不一致")
    if purpose in {"prefill", "timing"}:
        data = list(assigned(home, purpose).values())
    else:
        data = part(root, purpose)
    result = {}
    for r in data:
        s = sample_from(r)
        p = (
            val / "images" / (s.image_id + ".png")
            if purpose == "validation"
            else media_path(root / s.usage, s)
        )
        if sha(p) != s.sanitized_sha256:
            raise ValueError("媒体摘要不一致")
        result[s.image_id] = (s, p)
    return result


def select_regions(proposals, cfg, *, raw=False):
    """Keep the confidence-ranked detection list separate from editable row hints."""
    ordered = sorted(proposals, key=lambda x: -x["confidence"])
    tables = [x for x in ordered if x["kind"] == 0 and x["confidence"] >= cfg["table_score"]]
    if not tables and not raw:
        return []
    result = [] if raw else tables[:1]
    if tables:
        a, b, c, d = tables[0]["box"]
    for x in ordered:
        kind = x["kind"]
        if not raw:
            if kind == 0 or x["confidence"] < cfg["score"]:
                continue
            u, v, w, h = x["box"]
            if not (a <= (u + w) / 2 <= c and b <= (v + h) / 2 <= d):
                continue
            if kind == 1 and any(r["kind"] == 1 for r in result):
                continue
        if any(r["kind"] == kind and iou(x["box"], r["box"]) > cfg["nms_iou"] for r in result):
            continue
        result.append(x)
    return result


def editor_regions(regions):
    """Only real detections are shown as hints. Never invent values for missing cells."""
    output = []
    for kind in ["table", "basis"]:
        r = next((r for r in regions if r.kind == kind), None)
        if r:
            output.append(replace(r, region_id=kind))
    names = sorted((r for r in regions if r.kind == "name"), key=lambda r: r.y)
    positions = {}
    by_name = {v: k + 1 for k, v in enumerate(NUTRIENTS)}
    for i, n in enumerate(names):
        key = NAMES.get(compact(n.text))
        if key and by_name[key] not in positions.values():
            positions[i] = by_name[key]
    extra = 6
    for i, n in enumerate(names):
        if i in positions:
            continue
        if i < 5 and i + 1 not in positions.values() and len(names) <= 5:
            positions[i] = i + 1
        else:
            positions[i] = extra
            extra += 1

    def record(r, i, prefix):
        idx = positions[i]
        output.append(
            replace(
                r,
                region_id=prefix + str(idx),
                row_id=("r" if idx <= 5 else "extra") + str(idx),
                basis_id="basis",
            )
        )

    for i, n in enumerate(names):
        record(n, i, "n")
    for kind, prefix in [("amount", "a"), ("reference_pct", "p")]:
        cells = sorted((r for r in regions if r.kind == kind), key=lambda r: r.y)
        if not names or not cells:
            continue
        costs = np.zeros((len(names), len(cells)))
        for i, n in enumerate(names):
            for j, r in enumerate(cells):
                dist = abs(n.y - r.y) / max(n.height, r.height)
                costs[i, j] = dist if dist <= 1.0 and r.x > n.x else 1000
        a, b = linear_sum_assignment(costs)
        for i, j in zip(a, b):
            if costs[i, j] < 1000:
                record(cells[j], i, prefix)
    return output


def assemble(uid, selected, texts):
    if sum(r["kind"] != 0 for r in selected) != len(texts):
        raise ValueError("OCR 与检测数不一致")
    readings = iter(texts)
    regions = []
    for i, obj in enumerate(selected):
        kind = REGION_KINDS[obj["kind"]]
        text, score = next(readings) if kind != "table" else ("", None)
        regions.append(
            Region(
                uid,
                "box" + str(i),
                kind,
                tuple(obj["box"]),
                text,
                "readable" if text or kind == "table" else "unreadable",
                detection_confidence=obj["confidence"],
                ocr_confidence=score,
            )
        )
    fields = parse(regions)
    return dict(
        regions=[asdict(r) for r in regions],
        fields=[replace(f, image_id=uid).as_record() for f in fields],
        editor=[asdict(r) for r in editor_regions(regions)],
    )


class Process:
    """Private pipes keep customer image paths out of command-line arguments."""

    def __init__(self, kind, card, device, home):
        self.lines = queue.Queue()
        weights = card["weights"][kind]
        log = home / "m3/logs" / (kind + "-predict.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = log
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "0" if device == "gpu" else "",
            "NVIDIA_VISIBLE_DEVICES": "0" if device == "gpu" else "void",
            "NUTRI_INFER_PARENT": str(os.getpid()),
            "PYTHONPATH": str(ROOT),
            "YOLO_OFFLINE": "true",
        }
        with log.open("a") as err:
            self.p = subprocess.Popen(
                [home / "env" / kind / "bin/python", "-u", "-m", "nutri.service.model_worker"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                encoding="utf8",
                start_new_session=True,
            )
        threading.Thread(target=self._drain, daemon=True).start()
        try:
            cfg = dict(card["recipe"]["predict"], size=card["recipe"]["det"]["size"])
            self.ask(
                dict(
                    kind=kind,
                    config=cfg,
                    path=weights["path"],
                    sha256=weights["sha256"],
                    device=device,
                )
            )
        except BaseException:
            self.close()
            raise

    def _drain(self):
        try:
            for line in self.p.stdout:
                if line.startswith("NUTRI "):
                    self.lines.put(line[6:])
        finally:
            self.lines.put(None)

    def ask(self, body):
        self.p.stdin.write(json.dumps(body, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        try:
            line = self.lines.get(timeout=110)
        except queue.Empty:
            self.close()
            raise TimeoutError("推理超时") from None
        if not line:
            raise RuntimeError(f"推理进程异常。查看 {self.log}")
        value = json.loads(line)
        if "error" in value:
            raise RuntimeError(f"推理失败 {value['error']}，查看 {self.log}")
        return value

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                stop_child(self.p)
        self.p.stdout.close()


class Engine:
    def __init__(self, model_id, device="gpu", home=HOME):
        self.card = read_card(model_id, home)
        self.home = home
        if device not in ("gpu", "cpu"):
            raise ValueError("未知设备")
        self.device = device
        self.lock = threading.Lock()
        self.children = {}
        self.gpu = None

    def __enter__(self):
        if self.device == "gpu":
            self.gpu = (self.home / "audit/gpu.lock").open("a")
            fcntl.flock(self.gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for kind in ("det", "rec"):
                self.children[kind] = Process(kind, self.card, self.device, self.home)
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *exc):
        for p in self.children.values():
            p.close()
        self.children.clear()
        if self.gpu:
            self.gpu.close()
            self.gpu = None

    def recognize(self, image, uid, reference_boxes=()):
        with self.lock:
            start = time.perf_counter()
            cfg = self.card["recipe"]["predict"]
            det = self.children["det"].ask({"path": str(image)})
            regions = select_regions(det["output"], cfg)
            boxes = [x["box"] for x in regions if x["kind"] != 0]
            rec = self.children["rec"].ask(dict(path=str(image), boxes=boxes))
            output = assemble(uid, regions, rec["output"])
            output.update(
                model=self.card["id"],
                device=self.device,
                det_ms=det["elapsed_ms"],
                rec_ms=rec["elapsed_ms"],
                elapsed_ms=(time.perf_counter() - start) * 1000,
                raw=select_regions(det["output"], cfg, raw=True),
            )
            if reference_boxes:
                output["reference_ocr"] = self.children["rec"].ask(
                    dict(path=str(image), boxes=reference_boxes)
                )["output"]
            return output


def recognize(image, deployment):
    return deployment["engine"].recognize(image, deployment["uid"])


def predict_batches(home=HOME):
    """Create model-only predictions for pre-annotation and the assisted timing condition."""
    model = json.loads((home / "audit/m3/warm-models.json").read_text())["models"]["17"]
    summary = {}
    with Engine(model, home=home) as engine:
        if (
            engine.card["mode"] != "warm"
            or engine.card["dataset"]
            != json.loads((home / "audit/m3/start.json").read_text())["dataset"]
        ):
            raise ValueError("预标注必须来自十张起步模型")
        for stage in ("prefill", "timing"):
            records = {}
            samples = images_for(stage, home)
            root = stage_dir(home, stage)
            target = root / "predictions.json"
            if target.exists():
                saved = json.loads(target.read_text())
                if saved["model"] != model or set(saved["predictions"]) != set(samples):
                    raise ValueError("原始预测不可覆盖")
                records = saved["predictions"]
            else:
                for uid, (s, path) in samples.items():
                    pred = engine.recognize(path, uid)
                    suggestions = [Region(**r) for r in pred["editor"]]
                    confidence = (
                        float(np.mean([r.detection_confidence for r in suggestions]))
                        if suggestions
                        else 0.0
                    )
                    records[uid] = dict(
                        sha256=s.sanitized_sha256,
                        result=encode(suggestions, s.width, s.height),
                        score=confidence,
                        snapshot=pred,
                    )
                    print(
                        stage,
                        len(records),
                        "/",
                        len(samples),
                        "regions",
                        len(suggestions),
                        flush=True,
                    )
                atomic_json(
                    target, dict(split=active_split(home), model=model, predictions=records)
                )
            summary[stage] = dict(
                images=len(records),
                complete_tables=sum(
                    any(x["kind"] == "table" for x in r["snapshot"]["editor"])
                    for r in records.values()
                ),
                proposed_regions=sum(len(r["snapshot"]["editor"]) for r in records.values()),
                sha256=sha(target),
            )
    atomic_json(
        home / "audit/m3/initial-predictions.json",
        dict(model=model, source="model_only", **summary),
    )
    print(summary)


if __name__ == "__main__":
    os.umask(0o077)
    predict_batches()
