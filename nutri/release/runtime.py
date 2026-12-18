"""Dispatch the audited native and ONNX pairs without modifying the frozen M4 prediction code."""

from __future__ import annotations

import copy
import fcntl
import threading

from nutri.experiment.rounds import read
from nutri.release.cpu import CpuPair
from nutri.release.gate import admit
from nutri.release.registry import native_catalog
from nutri.service.inference import Engine, Process
from nutri.studio.client import digest
from scripts.assets import HOME


class GPU:
    """One OS lock shared only by this process's active and warming inference pairs."""

    def __init__(self, home):
        self.path = home / "audit/gpu.lock"
        self.mu = threading.Lock()
        self.holders = 0
        self.file = None

    def acquire(self):
        with self.mu:
            if not self.holders:
                lock = self.path.open("a")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BaseException:
                    lock.close()
                    raise
                self.file = lock
            self.holders += 1

    def release(self):
        with self.mu:
            self.holders -= 1
            if self.holders == 0:
                self.file.close()
                self.file = None


class Runner:
    def __init__(self, registry, row):
        self.registry = registry
        self.row = row
        self.lock = threading.Lock()
        self.engine = None

    def _load(self):
        if self.engine is not None:
            return
        row = self.row
        if row["device"] == "cpu":
            self.engine = CpuPair(row["parent"], row["id"], self.registry.home).__enter__()
        else:
            model = Engine(row["id"], "gpu", self.registry.home)
            self.registry.gpu.acquire()
            try:
                for name in ("det", "rec"):
                    model.children[name] = Process(name, model.card, "gpu", self.registry.home)
                self.engine = model
            except BaseException:
                model.__exit__()
                self.registry.gpu.release()
                raise

    def _dispose(self):
        if self.engine is None:
            return
        try:
            self.engine.__exit__()
        finally:
            self.engine = None
            if self.row["device"] == "gpu":
                self.registry.gpu.release()

    def close(self):
        with self.lock:
            self._dispose()

    def warm(self):
        uid, path = self.registry.warm_image
        result = self(path, uid)
        if (
            result["model"] != self.row["id"]
            or len(result["fields"]) != 5
            or not any(r["kind"] == "table" for r in result["regions"])
            or not any(r["kind"] == "amount" and r.get("text") for r in result["regions"])
        ):
            raise RuntimeError("预热未产生有效结果")

    def __call__(self, path, uid):
        with self.lock:
            try:
                self._load()
                data = self.engine.recognize(path, uid)
                row = self.row
                return dict(
                    data,
                    weights=row["weights"],
                    dataset=row["dataset"],
                    source_commit=row["source_commit"],
                    release_mode=row["mode"],
                    training_parent=row.get("parent"),
                    profile_label=title(row),
                    dictionary=row["dictionary"],
                )
            except BaseException:
                self._dispose()
                raise


def title(r):
    label = "R0" if r["round"] == 0 else "R" + str(r["round"]) + "-" + r["strategy"]
    mode = {"native": "原生", "fp32": "ONNX FP32", "int8": "ONNX INT8", "w16": "ONNX W16"}[
        r["mode"]
    ]
    return f"{label} · {r['seed']} · {mode}"


class Registry:
    def __init__(self, demos, home=HOME):
        from scripts.m5_bench import aggregate

        self.home = home
        self.gpu = GPU(home)
        a = native_catalog(home)
        if read(home / "audit/m5/selection.json") != a:
            raise ValueError("验证选型记录已改变")
        self.initial = a["initial"]
        self.initial_id = "R0-43-" + digest([self.initial, a["validation"], "gpu"])[:10]
        self.parent = a["parent"]
        self.limits = a["limits"]
        bench = read(home / "audit/m5/benchmark.json")
        if bench != aggregate(home, recalculate=True):
            raise ValueError("CPU 测量与原始预测不一致")
        # Retain the preplanned three-way comparison and label any follow-up measurement separately.
        self.public_benchmark = copy.deepcopy(bench)
        self.native = a["native"]
        self.coverage = {
            c["model"]: c["metrics"]["automatic_coverage"]
            for c in read(home / "audit/m4/model-cards.json")
        }
        self.items = dict(self.native)
        for m in ("fp32", "int8"):
            row = bench["models"][m]
            self.items[row["id"]] = row
        if (home / "audit/m5/supplement.json").exists():
            from nutri.release.half import supplement

            extra = read(home / "audit/m5/supplement.json")
            if extra != supplement(bench, home):
                raise ValueError("补测回执与验证记录不一致")
            row = extra["profile"]
            self.items[row["id"]] = row
            self.public_benchmark["supplement"] = dict(
                profile=row, decision=extra["decision"], trials=extra["trials"]
            )
        demo = "A4962" if "A4962" in demos else sorted(demos)[0]
        self.warm_image = (demo, demos[demo][1])

    def get(self, key):
        if not isinstance(key, str) or key not in self.items:
            raise ValueError("找不到已验证的模型版本")
        return copy.deepcopy(self.items[key])

    def list(self):
        return [
            dict(r, title=title(r))
            for r in sorted(
                self.items.values(),
                key=lambda t: (-t["field_f1"], t["serious"], t["p95_ms"], t["seed"]),
            )
        ]

    def metrics(self, key):
        r = self.get(key)
        return dict(
            version=r["version"],
            dataset=r["dataset"],
            seed=r["seed"],
            title=title(r),
            strategy=r["strategy"],
            round=r["round"],
            mode=r["mode"],
            runs=[
                dict(
                    model=k,
                    seed=t["seed"],
                    field_f1=t["field_f1"],
                    map50=t["map50"],
                    text_accuracy=t["text_accuracy"],
                    latency=dict(p95_ms=t["p95_ms"], p50_ms=t["p50_ms"]),
                    weight_bytes=t["bytes"],
                    coverage=self.coverage[k],
                )
                for k, t in self.native.items()
                if t["round"] == 0
            ],
        )

    def decision(self, key, active):
        c = self.get(key)
        old = self.get(active)
        if key == active:
            return dict(passed=False, reasons=["使用中"])
        if c["mode"] == "native":
            anchor = old if old["mode"] == "native" else self.get(old["parent"])
            report = admit(c, anchor, self.limits)
            # Switching back to a previous model is always a rollback with its own revision.
            if old["mode"] != "native" and c["field_f1"] <= old["field_f1"]:
                report["reasons"].append("未提高当前版本的字段 F1")
        else:
            base = self.public_benchmark["models"]["native"]
            report = admit(c, base, self.limits)
            if active != self.parent and old.get("parent") != self.parent:
                report["reasons"].append("请先切换到通过准入的原生父版本")
            if (
                old["device"] == "cpu"
                and c["p95_ms"] > old["p95_ms"] * self.limits["max_p95_ratio"]
            ):
                report["reasons"].append("相对当前 CPU 版本时延超出上限")
        if c["field_f1"] + self.limits["allowed_field_f1_drop"] + 1e-12 < old["field_f1"]:
            report["reasons"].append("相对当前部署的准确率下降过多")
        if c["serious"] > old["serious"] + self.limits["max_serious_error_delta"]:
            report["reasons"].append("相对当前部署的严重错误增加")
        report["reasons"] = list(dict.fromkeys(report["reasons"]))
        report["passed"] = not report["reasons"]
        report["active"] = active
        return report

    def create(self, key):
        return Runner(self, self.get(key))
