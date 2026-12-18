"""Local workbench with a versioned deployment pointer and preserved M3 feedback records."""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from pathlib import Path

import uvicorn

from nutri.service.api import blocked_digests, make_app, media_app
from nutri.service.inference import Engine, images_for
from nutri.service.queue import FeedbackQueue
from nutri.studio.backend import serve
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, credentials
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.doctor import available
from scripts.review import wait_for_shutdown


def choose(rows, limits, version):
    if len(rows) != 3 or {r["seed"] for r in rows} != {17, 43, 89}:
        raise ValueError("R0 必须有三个不同的种子")
    if any(
        r["scope"] != "validation"
        or r["mode"] != "baseline"
        or r["images"] != 30
        or r["version"] != version
        for r in rows
    ):
        raise ValueError("禁止使用其他分区或不完整的评估数据")
    eligible = [
        r
        for r in rows
        if r["e2e"]["f1"] >= limits["minimum_field_f1"]
        and r["latency"]["elapsed_ms"]["p95_ms"] <= limits["max_p95_gpu_ms"]
    ]
    if not eligible:
        raise ValueError("没有通过预设门槛的模型")
    return min(
        eligible,
        key=lambda r: (
            -r["e2e"]["f1"],
            r["serious_basis_or_unit"],
            r["latency"]["elapsed_ms"]["p95_ms"],
            r["seed"],
        ),
    )


def configuration(home=HOME):
    loc = home / "audit/m3"
    frozen = json.loads((loc / "frozen-recipe.json").read_text())
    validation = json.loads((loc / "baseline-validation.json").read_text())
    if validation.get("scope") != "validation":
        raise ValueError("验证记录来源不符")
    records = validation["models"]
    models = json.loads((loc / "baseline-models.json").read_text())
    for row in records:
        card = read_card(row["model"], home)
        path = home / "runs/m3" / card["binding"] / "validation"
        if (
            card["seed"] != row["seed"]
            or card["dataset"] != row["dataset"]
            or row["model"] != models["models"][str(row["seed"])]
            or card["dataset"] != models["dataset"]
            or row != json.loads((path / "metrics.json").read_text())
            or sha(path / "predictions.json") != row["outputs_sha256"]
            or any(card["recipe"][k] != v for k, v in frozen["config"].items())
            or any(sha(ROOT / k) != v for k, v in row["code"].items())
        ):
            raise ValueError("验证结果与原运行记录不一致")
    best = choose(records, frozen["config"]["gate"], frozen["validation_version"])
    return best, records


class LocalRecognizer:
    """Start the native runtimes lazily and release GPU memory after an idle interval."""

    def __init__(self, best, rows, device):
        self.model_id = best["model"]
        self.device = device
        self.lock = threading.Lock()
        self.last = time.monotonic()
        self.engine = None
        self.deployment_id = (
            "R0-" + str(best["seed"]) + "-" + digest([self.model_id, best["version"], device])[:10]
        )
        self.metrics = dict(
            seed=best["seed"],
            dataset=best["dataset"],
            version=best["version"],
            runs=[
                dict(
                    seed=r["seed"],
                    model=r["model"],
                    field_f1=r["e2e"]["f1"],
                    coverage=r["e2e"]["coverage"],
                    map50=r["map50"],
                    text_accuracy=r["text"]["accuracy"],
                    latency=r["latency"]["elapsed_ms"],
                    weight_bytes=r["weights_bytes"],
                )
                for r in rows
            ],
        )

    def __call__(self, path, uid):
        with self.lock:
            try:
                if self.engine is None:
                    self.engine = Engine(self.model_id, self.device).__enter__()
                snap = self.engine.recognize(path, uid)
                snap["deployment_id"] = self.deployment_id
                snap["weights"] = {
                    name: r["sha256"] for name, r in self.engine.card["weights"].items()
                }
                snap["dataset"] = self.engine.card["dataset"]
                snap["source_commit"] = self.engine.card["source"]["commit"]
                return snap
            except BaseException:
                self._stop()
                raise
            finally:
                self.last = time.monotonic()

    def _stop(self):
        if self.engine is not None:
            self.engine.__exit__()
            self.engine = None

    def idle(self, timeout=180):
        with self.lock:
            if self.engine and time.monotonic() - self.last >= timeout:
                self._stop()


def stop(path):
    if not path.is_file():
        print("工作台尚未启动")
        return
    data = json.loads(path.read_text())
    pid = int(data["pid"])
    proc = Path("/proc") / str(pid)

    def alive():
        try:
            return (proc / "stat").read_text().split()[21] == data[
                "started"
            ] and b"scripts.workbench" in (proc / "cmdline").read_bytes().split(bytes([0]))
        except FileNotFoundError:
            return False

    if not alive():
        raise ValueError("没有找到该工作台，不停止其他服务")
    os.kill(pid, signal.SIGTERM)
    wait_for_shutdown(lambda: alive() or not available(8811), available)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--stop", action="store_true")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    args = p.parse_args()
    folder = HOME / "m3/private/workbench"
    state = folder / "workbench.pid.json"
    if args.stop:
        return stop(state)
    if not all(available(p) for p in (8811, 8812, 8813)):
        raise ValueError("8811、8812 或 8813 已在使用")
    if not (ROOT / "outputs/desk/index.html").is_file():
        raise ValueError("请先构建本地页面")
    best, rows = configuration()
    demos = images_for("demo")
    managed = (HOME / "audit/m5/benchmark.json").is_file() and args.device == "gpu"
    if managed:
        from nutri.release.deploy import Deployments
        from nutri.release.runtime import Registry

        model = Deployments(HOME / "m5/private/release", Registry(demos))
    else:
        model = LocalRecognizer(best, rows, args.device)
    auth = credentials(folder / "studio")
    with local_studio(
        folder / "studio/local-instance", 8812, credentials=(auth["token"], auth["password"])
    ) as client:
        _find_project(client, "NutriLoop · M3 · On-device feedback")
        queue = FeedbackQueue(folder / "feedback", client, bytes.fromhex(auth["media"]))
        iterations = None
        if managed:
            from nutri.service.evolve import evolve
            from nutri.service.iteration import Iterations, Protection

            iterations = Iterations(
                queue, model, HOME / "m5/private/iterations", Protection.frozen()
            )
            iterations.handler = evolve
            proof = HOME / "audit/m5/smoke.json"
            if proof.is_file():
                r = json.loads(proof.read_text())
                if (
                    r["source"] == "synthetic_fixture"
                    and r["unpublished"]
                    and r["before"] == r["after"]
                    and r["human_review_count"] == 0
                    and r["child_images"] == r["parent_images"] + 1
                ):
                    iterations.rehearsal = {
                        k: r[k]
                        for k in (
                            "parent_images",
                            "child_images",
                            "child_dataset",
                            "child_model",
                            "observed",
                            "state",
                            "weights",
                            "task",
                            "review_revision",
                            "job",
                            "decision",
                            "human_review_count",
                            "unpublished",
                            "field_f1",
                            "validation_images",
                        )
                    }
        history = None
        from scripts.m6_ui_check import ready

        if managed and (ROOT / "evidence/m6/files.json").is_file() and ready(ROOT / "outputs/desk"):
            from nutri.service.history import History

            history = History(model)
        app = make_app(
            queue, model, demos, blocked=blocked_digests(), iterations=iterations, history=history
        )
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=8811, access_log=False, log_level="warning")
        )

        def halt(*args):
            server.should_exit = True

        signal.signal(signal.SIGTERM, halt)
        signal.signal(signal.SIGINT, halt)
        closing = threading.Event()

        def release():
            while not closing.wait(10):
                model.idle()

        with serve(media_app(queue), 8813):
            atomic_json(
                state,
                dict(pid=os.getpid(), started=Path("/proc/self/stat").read_text().split()[21]),
            )
            atomic_json(
                HOME / ("audit/m5/workbench.json" if managed else "audit/m3/workbench.json"),
                dict(
                    deployment_id=model.deployment_id,
                    model=model.model_id,
                    device=model.device,
                    start=now(),
                    project=client.project_id,
                    policy="validation_only",
                    metrics=model.status()["metrics"] if managed else model.metrics,
                ),
            )
            print("NutriLoop http://127.0.0.1:8811/", model.deployment_id, flush=True)
            threading.Thread(target=release, daemon=True).start()
            try:
                server.run()
            finally:
                closing.set()
                if managed:
                    model.close()
                else:
                    model.idle(0)
                if state.exists() and json.loads(state.read_text())["pid"] == os.getpid():
                    state.unlink()


if __name__ == "__main__":
    main()
