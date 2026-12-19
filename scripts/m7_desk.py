"""Standalone loopback delivery service. No access to any previous operator database."""

from __future__ import annotations

import functools
import os
import signal
import threading
from pathlib import Path

import uvicorn
from fastapi import HTTPException

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import read
from nutri.release.catalog import confirm_anchor
from nutri.release.deploy import Deployments
from nutri.release.gate import admit
from nutri.release.registry import native_catalog
from nutri.release.replay import authorize
from nutri.release.runtime import GPU, Registry
from nutri.service.api import blocked_digests, make_app, media_app
from nutri.service.evolve import evolve
from nutri.service.history import History
from nutri.service.iteration import Iterations, Protection
from nutri.service.queue import FeedbackQueue
from nutri.studio.backend import serve
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.studio.seal import verify_reference
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, credentials
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m5 import audit as verify_decision
from scripts.bundle_contract import PIN, require
from scripts.doctor import available
from scripts.m7_rehearsal import PROJECT, draft
from scripts.m7_replay import available_modes, reference_ready, replay_from_bundle


class DeliveryRegistry(Registry):
    """On a new CPU never reinterpret the M5 reference machine's speed as a local benchmark."""

    def __init__(self, demos, native, home=HOME):
        self.home = home
        self.gpu = GPU(home)
        verify_decision(ROOT / "evidence/m5")
        selected = native_catalog(home)
        require(selected == read(ROOT / "evidence/m5/selection.json"), "原生模型与登记不符")
        self.load_rows(selected, read(ROOT / "evidence/m5/benchmark.json"), native)
        self.warm_image = ("A4962", demos["A4962"][1])
        self._jobs = home / "m5/private/iterations/iterations.sqlite"
        self._catalog_lock = threading.RLock()
        if self._jobs.is_file():
            for job in self._approved_jobs():
                self.add_candidate(job["trained"], job["result"]["parent_model"], job["id"])

    def load_rows(self, selected, bench, native):
        self.native_available = native
        self.native = selected["native"]
        self.limits = selected["limits"]
        self.parent = selected["parent"]
        self.items = dict(self.native)
        self.coverage = {
            x["model"]: x["metrics"]["automatic_coverage"]
            for x in read(ROOT / "evidence/m4/model-cards.json")
        }
        parent = bench["models"]["native"]
        require(
            parent["id"] == self.parent
            and parent["device"] == "cpu"
            and selected["validation"] == parent["version"],
            "压缩基线与发布决定不同",
        )
        for key in ("fp32", "int8", "w16"):
            row = bench["models"][key]
            require(
                row["mode"] == key and admit(row, parent, self.limits) == bench["comparisons"][key],
                "压缩准入校验失败",
            )
            self.items[row["id"]] = row
        require(
            bench["comparisons"]["fp32"]["passed"]
            and bench["comparisons"]["w16"]["passed"]
            and not bench["comparisons"]["int8"]["passed"],
            "M5 压缩准入名单改变",
        )
        self.public_benchmark = dict(
            bench,
            supplement=dict(
                profile=bench["models"]["w16"],
                decision=bench["comparisons"]["w16"],
                trials=[t for t in bench["trials"] if t["mode"] == "w16"],
            ),
        )
        if native:
            self.initial = selected["initial"]
            self.initial_id = "R0-43-" + digest([self.initial, selected["validation"], "gpu"])[:10]
        else:
            self.initial = bench["models"]["fp32"]["id"]
            self.initial_id = "CPU-FP32-" + self.initial[:12]
            self.initial_source = "M5-verified-ONNX-CPU"

    def decision(self, key, active):
        if not self.native_available and self.get(key)["device"] != "cpu":
            return dict(passed=False, reasons=["当前工作台为 CPU 模式"])
        return super().decision(key, active)

    def create(self, key):
        if not self.native_available and self.get(key)["device"] != "cpu":
            raise ValueError("CPU 兼容模式只加载已准入的 ONNX 版本")
        return super().create(key)


class DeliveryHistory(History):
    def __init__(self, model, *, home, vault, native):
        super().__init__(model, home=home)
        self.vault = vault
        self.native = native
        self.replayer = functools.partial(replay_from_bundle, vault=vault, native=native)

    def ledger(self):
        x = super().ledger()
        x["delivery"] = dict(
            replayable=available_modes(reference_ready(self.vault), self.native),
            native_available=self.native,
            reference_external=True,
        )
        return x

    def run(self, body):
        if not reference_ready(self.vault):
            raise HTTPException(409, "没有接入完整的授权评估档案，可以查看已保存账本")
        if body.get("model_id") not in available_modes(True, self.native):
            raise HTTPException(409, "此运行环境不能重放所选模型")
        return super().run(body)


class DemoQueue(FeedbackQueue):
    def record_feedback(self, event):
        ticket = super().record_feedback(event)
        if ticket.get("state") == "submitted" and ticket.get("reports") == 1:
            snap = self.prediction(event["request_id"])
            if snap.get("demo_id") == "A1866" and snap["source"] == "demo":
                try:
                    self.suggest(ticket["uid"], draft(snap))
                except ValueError:
                    pass  # Not a duplicate-name error or already updated. Retain the original.
        return ticket


def demo_paths(home):
    folder = home / "m7/demo"
    approved = {"A1146", "A1866", "A6009", "A4962", "A4631", "A3920", "A6045"}
    require(
        folder.is_dir() and {p.name for p in folder.iterdir()} == {s + ".png" for s in approved},
        "演示图范围不符",
    )
    rows = read(home / "m2/private/frozen/parts/demo.json")["samples"]
    data = {}
    for r in rows:
        uid = r["image_id"]
        if uid not in approved:
            continue
        p = folder / (uid + ".png")
        require(
            p.is_file() and not p.is_symlink() and sha(p) == r["sanitized_sha256"], "演示图摘要变化"
        )
        data[uid] = (None, p)
    require(set(data) == approved, "演示清单错误")
    return data


def install_model(home, demos, native):
    reg = DeliveryRegistry(demos, native, home)
    mode = "gpu" if native else "cpu"
    root = home / "m7" / "release" / mode
    first = not (root / "deployments.json").exists()
    if first and native:
        # Reconstruct only public immutable release decisions. No private upload records.
        rows = read(ROOT / "evidence/m5/switch.json")["deployments"]
        data = dict(active=rows[-1]["id"], history=rows, signature=digest(rows))
        atomic_json(root / "deployments.json", data)
        require(
            sha(root / "deployments.json")
            == read(ROOT / "evidence/m5/milestone.json")["deployment_sha256"],
            "原始发布链不符",
        )
    model = Deployments(root, reg)
    if first and not native:
        # The two admitted variants share one native parent. Retain a rollback point for CPU-only machines.
        model.promote(reg.public_benchmark["models"]["w16"]["id"], model.deployment_id)
    return model


def main():
    os.umask(0o077)
    port = int(os.environ["NUTRI_M7_PORT"])
    operator = Path(os.environ["NUTRI_M7_OPERATOR"])
    vault = Path(os.environ["NUTRI_M7_VAULT"]) if os.environ.get("NUTRI_M7_VAULT") else None
    native = os.environ["NUTRI_M7_MODE"] == "gpu"
    require(
        port in (8841, 8851) and all(available(p) for p in (port, port + 1, port + 2)),
        "交付端口被占用，未停止其他进程",
    )
    release = read(ROOT / "DELIVERY.json")["version"]
    require(
        HOME.name == release
        and operator.resolve() == operator
        and not (HOME / "evaluation").exists(),
        "工作台必须使用独立运行目录",
    )
    manifest = authorize(HOME, "M0-s17", PIN)
    confirm_anchor(HOME, manifest, PIN)
    demos = demo_paths(HOME)
    model = install_model(HOME, demos, native)
    model.delivery = dict(
        release=release,
        mode="gpu" if native else "cpu",
        reference_ready=reference_ready(vault),
        archived_timings=True,
        port=port,
    )
    auth = credentials(operator / "studio")
    with local_studio(
        operator / "studio/local", port + 1, credentials=(auth["token"], auth["password"])
    ) as client:
        _find_project(client, PROJECT)
        db = DemoQueue(
            operator / "feedback", client, bytes.fromhex(auth["media"]), media_port=port + 2
        )
        protected = read(HOME / "m7/protection.json")
        it = Iterations(
            db,
            model,
            HOME / "m5/private/iterations",
            Protection(**{k: set(v) for k, v in protected.items()}),
        )
        # The portable bundle does not grant training rights for images withheld at export.
        it.training_notice = "本机未接入完整授权训练资料。可登记已复核的新商品和建立待运行任务，训练须在资料齐全的 GPU 环境启动。"
        if native:
            try:
                verify_reference(HOME / "data/validation" / manifest["holdout"]["split"])
                verify_snapshot(HOME / "data/versions" / manifest["decision"]["active_dataset"])
            except (ValueError, FileNotFoundError):
                pass
            else:
                it.handler = evolve
                it.training_notice = ""
        else:
            it.training_notice = (
                "CPU 兼容模式支持识别、上报、复核和商品登记。训练须在资料齐全的 GPU 环境启动。"
                "请先停止本版工作台，在同一运行目录启动 GPU 模式后再选择登记商品并创建任务。"
            )
        history = DeliveryHistory(model, home=HOME, vault=vault, native=native)
        app = make_app(
            db,
            model,
            demos,
            port=port,
            blocked=blocked_digests(HOME),
            iterations=it,
            history=history,
        )
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, log_level="warning")
        )

        def halt(*args):
            server.should_exit = True

        signal.signal(signal.SIGTERM, halt)
        signal.signal(signal.SIGINT, halt)
        done = threading.Event()

        def idle():
            while not done.wait(10):
                model.idle()

        with serve(media_app(db, port + 2, studio_port=port + 1), port + 2):
            threading.Thread(target=idle, daemon=True).start()
            atomic_json(
                HOME / "audit/m7" / f"boot-{port}.json",
                dict(
                    when=now(),
                    release=release,
                    device=model.device,
                    model=model.model_id,
                    deployment=model.deployment_id,
                    project=client.project_id,
                    reference=reference_ready(vault),
                    port=port,
                ),
            )
            print("Desk ready", port, model.device, model.deployment_id, flush=True)
            try:
                server.run()
            finally:
                done.set()
                model.close()


if __name__ == "__main__":
    main()
