"""Provision two independent Label Studio projects, then serve a local human review desk."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from contextlib import contextmanager
from pathlib import Path

from nutri.data.freeze import check_frozen, part, sample_from
from nutri.data.intake import media_path, store_bytes
from nutri.studio.client import Studio
from nutri.studio.codec import CONFIG, encode
from nutri.studio.hints import VERSION, propose, words_from
from nutri.studio.reference import Book
from nutri.studio.server import local_studio
from nutri.train.supervise import atomic_json
from scripts.assets import HOME

ROLES = ("validation", "test")


def prepare_context(home=HOME):
    home = Path(home)
    if (home / "audit/m2/reference-receipt.json").exists():
        raise ValueError("已完成封存，标注入口已停止")
    folder = home / "m2/private/frozen"
    split = check_frozen(folder)
    by_uid = {
        r["uid"]: r
        for r in json.loads((home / "audit/inventory.json").read_text())
        if r["source_id"] == "off-aws"
    }
    entries = {}
    samples = {}
    for role in ROLES:
        for record in part(folder, role):
            sample = sample_from(record)
            row = by_uid[sample.image_id]
            if (
                row["audit_viewed"]
                or row["quarantined"]
                or row["official_holdout"]
                or row["sha256"] != sample.sha256
                or row["product_group"] != sample.product_group
            ):
                raise ValueError("分区与公开来源不一致")
            words = words_from(record, row, home)
            regs = propose(sample.image_id, sample.width, sample.height, words)
            samples[sample.image_id] = sample
            entries[sample.image_id] = (
                media_path(folder / role, sample),
                regs,
                min(1.0, len(regs) / 17),
            )
    if len(samples) != sum(split["counts"][role] for role in ROLES):
        raise ValueError("两组保留样本有重叠")
    return split["version"], samples, entries


def credentials(folder):
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    file = folder / "local-auth.json"
    if not file.exists():
        private = dict(
            token=secrets.token_hex(20),
            password=secrets.token_urlsafe(27),
            media=secrets.token_hex(32),
        )
        store_bytes(file, json.dumps(private).encode())
    if file.stat().st_mode & 0o077:
        raise ValueError("访问凭据只允许本机运行用户读取")
    return json.loads(file.read_text())


def _list(client):
    page = 1
    while True:
        response = client.call("GET", "/api/projects/", params={"page": page, "page_size": 50})
        if isinstance(response, list):
            yield from response
            return
        yield from response["results"]
        if not response.get("next"):
            return
        page += 1


def _find_project(client, title):
    matches = [p for p in _list(client) if p["title"] == title]
    if len(matches) > 1:
        raise ValueError("同一分区存在多个标注项目，停止导入")
    if not matches:
        return client.create_project(title)
    project = matches[0]
    info = client.call("GET", f"/api/projects/{int(project['id'])}/")
    if info["label_config"].strip() != CONFIG.strip():
        raise ValueError("平台标注配置变动")
    client.project_id = int(info["id"])
    return client.project_id


def _tasks(client):
    """Reconcile through the public list API. Safe on interruption after a successful import."""
    result = {}
    page = 1
    while True:
        response = client.call(
            "GET",
            "/api/tasks/",
            params={"project": client.project_id, "fields": "all", "page": page, "page_size": 100},
        )
        records = (
            response
            if isinstance(response, list)
            else response.get("tasks", response.get("results", []))
        )
        for item in records:
            if item.get("project") != client.project_id:
                raise ValueError("跨项目任务冲突")
            uid = item["data"]["image_id"]
            if uid in result:
                raise ValueError("平台出现同一图片的多个任务")
            result[uid] = item
        if isinstance(response, list) or len(result) >= response.get(
            "total", response.get("count", len(records))
        ):
            break
        if not records:
            raise ValueError("无法核实项目全部任务")
        page += 1
    return result


@contextmanager
def provision(root, version, samples, entries, *, ls_port=8812, desk_port=8813):
    root = Path(root)
    config = credentials(root)
    secret = bytes.fromhex(config["media"])
    clients = {}
    jobs = {}
    if not version or set(samples) != set(entries):
        raise ValueError("项目和图像身份不符")
    if {s.usage for s in samples.values()} != set(ROLES):
        raise ValueError("验证和测试须独立建项")
    with local_studio(
        root / "local-instance", ls_port, credentials=(config["token"], config["password"])
    ) as admin:
        try:
            for role in ROLES:
                client = Studio(admin.url, config["token"])
                clients[role] = client
                _find_project(client, f"NutriLoop M2 {version[:12]} {role}")
                active = _tasks(client)
                role_ids = {uid for uid, s in samples.items() if s.usage == role}
                if set(active) - role_ids:
                    raise ValueError("存在额外或跨分区任务，禁止继续")
                missing = []
                for uid in sorted(role_ids):
                    photo, regions, score = entries[uid]
                    s = samples[uid]
                    sign = hmac.new(secret, uid.encode(), hashlib.sha256).hexdigest()
                    link = f"http://127.0.0.1:{desk_port}/media/{uid}/{sign}"
                    data = dict(
                        image_id=uid, image=link, source_digest=s.sanitized_sha256, dataset=version
                    )
                    if uid in active:
                        if active[uid]["data"] != data:
                            raise ValueError("平台映射与本机快照不一致")
                    else:
                        task = {"data": data}
                        if regions:
                            task["predictions"] = [
                                dict(
                                    model_version=VERSION,
                                    score=score,
                                    result=encode(regions, s.width, s.height),
                                )
                            ]
                        missing.append(task)
                if missing:
                    client.import_tasks(missing)
                synced = _tasks(client)
                if set(synced) != role_ids:
                    raise ValueError("实际导入的商品和任务集合不一致")
                for uid in role_ids:
                    jobs[uid] = (samples[uid], synced[uid]["id"])
            if len({c.project_id for c in clients.values()}) != 2:
                raise ValueError("两个分区不可共用项目")
            book = Book(root / "actions", version, clients, jobs)
            book.paths = {uid: row[0] for uid, row in entries.items()}
            atomic_json(
                root / "task-map.json",
                {
                    "version": version,
                    "projects": {k: c.project_id for k, c in clients.items()},
                    "tasks": {u: t for u, (_, t) in jobs.items()},
                },
            )
            yield book, secret
        finally:
            for client in clients.values():
                client.http.close()
