"""Label Studio CE public HTTP API. No direct access to any platform store."""

from __future__ import annotations

import json
import time
from hashlib import sha256
from urllib.parse import urlsplit

import requests

from nutri.studio.codec import CONFIG


def digest(obj):
    return sha256(
        json.dumps(
            obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def annotation_hash(annotation):
    return digest({"id": annotation["id"], "result": annotation["result"]})


def approved(task, proof):
    """Match the exact independently reviewed revision. A prediction is never an annotation."""
    if (
        not proof
        or proof.get("decision") != "approved"
        or not proof.get("operator")
        or not proof.get("reviewer")
        or proof["operator"] == proof["reviewer"]
        or proof.get("project_id") != task["project"]
        or proof.get("task_id") != task["id"]
    ):
        raise ValueError("缺少本任务的独立复核")
    matches = [a for a in task.get("annotations", []) if a.get("id") == proof.get("annotation_id")]
    if len(matches) != 1:
        raise ValueError("标注版本缺失")
    row = matches[0]
    if (
        not row.get("completed_by")
        or row.get("was_cancelled")
        or not row.get("result")
        or row.get("task") != task["id"]
        or annotation_hash(row) != proof.get("sha256")
    ):
        raise ValueError("已撤销、空标注或版本已经变化")
    return row


class Studio:
    def __init__(self, url, token, project_id=None, *, reviews=None):
        u = urlsplit(url)
        if (
            u.scheme != "http"
            or u.hostname not in {"127.0.0.1", "localhost"}
            or u.username
            or u.password
            or u.query
            or u.fragment
            or u.path not in ("", "/")
            or not u.port
        ):
            raise ValueError("只允许本机标注平台")
        self.url = url.rstrip("/")
        self.project_id = project_id
        self.reviews = reviews or {}
        self.http = requests.Session()
        self.http.trust_env = False
        self.http.headers.update({"Authorization": "Token " + token})

    def call(self, method, endpoint, **options):
        if not endpoint.startswith("/api/"):
            raise ValueError("公开 API 路径无效")
        r = self.http.request(
            method,
            self.url + endpoint,
            timeout=options.pop("timeout", (6, 75)),
            allow_redirects=False,
            **options,
        )
        if not 200 <= r.status_code < 300:
            # Bodies and URLs can contain private task data. Never print them to the console.
            raise RuntimeError(f"Label Studio {method} {endpoint} HTTP {r.status_code}")
        return r.json() if r.content else None

    def project_ready(self):
        """One short, authenticated check for a read-only UI refresh, without listing tasks."""
        row = self.call("GET", f"/api/projects/{int(self.project_id)}/", timeout=(0.5, 1.0))
        return row.get("id") == self.project_id

    def create_project(self, title):
        result = self.call("POST", "/api/projects/", json={"title": title, "label_config": CONFIG})
        self.project_id = int(result["id"])
        return self.project_id

    def import_tasks(self, items) -> list[int]:
        if not items or not self.project_id:
            raise ValueError("空任务或无项目")
        keys = [item["data"]["image_id"] for item in items]
        if len(set(keys)) != len(keys):
            raise ValueError("同批任务重复")
        data = self.call(
            "POST",
            f"/api/projects/{int(self.project_id)}/import",
            params={"return_task_ids": "true", "commit_to_project": "true"},
            json=items,
        )
        # Some editions enqueue the import. Only return IDs once the public API confirms them.
        if data.get("import") and not data.get("task_ids"):
            import_id = int(data["import"])
            for _ in range(60):
                data = self.call("GET", f"/api/projects/{self.project_id}/imports/{import_id}")
                if data.get("task_ids") or data.get("status") == "failed":
                    break
                time.sleep(0.5)
        ids = [int(t) for t in data.get("task_ids", [])]
        if len(set(ids)) != len(items) or len(ids) != len(items):
            raise ValueError("平台未确认所有任务编号")
        return ids

    def task(self, task_id):
        row = self.call("GET", f"/api/tasks/{int(task_id)}/")
        if row.get("project") != self.project_id:
            raise ValueError("任务来自其他项目")
        return row

    def submit(self, task_id, results):
        return self.call(
            "POST", f"/api/tasks/{int(task_id)}/annotations/", json={"result": results}
        )

    def revise(self, annotation_id, results):
        return self.call(
            "PATCH", f"/api/annotations/{int(annotation_id)}/", json={"result": results}
        )

    def export_tasks(self, project_id):
        if project_id != self.project_id:
            raise ValueError("导出项目不匹配")
        records = self.call(
            "GET",
            f"/api/projects/{int(project_id)}/export",
            params={"exportType": "JSON", "download_all_tasks": "true"},
        )
        if not isinstance(records, list) or any(t.get("project") != project_id for t in records):
            raise ValueError("平台未返回预期的任务列表")
        return records

    def export_reviewed(self, project_id) -> list[dict]:
        output = []
        for task in self.export_tasks(project_id):
            proof = self.reviews.get(task["id"])
            if proof is not None:
                output.append(
                    dict(
                        data=task["data"],
                        project_id=project_id,
                        task_id=task["id"],
                        annotation=approved(task, proof),
                        proof=proof,
                    )
                )
        if {r["task_id"] for r in output} != set(self.reviews):
            raise ValueError("复核记录和平台任务集合不一致")
        return output
