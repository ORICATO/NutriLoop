"""No service writes on bad input, disallowed origin or a stale deployment ID."""


def test_api_through_public_routes_keeps_request_history_and_rejects_stale_writes(tmp_path):
    from fastapi.testclient import TestClient
    from test_feedback import photo, prediction, queue_case
    from test_release import row

    from nutri.release.deploy import Deployments
    from nutri.service.api import make_app

    db, _ = queue_case(tmp_path / "queue")

    class R:
        initial = "old"
        limits = {}
        public_benchmark = {}

        def get(self, key):
            if key not in ("old", "good", "bad", "broken"):
                raise ValueError("未知版本")
            return row(key)

        def list(self):
            return [self.get("old"), self.get("good")]

        def metrics(self, key):
            return dict(seed=43)

        def decision(self, key, against):
            self.get(key)
            return dict(passed=key != "bad", reasons=["invalid"] if key == "bad" else [])

        def create(self, key):
            class Runner:
                def __call__(self, *args):
                    return prediction(key)

                def warm(self):
                    if key == "broken":
                        raise RuntimeError("private path must not leak")

                def close(self):
                    pass

            return Runner()

    mgr = Deployments(tmp_path / "deploy", R())
    url = "http://127.0.0.1:8811"
    with TestClient(make_app(db, mgr, {}, blocked=set()), base_url=url) as client:
        r = client.get("/api/models")
        assert r.status_code == 200
        first = r.json()["active"]["id"]
        body = dict(model_id="good", expected_id=first)
        assert client.post("/api/deploy", json=body).status_code == 403
        client.headers["Origin"] = url
        rec = client.post("/api/recognize", files={"file": ("x.png", photo())}).json()
        assert rec["model"] == "old" and rec["deployment_id"] == first
        for data, code in [
            (dict(body, model_id="bad"), 422),
            (dict(body, model_id="broken"), 503),
            (dict(body, model_id="outside"), 422),
            (dict(body, scores={}), 422),
            (dict(body, expected_id="stale"), 409),
        ]:
            res = client.post("/api/deploy", json=data)
            assert res.status_code == code and "private path" not in res.text
            assert mgr.deployment_id == first
        deployed = client.post("/api/deploy", json=body).json()
        assert deployed["model"] == "good" and client.get("/api/status").json()["model"] == "good"
        post = client.post("/api/recognize", files={"file": ("x.png", photo())}).json()
        assert post["model"] == "good" and post["deployment_id"] == deployed["id"]
        assert client.post("/api/rollback", json={"expected_id": first}).status_code == 409
        assert (
            client.post("/api/rollback", json={"expected_id": deployed["id"]}).json()["model"]
            == "old"
        )
        assert client.get("/api/requests/" + post["request_id"]).json() == post
        assert client.get("/api/requests/" + rec["request_id"]).json() == rec
    mgr.close()
