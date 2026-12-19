"""Execute the public ML backend protocol using the actual GPU and timing images.

Inputs contain only signed image identifiers. The callback receives the fixed
media path and image metadata, with no access to operator submissions. Retrying
in reverse order must yield the exact set of original Label Studio results.
"""

from __future__ import annotations

import os
import secrets
import time
from collections import Counter
from contextlib import ExitStack

import requests

from nutri.experiment.rounds import freeze_json, read
from nutri.fields.types import Region
from nutri.service.inference import Engine
from nutri.studio.backend import make_backend, serve
from nutri.studio.client import digest
from nutri.studio.codec import encode
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_results import TIMED
from scripts.m8_study import LAB, generate_hints, prepare

PORT = 8884
ORIGIN = f"http://127.0.0.1:{PORT}"


def compare_outputs(tasks, observed, expected, version):
    keys = [x["data"]["image_id"] for x in tasks]
    require(
        len(keys) == len(observed) == 4 and set(keys) == set(expected) == set(TIMED),
        "只核对四张固定的公开计时图",
    )
    for uid, result in zip(keys, observed, strict=True):
        require(
            result["model_version"] == version
            and digest(result["result"]) == digest(expected[uid]),
            "实时建议与原计时建议不同",
        )
    missing = sum(not p for p in expected.values())
    return dict(
        items=len(keys),
        with_hints=len(keys) - missing,
        no_hints=missing,
        outputs_sha256=digest(expected),
        exact_api_match=True,
    )


def run():
    os.umask(0o077)
    require((LAB / "timing-suggestions.json").is_file(), "原始计时建议缺失")
    reference = read(LAB / "timing-suggestions.json")
    cached = read(ROOT / "evidence/m8/backend.json")
    trial = read(ROOT / "evidence/m8/independent.json")
    require(
        cached["predictions"] == reference["version"]
        and trial["human"]["receipts"] == 24
        and trial["protocol"]["model"] == reference["model"],
        "计时版本不符或人工试验未结束",
    )
    data = prepare()
    expected, service, calls = {}, {}, Counter()
    version = reference["model"] + "-" + reference["parser"]
    with ExitStack() as stack:
        start = time.perf_counter()
        model = stack.enter_context(Engine(reference["model"], home=HOME))
        load_ms = (time.perf_counter() - start) * 1000
        client = stack.enter_context(requests.Session())
        client.trust_env = False
        for uid in TIMED:
            it = data[uid]
            s = it["sample"]
            require(
                s.image_id == uid
                and s.source_id == "off-aws"
                and s.usage == "timing"
                and sha(it["path"]) == s.sanitized_sha256,
                "只允许已复核范围内的公开计时图",
            )

            def live(path, sample=s):
                calls[sample.image_id] += 1
                ans = generate_hints(sample, path, model)
                return [Region(**p) for p in ans["regions"]], 0.0

            service[uid] = (it["path"], live, 0.0)
            expected[uid] = encode(
                [Region(**p) for p in it["regions"]], s.width, s.height
            )
        app = make_backend(
            service,
            version=version,
            secret=secrets.token_bytes(32),
            base=ORIGIN,
            studio_port=PORT + 1,
        )
        rounds = []
        for direction, order in (("forward", TIMED), ("reverse", TIMED[::-1])):
            tasks = [
                dict(data=dict(image_id=u, image=app.state.media_url(u))) for u in order
            ]
            with serve(app, PORT):
                t = time.perf_counter()
                res = client.post(
                    ORIGIN + "/predict",
                    json=dict(tasks=tasks),
                    timeout=(5, 120),
                    allow_redirects=False,
                )
                elapsed = (time.perf_counter() - t) * 1000
                res.raise_for_status()
                rows = res.json()["results"]
                summary = compare_outputs(tasks, rows, expected, version)
                if direction == "forward":
                    require(
                        digest(rows) == cached["output_digest"],
                        "与缓存演练的公开协议返回不一致",
                    )
                rounds.append(dict(direction=direction, batch_ms=elapsed, **summary))
                print(direction, summary, round(elapsed, 2), flush=True)
    require(calls == {u: 2 for u in TIMED}, "实际模型调用数错误")
    record = dict(
        scope="timing_only",
        model=reference["model"],
        suggestions=reference["version"],
        parser=reference["parser"],
        device="gpu",
        load_ms=load_ms,
        orders=rounds,
        cached_digest=cached["output_digest"],
        model_calls=sum(calls.values()),
        human_submissions=0,
        uses_answers=False,
        code=sha(ROOT / "scripts/m8_realtime.py"),
    )
    freeze_json(HOME / "audit/m8/realtime.json", record)


if __name__ == "__main__":
    run()
