"""M8 independent audit. Only anonymous aggregates leave the local working directory.

The public Label Studio API is read-only here. The four phone references have no
training path. Each new observation is written before scoring and reused unchanged.
"""

from __future__ import annotations

import argparse
import fcntl
import os
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from itertools import product
from statistics import mean, median

import numpy as np

from nutri.experiment.rounds import freeze_json, read
from nutri.fields.metrics import score_fields
from nutri.fields.parse import NAMES, compact
from nutri.fields.refine import VERSION, resolve
from nutri.fields.types import Region
from nutri.handoff.workflow import regions_for
from nutri.service.inference import Engine
from nutri.studio.backend import make_backend
from nutri.studio.client import Studio, digest
from nutri.studio.codec import CONFIG
from nutri.studio.reference import now, truth
from nutri.studio.service import _list, _tasks, credentials
from nutri.studio.supplement import ACTORS, Study, condition, counts_for, diff_fields
from nutri.studio.timing import check_time, match
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_desk import BENCH, checked_version
from scripts.m8_intake import INTAKE, load_intake
from scripts.m8_study import LAB, PORT, prepare
from scripts.m8_validation import measure

EXTERNAL = ("P01", "P03", "P05", "P06")
TIMED = ("T01", "T02", "T03", "T04")
AUDIT = HOME / "audit/m8"


def check_assigned_media(data, uid, actor, asset, image):
    require(
        data == dict(image_id=uid, actor=actor, asset=asset, image=image),
        "平台素材、成员或签名链接与原始分工不符",
    )


@contextmanager
def existing_book():
    """Never provision, start, import tasks, submit answers or generate suggestions."""
    for path in (
        LAB / "studio/local-auth.json",
        LAB / "timing-suggestions.json",
        LAB / "human/batch.json",
        *(LAB / "media" / (u + ".png") for u in TIMED),
    ):
        require(path.is_file() and not path.is_symlink(), "请先启动本机分时标注站")
    auth = credentials(LAB / "studio")
    samples = prepare()
    media = make_backend(
        {},
        version="manual-only",
        secret=bytes.fromhex(auth["media"]),
        base=f"http://127.0.0.1:{PORT}",
        studio_port=PORT + 1,
    ).state.media_url
    with ExitStack() as stack:
        clients = {}
        for actor in ACTORS:
            client = Studio(f"http://127.0.0.1:{PORT + 1}", auth["token"])
            stack.callback(client.http.close)
            projects = [
                p
                for p in _list(client)
                if p["title"] == "NutriLoop · M8 independent · " + actor
            ]
            require(len(projects) == 1, "标注项目丢失或重名")
            client.project_id = int(projects[0]["id"])
            meta = client.call("GET", f"/api/projects/{client.project_id}/")
            require(meta["label_config"].strip() == CONFIG.strip(), "标注配置变化")
            clients[actor] = client
        book = Study(LAB / "human", clients, samples)
        for actor, client in clients.items():
            tasks = _tasks(client)
            for u, item in samples.items():
                data = tasks[u]["data"]
                check_assigned_media(
                    data, u, actor, item["sample"].sanitized_sha256, media(u)
                )
                require(
                    book.index[actor, u] == (tasks[u]["id"], digest(data)),
                    "平台任务身份发生变化",
                )
        yield book


def verified(book):
    require(
        set(book.plan) == set((*EXTERNAL, *TIMED))
        and all(n == 8 for n in book.counts().values()),
        "未集齐 24 份人工记录，暂不评分",
    )
    rows = {}
    for u, item in book.plan.items():
        s = item["sample"]
        require(
            (u in EXTERNAL and s.usage == "external_check" and not item["regions"])
            or (u in TIMED and s.usage == "timing"),
            "存在跨用途样本",
        )
        for a in ACTORS:
            row = book.read(a, u)
            require(
                row["condition"] == condition(a, s)
                and row["asset"] == s.sanitized_sha256
                and row["project"] == book.clients[a].project_id
                and row["task"] == book.index[a, u][0],
                "任务身份或条件不符",
            )
            check_time(dict(row["time"], confirmed=True))
            require(
                all(
                    type(row["time"][k]) is int and row["time"][k] >= 0
                    for k in ("pauses", "restores")
                ),
                "暂停或恢复次数不合法",
            )
            truth(s, regions_for(u, row["regions"]))
            rows[a, u] = row
    require(
        len({(r["project"], r["task"], r["annotation"]) for r in rows.values()}) == 24,
        "平台记录重复",
    )
    return rows


def external_refs(book, rows):
    require(
        set(rows) == set(product(ACTORS, book.plan))
        and {u for u, t in book.plan.items() if t["sample"].usage == "external_check"}
        == set(EXTERNAL),
        "外部参考不全或用途变化",
    )
    result = {}
    for u in EXTERNAL:
        item = book.plan[u]
        s = item["sample"]
        require(
            not item["regions"]
            and all(
                rows[a, u]["condition"] == condition(a, s)
                and rows[a, u]["uid"] == u
                and rows[a, u]["actor"] == a
                and rows[a, u]["batch"] == book.batch
                for a in ACTORS
            ),
            "双人稿或最终稿缺失",
        )
        labels = regions_for(u, rows["01", u]["regions"])
        truth(s, labels)
        result[u] = (s, labels)
    require(len({s.product_group for s, _ in result.values()}) == 4, "独立商品重复")
    return result


def ratio(n, d):
    return n / d if d else None


def detail(reference, trial):
    """A missed region stays in both the box and the relevant text denominators."""
    stats = counts_for(reference, trial)
    pairs = dict(match(reference, trial))
    good = 0
    readable = 0
    for role, kind in [
        ("basis", "basis"),
        ("amount", "amount"),
        ("percent", "reference_pct"),
        ("name", "name"),
    ]:
        ids = [
            i
            for i, r in enumerate(reference)
            if r["kind"] == kind and r["readability"] == "readable"
        ]
        hits = sum(
            i in pairs
            and compact(reference[i]["text"]) == compact(trial[pairs[i]]["text"])
            for i in ids
        )
        readable += len(ids)
        good += hits
        stats[role + "_readable"] = len(ids)
        stats[role + "_hits"] = hits
    return dict(**stats, readable=readable, text_hits=good)


def combine(data):
    require(data, "没有参与统计的图")
    totals = Counter()
    for r in data:
        totals.update(r)
    n = totals["reference"] - totals["missed"]
    return dict(
        totals,
        images=len(data),
        matched=n,
        box_f1=ratio(2 * n, 2 * n + totals["missed"] + totals["extra"]),
        miss_rate=ratio(totals["missed"], totals["reference"]),
        text_accuracy=ratio(totals["text_hits"], totals["readable"]),
        number_accuracy=ratio(totals["number_hits"], totals["numbers"]),
        row_accuracy=ratio(totals["linked"], totals["rows"]),
    )


def times(data):
    return dict(
        {
            k.removesuffix("_ms") + "_s": mean(t[k] for t in data) / 1000
            for k in ("active_ms", "wait_ms", "total_ms", "pause_ms")
        },
        median_active_s=median(t["active_ms"] for t in data) / 1000,
        pauses=sum(t["pauses"] for t in data),
        restores=sum(t["restores"] for t in data),
    )


def human_metrics(book, rows):
    refs = external_refs(book, rows)
    agreements = []
    disagreements = Counter()
    for u, (s, _) in refs.items():
        a, b = [rows[k, u]["regions"] for k in ("02", "03")]
        agreements.append(detail(a, b))
        disagreements.update(
            diff_fields(truth(s, regions_for(u, a)), truth(s, regions_for(u, b)))
        )
    stats = {}
    for uid in TIMED:
        ref = rows["01", uid]["regions"]
        pair = {rows[a, uid]["condition"]: rows[a, uid] for a in ("02", "03")}
        require(set(pair) == {"assisted", "manual"}, "计时条件必须成对")
        stats[uid] = {
            m: (detail(ref, r["regions"]), r["time"]) for m, r in pair.items()
        }

    def summary(ids):
        if not ids:
            return None
        return {
            m: dict(
                combine([stats[u][m][0] for u in ids]),
                **times([stats[u][m][1] for u in ids]),
            )
            for m in ("manual", "assisted")
        }

    overall = summary(TIMED)
    m, a = overall["manual"], overall["assisted"]
    no = [u for u in TIMED if not book.plan[u]["regions"]]
    has = [u for u in TIMED if u not in no]
    paired = [
        (stats[u]["manual"][1]["active_ms"], stats[u]["assisted"][1]["active_ms"])
        for u in TIMED
    ]
    # Exactly 4^4 paired draws; descriptive and unstable for a sample of four.
    savings = [
        1 - sum(a for m, a in draw) / sum(m for m, a in draw)
        for draw in product(paired, repeat=4)
    ]
    return dict(
        batch=book.batch,
        receipts=len(rows),
        external=dict(
            images=len(refs),
            agreement_fields=20 - sum(disagreements.values()),
            fields=20,
            disagreements=dict(disagreements),
            blind_agreement=combine(agreements),
            blind_times=times(
                [rows[b, u]["time"] for b in ("02", "03") for u in EXTERNAL]
            ),
            adjudication_times=times([rows["01", u]["time"] for u in EXTERNAL]),
        ),
        timing=dict(
            paired_images=4,
            no_hints=len(no),
            no_hints_subset=summary(no),
            hints_subset=summary(has),
            **overall,
            saved_fraction=1 - a["active_s"] / m["active_s"],
            miss_reduction_pp=100 * (m["miss_rate"] - a["miss_rate"]),
            paired_saved_s=[(m - a) / 1000 for m, a in paired],
            paired_savings_interval=np.percentile(savings, [2.5, 97.5]).tolist(),
            bootstrap_draws=len(savings),
            blind_reference_times=times([rows["01", u]["time"] for u in TIMED]),
            trial_operator_counts={
                m: dict(
                    Counter(
                        rows[b, u]["actor"]
                        for u in TIMED
                        for b in ("02", "03")
                        if rows[b, u]["condition"] == m
                    )
                )
                for m in ("manual", "assisted")
            },
        ),
    )


def extra_counts(expected, predicted, output):
    """Score only additional printed rows, with one-to-one evidence and exact text.

    No NRV on the reference requires no emitted NRV. Screened values cannot
    count as correct merely because the raw crop looked right.
    """
    idx = {r.region_id: r for r in predicted}
    mapping = {
        expected[i].region_id: predicted[j].region_id
        for i, j in match([asdict(r) for r in expected], [asdict(r) for r in predicted])
    }
    result = dict(
        reference_rows=0,
        predicted_rows=len(output.extra),
        matched_names=0,
        exact_rows=0,
    )
    for name in expected:
        if (
            name.kind != "name"
            or NAMES.get(compact(name.text))
            or name.readability != "readable"
        ):
            continue
        result["reference_rows"] += 1
        choices = [
            x
            for x in output.extra
            if name.region_id in mapping
            and x["evidence"].get("name") == mapping[name.region_id]
        ]
        if len(choices) != 1 or compact(name.text) != compact(
            idx[mapping[name.region_id]].text
        ):
            continue
        result["matched_names"] += 1
        item = choices[0]
        cells = {r.kind: r for r in expected if r.row_id == name.row_id}

        def ok(kind, link, status):
            gt = cells.get(kind)
            if not gt:
                return (
                    kind == "reference_pct"
                    and item[status] != "ok"
                    and not item["evidence"].get(link)
                )
            p = idx.get(item["evidence"].get(link))
            return bool(
                p
                and item[status] == "ok"
                and gt.readability == "readable"
                and p.region_id == mapping.get(gt.region_id)
                and compact(gt.text) == compact(p.text)
            )

        if ok("amount", "amount", "status") and ok(
            "reference_pct", "reference", "reference_status"
        ):
            result["exact_rows"] += 1
    return result


def extra_summary(rows):
    data = Counter()
    for row in rows:
        data.update(row)
    return dict(
        data,
        reference_hit_rate=ratio(data["exact_rows"], data["reference_rows"]),
        prediction_hit_rate=ratio(data["exact_rows"], data["predicted_rows"]),
    )


def changes(cases):
    counts = {
        what: dict(retained=0, repaired=0, regressed=0, both_incorrect=0)
        for what in ("amount", "nrv")
    }
    for before, after in zip(cases["baseline"], cases["full"], strict=True):
        original = {x.nutrient: x for x in before[1].fields}
        improved = {x.nutrient: x for x in after[1].fields}
        for expected in before[0]:
            pair = [
                score_fields([p[expected.nutrient]], [expected])
                for p in (original, improved)
            ]
            for what, key in (("amount", "tp"), ("nrv", "nrv_accuracy")):
                old, new = [x[key] == 1 for x in pair]
                state = {
                    (True, True): "retained",
                    (False, True): "repaired",
                    (True, False): "regressed",
                    (False, False): "both_incorrect",
                }[old, new]
                counts[what][state] += 1
    return counts


def compare(refs, predictions, factors, model):
    require(
        set(refs) == set(predictions) == set(factors) == set(EXTERNAL),
        "独立核验必须且只能包含固定的四款商品",
    )
    all_cases = {"baseline": {}, "full": {}}
    extras = []
    for u in EXTERNAL:
        s, gt = refs[u]
        pred = predictions[u]
        require(
            s.usage == "external_check"
            and s.image_id == u
            and pred["model"] == model
            and factors[u]
            and all(r["image_id"] == u for r in pred["regions"]),
            "预测图、模型、成像条件或用途不符",
        )
        boxes = [Region(**r) for r in pred["regions"]]
        for mode in all_cases:
            report = resolve(boxes, mode=mode, raw=pred["raw"])
            all_cases[mode][u] = (truth(s, gt), report, boxes, gt)
            if mode == "full":
                extras.append(extra_counts(gt, boxes, report))
    groups = {}
    for tag in sorted({c for tags in factors.values() for c in tags}):
        groups[tag] = {
            mode: measure([cs[u] for u in EXTERNAL if tag in factors[u]])
            for mode, cs in all_cases.items()
        }
    gathered = {mode: list(cs.values()) for mode, cs in all_cases.items()}
    return dict(
        **{mode: measure(cs) for mode, cs in gathered.items()},
        changes=changes(gathered),
        by_condition=groups,
        extra_rows=extra_summary(extras),
    )


def freeze_once(book, rows, folder):
    """Validate evidence before touching a GPU. Never allow silent reselection on retry."""
    refs = external_refs(book, rows)
    manifest = load_intake()
    selected = {
        r["id"]: r for r in manifest["records"] if r["role"] == "external_check"
    }
    require(set(selected) == set(refs), "补拍用途与复核清单不符")
    for uid, (s, _) in refs.items():
        require(
            s.product_group == selected[uid]["group"]
            and s.sanitized_sha256 == selected[uid]["sanitized_sha256"]
            and book.plan[uid]["path"] == INTAKE / "media" / (uid + ".png")
            and s.source_id == "team_photo",
            "核验原图摘要或商品不一致",
        )
    admission = checked_version(read(BENCH))
    code = {
        f: sha(ROOT / f)
        for f in (
            "scripts/m8_results.py",
            "scripts/m8_validation.py",
            "nutri/fields/refine.py",
            "nutri/fields/layout.py",
            "nutri/fields/parse.py",
            "nutri/fields/metrics.py",
            "nutri/service/inference.py",
            "nutri/studio/reference.py",
            "nutri/studio/supplement.py",
            "nutri/studio/timing.py",
            "scripts/m8_study.py",
        )
    }
    protocol = dict(
        scope="independent_pilot_only",
        batch=book.batch,
        model=admission["models"][0],
        parser=VERSION,
        validation_receipt=sha(BENCH),
        code=code,
        manifest=manifest["version"],
        inputs=list(EXTERNAL),
        record_signature=digest(sorted(r["signature"] for r in rows.values())),
        conditions={u: r["conditions"] for u, r in selected.items()},
        locked_set_accessed=False,
        excludes_training=True,
        reference="01_after_02_and_03",
        selection="before_inference",
        primary="field_f1",
        secondary=[
            "nrv_accuracy",
            "tables_exact",
            "false_positives",
            "coverage",
            "extra_rows",
        ],
    )
    freeze_json(folder / "design.json", protocol)
    return protocol, refs


def observations(book, folder, protocol):
    model = protocol["model"]
    policy = digest(protocol)
    predicted = {}
    with ExitStack() as stack:
        engine = None
        for uid in EXTERNAL:
            path = folder / (uid + ".json")
            asset = book.plan[uid]["sample"].sanitized_sha256
            if not path.is_file():
                if engine is None:
                    engine = stack.enter_context(Engine(model, home=HOME))
                image = book.plan[uid]["path"]
                require(sha(image) == asset, "补拍图片被替换")
                snap = engine.recognize(image, uid)
                require(
                    snap["model"] == model and snap["device"] == "gpu",
                    "核验模型或设备不符",
                )
                row = dict(
                    uid=uid, policy=policy, asset=asset, when=now(), snapshot=snap
                )
                freeze_json(path, dict(row, signature=digest(row)))
            row = read(path)
            require(
                row["uid"] == uid
                and row["policy"] == policy
                and row["asset"] == asset
                and row["signature"]
                == digest({k: v for k, v in row.items() if k != "signature"}),
                "核验快照不匹配",
            )
            predicted[uid] = row["snapshot"]
    return predicted


def run(book):
    rows = verified(book)
    folder = LAB / "independent"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / "score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, refs = freeze_once(book, rows, folder)
        people = human_metrics(book, rows)
        pred = observations(book, folder, protocol)
        external = compare(refs, pred, protocol["conditions"], protocol["model"])
        require(verified(book) == rows, "标注在评估时发生变化")
        report = dict(
            protocol=protocol,
            observations_sha256=digest(pred),
            human=people,
            external=external,
        )
        freeze_json(AUDIT / "independent.json", report)
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--score",
        action="store_true",
        help="核验齐备的提交，冻结输入并进行一次 GPU 外部评估",
    )
    args = p.parse_args()
    os.umask(0o077)
    with existing_book() as book:
        print("M8", book.batch[:12], book.counts(), flush=True)
        if args.score:
            out = run(book)
            print(
                "paired",
                out["human"]["timing"]["paired_images"],
                "field_f1",
                {k: out["external"][k]["field_f1"] for k in ("baseline", "full")},
            )


if __name__ == "__main__":
    main()
