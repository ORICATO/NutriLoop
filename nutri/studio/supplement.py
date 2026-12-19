"""Small independent local study. No trial, draft or approval enters training.

Each human's work is a distinct Label Studio task in a separate project. An
outbox is persisted before a POST; the public API must confirm the exact result.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from statistics import mean
from threading import RLock

from nutri.experiment.rounds import freeze_json, read
from nutri.fields.parse import compact
from nutri.handoff.workflow import regions_for
from nutri.studio.client import annotation_hash, digest
from nutri.studio.codec import encode
from nutri.studio.reference import now, truth
from nutri.studio.service import _tasks
from nutri.studio.timing import association_count, check_time, match
from scripts.bundle_contract import require

ACTORS = ("01", "02", "03")


def prefill(result):
    """Map new decisions back to the established editable row/column slots."""
    regions = {r["region_id"]: r for r in result["regions"]}
    proposed = []
    anchors = {}
    used = set()

    def add(uid, new_id, kind, row=None):
        r = regions.get(uid)
        if not r or uid in used or r["kind"] != kind:
            return
        proposed.append(
            dict(r, region_id=new_id, row_id=row, basis_id="basis" if row else None)
        )
        used.add(uid)

    for key in ("table", "basis"):
        hits = [r for r in regions.values() if r["kind"] == key]
        if len(hits) != 1:
            return []
        anchors[key] = hits[0]["region_id"]
        add(anchors[key], key, key)
    for i, f in enumerate([*result["fields"], *result.get("additional_rows", [])], 1):
        links = f["evidence"]
        if not links.get("name"):
            continue
        row = ("r" if i <= 5 else "extra") + str(i)
        add(links["name"], "n" + str(i), "name", row)
        add(links.get("amount"), "a" + str(i), "amount", row)
        add(links.get("reference"), "p" + str(i), "reference_pct", row)
    return proposed


def condition(actor, sample):
    require(
        actor in ACTORS and sample.usage in {"external_check", "timing"},
        "分工或用途不匹配",
    )
    if sample.usage == "external_check":
        return "adjudicate" if actor == "01" else "blind"
    if actor == "01":
        return "reference"
    return (
        "manual"
        if (sample.image_id in ("T01", "T03")) == (actor == "02")
        else "assisted"
    )


def diff_fields(left, right):
    # Human row membership is recovered from submitted evidence, never by model order.
    right = {r.nutrient: r for r in right}
    return [
        a.nutrient
        for a in left
        if any(
            getattr(a, k) != getattr(right[a.nutrient], k)
            for k in ("operator", "value", "unit", "basis", "nrv_percent")
        )
    ]


def counts_for(reference, trial):
    pairs = dict(match(reference, trial))
    good, n = association_count(reference, trial, pairs)
    noname = [
        i
        for i, r in enumerate(reference)
        if r["kind"] in {"amount", "reference_pct", "basis"}
        and r.get("readability") == "readable"
    ]
    return dict(
        reference=len(reference),
        missed=len(reference) - len(pairs),
        extra=len(trial) - len(pairs),
        linked=good,
        rows=n,
        numbers=len(noname),
        number_hits=sum(
            i in pairs
            and compact(reference[i]["text"]) == compact(trial[pairs[i]]["text"])
            for i in noname
        ),
    )


class Study:
    def __init__(self, root, clients, plan):
        self.root = root
        self.clients = clients
        self.plan = plan
        self.mu = RLock()
        require(
            set(clients) == set(ACTORS)
            and len({x.project_id for x in clients.values()}) == 3,
            "须分开三个项目",
        )
        require(
            Counter(item["sample"].usage for item in plan.values())
            == {"external_check": 4, "timing": 4}
            and len({item["sample"].product_group for item in plan.values()}) == 8,
            "计时与外部核验各四款且不能重合",
        )
        for u, item in plan.items():
            s = item["sample"]
            require(
                u == s.image_id
                and s.usage in ("timing", "external_check")
                and (s.usage == "timing" or not item["regions"]),
                "盲标禁止给出任何模型建议",
            )
        self.index = {}
        for a, client in clients.items():
            tasks = _tasks(client)
            require(
                set(tasks) == set(plan)
                and all(t["data"]["actor"] == a for t in tasks.values()),
                "平台人员、任务或范围不符",
            )
            for u, t in tasks.items():
                self.index[a, u] = (t["id"], digest(t["data"]))
        self.batch = digest(
            {
                u: dict(sample=asdict(t["sample"]), hints=t["regions"])
                for u, t in plan.items()
            }
        )
        freeze_json(
            root / "batch.json",
            dict(
                version=self.batch,
                assignments={a: {u: self.index[a, u][0] for u in plan} for a in ACTORS},
            ),
        )

    def path(self, a, u, stage="saved"):
        require(a in ACTORS and u in self.plan, "未知任务")
        return self.root / stage / a / (u + ".json")

    def counts(self):
        return {a: sum(self.path(a, u).is_file() for u in self.plan) for a in ACTORS}

    def pending(self, a):
        require(a in ACTORS, "请选择自己的成员编号")
        eligible = [
            u
            for u in self.plan
            if not self.path(a, u).is_file()
            and (
                a != "01"
                or self.plan[u]["sample"].usage == "timing"
                or all(self.path(b, u).is_file() for b in ("02", "03"))
            )
        ]
        return sorted(
            eligible, key=lambda u: (not u.startswith("P"), digest([self.batch, a, u]))
        )

    def task(self, a, u):
        require(u in self.pending(a), "未到当前任务或已提交")
        item = self.plan[u]
        s = item["sample"]
        mode = condition(a, s)
        regions = item["regions"] if mode == "assisted" else []
        message = ""
        if mode == "adjudicate":
            first, second = (self.read(b, u) for b in ("02", "03"))
            regions = first["regions"]
            delta = diff_fields(
                *[truth(s, regions_for(u, r["regions"])) for r in (first, second)]
            )
            names = dict(
                energy="能量",
                protein="蛋白质",
                fat="脂肪",
                carbohydrate="碳水化合物",
                sodium="钠",
            )
            message = "预载 02 的初稿。" + (
                "两份标注数值不一致，请重点核对" + "、".join(names[k] for k in delta)
                if delta
                else "两人核心数值一致，仍请逐格对照原图、框和附加行。"
            )
        return dict(
            uid=u,
            width=s.width,
            height=s.height,
            condition=mode,
            image=item["image"],
            regions=regions,
            revision=1,
            message=message,
            batch=self.batch,
        )

    def remote(self, a, u):
        key, proof = self.index[a, u]
        t = self.clients[a].task(key)
        require(
            t["project"] == self.clients[a].project_id
            and t["id"] == key
            and digest(t["data"]) == proof,
            "平台任务身份改变",
        )
        return [r for r in t["annotations"] if not r.get("was_cancelled")]

    def read(self, a, u):
        p = self.path(a, u)
        require(p.is_file(), "人工记录未完成")
        receipt = read(p)
        ann = self.remote(a, u)
        require(
            len(ann) == 1
            and ann[0].get("completed_by")
            and ann[0]["task"] == self.index[a, u][0]
            and annotation_hash(ann[0]) == receipt["result_sha"]
            and receipt["batch"] == self.batch
            and receipt["actor"] == a
            and receipt["uid"] == u
            and receipt["signature"]
            == digest({k: v for k, v in receipt.items() if k != "signature"}),
            "平台记录被撤销或存档变动",
        )
        s = self.plan[u]["sample"]
        require(
            ann[0]["result"]
            == encode(regions_for(u, receipt["regions"]), s.width, s.height),
            "已核准稿与平台不同",
        )
        return receipt

    def submit(self, a, body):
        u = body.get("uid")
        saved = self.path(a, u)
        require(
            body.get("operator") == a
            and body.get("confirmed") is True
            and body.get("numbers_confirmed") is True,
            "请由本人核对整表及基准、数字和百分比",
        )
        check_time(body)
        s = self.plan[u]["sample"]
        mode = condition(a, s)
        regs = regions_for(u, body["regions"])
        truth(s, regs)
        encoded = encode(regs, s.width, s.height)
        with self.mu:
            if saved.exists():
                original = self.read(a, u)
                require(
                    digest(original["regions"]) == digest([asdict(r) for r in regs]),
                    "旧记录已锁定，不能覆盖",
                )
                return original
            require(u in self.pending(a), "复核须等两份盲标完成")
            if mode == "adjudicate":
                for b in ("02", "03"):
                    self.read(b, u)
            pending = self.path(a, u, "intent")
            log = dict(
                uid=u,
                actor=a,
                condition=mode,
                regions=[asdict(r) for r in regs],
                batch=self.batch,
                asset=s.sanitized_sha256,
                when=now(),
                time={
                    k: body[k]
                    for k in (
                        "active_ms",
                        "wait_ms",
                        "pause_ms",
                        "total_ms",
                        "pauses",
                        "restores",
                    )
                },
            )
            if pending.exists():
                previous = read(pending)
                require(
                    digest(previous["regions"]) == digest(log["regions"])
                    and previous["batch"] == self.batch,
                    "已存在待同步稿，请恢复原稿重试",
                )
                log = previous
            freeze_json(pending, log)
            rows = self.remote(a, u)
            if not rows:
                self.clients[a].submit(self.index[a, u][0], encoded)
                rows = self.remote(a, u)
            require(
                len(rows) == 1
                and rows[0].get("completed_by")
                and rows[0]["result"] == encoded
                and rows[0]["task"] == self.index[a, u][0],
                "平台回读与提交内容不符",
            )
            receipt = dict(
                log,
                task=self.index[a, u][0],
                project=self.clients[a].project_id,
                result_sha=annotation_hash(rows[0]),
                annotation=rows[0]["id"],
            )
            freeze_json(saved, dict(receipt, signature=digest(receipt)))
            return self.read(a, u)

    def scores(self):
        require(
            all(v == len(self.plan) for v in self.counts().values()),
            "尚未集齐三位成员的记录",
        )
        by = {m: [] for m in ("manual", "assisted")}
        times = {m: [] for m in by}
        mismatch = 0
        both = Counter()
        pairs = []
        ls = []
        for u, item in self.plan.items():
            s = item["sample"]
            first, second, final = (self.read(a, u) for a in ("02", "03", "01"))
            if s.usage == "external_check":
                disagree = diff_fields(
                    *[truth(s, regions_for(u, a["regions"])) for a in (first, second)]
                )
                mismatch += len(disagree)
                both.update(counts_for(first["regions"], second["regions"]))
                ls.append(dict(uid=u, disagree=disagree))
                continue
            pair = {}
            for t in (first, second):
                m = t["condition"]
                sec = t["time"]["active_ms"] / 1000
                c = counts_for(final["regions"], t["regions"])
                times[m].append(sec)
                by[m].append(c)
                pair[m] = dict(seconds=sec, **c)
            pairs.append(dict(uid=u, **pair))
        summary = {}
        for m, rows in by.items():
            tot = sum((Counter(c) for c in rows), Counter())
            summary[m] = dict(**{k: tot[k] for k in rows[0]}, seconds=mean(times[m]))
        return dict(
            batch=self.batch,
            external=dict(
                images=4,
                agreement_fields=20 - mismatch,
                fields=20,
                details=ls,
                one_to_two=dict(both),
            ),
            timing=dict(
                pairs=len(pairs),
                **summary,
                detail=pairs,
                saved_fraction=1 - mean(times["assisted"]) / mean(times["manual"]),
            ),
        )
