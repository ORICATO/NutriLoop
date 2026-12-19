from copy import deepcopy

import pytest
import requests


class Fake:
    project_id = 75

    def __init__(self, tasks):
        self.tasks = deepcopy(tasks)
        self.create = 0
        self.predicted = 0

    def call(self, verb, path, **kw):
        if (verb, path) == ("GET", "/api/tasks/"):
            return deepcopy(self.tasks)
        assert (verb, path) == ("POST", "/api/predictions/")
        body = kw["json"]
        item = next(x for x in self.tasks if x["id"] == body["task"])
        item["predictions"].append(dict(body, id=403))
        self.predicted += 1
        raise requests.Timeout("response lost")

    def task(self, tid):
        return next(deepcopy(x) for x in self.tasks if x["id"] == tid)

    def import_tasks(self, entries):
        self.create += 1
        for x in entries:
            self.tasks.append(
                dict(deepcopy(x), id=1 + len(self.tasks), project=75, annotations=[])
            )
        raise requests.Timeout("response lost")


def samples():
    return [
        dict(
            data=dict(image_id=uid, image="/image/" + uid, asset=uid),
            predictions=[dict(model_version="v2", result=[dict(id=uid)], score=0.5)]
            if uid != "empty"
            else [],
        )
        for uid in ("first", "new", "empty")
    ]


def test_timeout_after_writes_reuses_the_exact_remote_results_and_empty_hints():
    from nutri.studio.recovery import recover

    rows = samples()
    f = Fake(
        [
            dict(
                data=deepcopy(rows[0]["data"]),
                id=1,
                project=75,
                annotations=[],
                predictions=[],
            )
        ]
    )
    report = recover(f, rows)
    assert (
        report["created"] == 2 and report["repaired"] == 1 and report["no_hints"] == 1
    )
    assert report["uncertain_responses"] == 2 and report["verified"] == 3
    again = recover(f, rows)
    assert again["created"] == again["repaired"] == 0
    assert (
        len(f.tasks) == 3
        and f.create == f.predicted == 1
        and f.tasks[-1]["predictions"] == []
    )


@pytest.mark.parametrize(
    "changed",
    [
        dict(data=dict(image_id="first", asset="swapped")),
        dict(annotations=[dict(id=9)]),
        dict(predictions=[dict(model_version="unexpected", result=[])]),
        dict(project=123),
    ],
)
def test_conflicts_block_repairs_before_any_write(changed):
    from nutri.studio.recovery import recover

    rows = samples()
    item = dict(rows[0], id=1, project=75, annotations=[])
    f = Fake([dict(item, **changed)])
    with pytest.raises(ValueError):
        recover(f, rows)
    assert f.predicted == f.create == 0


def test_a_changed_task_or_duplicate_proposal_cannot_be_reimported():
    from nutri.studio.recovery import recover

    rows = samples()
    f = Fake([])
    with pytest.raises(ValueError):
        recover(f, [rows[0], rows[0]])
    with pytest.raises(ValueError):
        recover(f, [dict(rows[0], predictions=rows[0]["predictions"] * 2)])
    assert not f.tasks
