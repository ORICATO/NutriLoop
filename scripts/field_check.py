"""Tiny, fully synthetic and replayable diagnostic. Never read a dataset or model."""

from dataclasses import replace

from nutri.fields.compare import normalized_mass, per_100g
from nutri.fields.fixtures import synthetic
from nutri.fields.metrics import score_fields, score_text
from nutri.fields.parse import parse
from nutri.train.supervise import atomic_json
from scripts.assets import HOME


def run_examples():
    regions = synthetic()
    reference = parse(regions)
    indexed = {r.region_id: r for r in regions}
    # Keep text and region identities fixed. Move exactly two quantity boxes.
    exchange = {"a2": "a3", "a3": "a2"}
    different = [
        replace(r, box=indexed[exchange[r.region_id]].box) if r.region_id in exchange else r
        for r in regions
    ]

    def readings(items):
        return {r.region_id: r.text for r in items if r.kind != "table"}

    def changed(key, text):
        return parse([replace(r, text=text) if r.region_id == key else r for r in regions])

    return dict(
        source="synthetic",
        training_eligible=False,
        baseline=score_fields(reference, reference),
        swapped={
            "fields": score_fields(parse(different), reference),
            "text": score_text(readings(different), readings(regions)),
        },
        per_100g=str(per_100g("2.1", "25")),
        volume_as_mass=normalized_mass(changed("b", "每100毫升")[1]),
        invalid_unit=changed("a1", "1071干焦(kJ)")[0].as_record(),
        rows=[f.as_record() for f in reference],
    )


if __name__ == "__main__":
    report = run_examples()
    atomic_json(HOME / "audit/synthetic-fields.json", report)
    print(
        "Synthetic-only",
        report["baseline"]["f1"],
        "->",
        report["swapped"]["fields"]["f1"],
        "OCR",
        report["swapped"]["text"]["accuracy"],
    )
