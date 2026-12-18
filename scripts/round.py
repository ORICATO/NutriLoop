"""Explicit M4 phase commands. No assignment, training or label export on import."""

from __future__ import annotations

import argparse
import json
import os

from nutri.experiment.rounds import predict, run_round


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("round", type=int, choices=[1, 2, 3])
    p.add_argument(
        "phase",
        choices=[
            "predict",
            "sheets",
            "ai-coarse",
            "coarse",
            "select",
            "prepare",
            "check",
            "drafts",
            "revise",
            "review",
            "train",
            "validate",
            "status",
        ],
    )
    c = p.parse_args()
    if c.phase == "predict":
        predict(c.round)
        return
    if c.phase == "sheets":
        from nutri.experiment.contact import sheets

        result = sheets(c.round)
    elif c.phase == "prepare":
        from nutri.experiment.assist import prepare

        result = {"proposed": prepare(c.round)}
    elif c.phase == "check":
        from nutri.experiment.assist import validate_drafts

        result = {"checked": validate_drafts(c.round)}
    elif c.phase == "ai-coarse":
        from nutri.experiment.signals import ai_votes

        result = ai_votes(c.round)
    elif c.phase == "coarse":
        from nutri.experiment.triage import serve_coarse

        return serve_coarse(c.round)
    elif c.phase == "drafts":
        from nutri.experiment.review import serve_drafts

        return serve_drafts(c.round)
    elif c.phase == "revise":
        from nutri.experiment.review import revise

        result = revise(c.round)
    elif c.phase == "status":
        from nutri.experiment.ledger import status

        result = status(c.round)
    else:
        result = run_round(c.round, c.phase)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
