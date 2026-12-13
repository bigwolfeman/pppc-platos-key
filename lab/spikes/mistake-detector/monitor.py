"""Trusted controller CLI, one JSON object on stdin. Never pass untrusted model output through as an event."""

import argparse
import json
import sys
from pathlib import Path

from detector import Detector, Finding, Key
from patch_watch import after_patch, before_patch
from pytest_probe import read_report


def report(ref):
    return read_report(ref["path"], ref["exit"])


def dispatch(db, op, item):
    if op == "queue":
        return db.queue()
    if op == "begin":
        receipt, prior = db.begin(Key(**item["key"]), **item["decision"])
        return {"receipt": receipt, "prior": prior}
    if op == "observe":
        return db.observe(item["receipt"], Finding(**item["finding"]))
    if op == "inspect":
        return db.inspect(item["receipt"])
    if op == "retract":
        db.retract(item["receipt"], item["reason"])
        return db.inspect(item["receipt"])
    key = Key(**item["key"])
    baseline = report(item["baseline"])
    if op == "before-patch":
        tickets, priority = before_patch(db, key, item["block"], item["artifact"], baseline, item.get("features", {}))
        return {"tickets": tickets, "priority": priority}
    if op == "after-patch":
        alternative = tuple(map(report, item["alternative"])) if "alternative" in item else None
        return after_patch(
            db,
            key,
            item["tickets"],
            item["artifact"],
            item["evidence"],
            baseline,
            report(item["after"]),
            report(item["repeat"]),
            alternative=alternative,
        )
    raise ValueError("unknown event")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "event", choices=["begin", "observe", "queue", "inspect", "retract", "before-patch", "after-patch"]
    )
    args = parser.parse_args()
    item = {} if args.event == "queue" else json.load(sys.stdin)
    with Detector(args.database) as watch:
        result = dispatch(watch, args.event, item)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
