"""Offline examiner only. Export first season and next separately; never export payoff tables to actor."""

from __future__ import annotations

import sys
from pathlib import Path

from lab.decision_replay.scorer import digest, write_json

from .world import build, provenance


def split(tables, later=False):
    def project(o):
        return {**{k: v for k, v in o.items() if k not in ("day", "future")}, "day": o["future" if later else "day"]}

    return [{**r["world"], "offers": [project(o) for o in r["world"]["offers"]]} for r in tables]


def prepare(out):
    out.mkdir(exist_ok=True, parents=True)
    data = {s: build(s) for s in ("smoke", "calibrate", "audit")}
    now = {s: split(d) for s, d in data.items()}
    later = split(data["audit"], True)
    for key, content in [("examiner", data), ("first", now), ("future", later)]:
        print(key, digest(content))
        write_json(out / (key + ".json"), content)
    write_json(
        out / "lock.json",
        {"provenance": provenance(), "first": digest(now), "future": digest(later), "examiner": digest(data)},
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
