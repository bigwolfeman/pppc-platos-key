"""Build the independent historical text control from the public release. No outcome access at serve."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from lab.portable_rehearsal.lexical import vector

from . import study


def prepare(source, dest):
    # External CSV files are accessed as data only during qualification, not during fitting or choosing.
    from lab.bank_dates.build import HERE, generate
    from lab.decision_replay.scorer import digest

    items, bank = generate(False, source)
    lock = study.read(HERE / "lock.json")["capture"]
    study.require(digest(bank) == lock["bank"], "wrong public bank")
    dest.mkdir(exist_ok=False)
    seen = set()
    files = {}
    for role in ["practice", "audit"]:
        names = [v["prompt"] for v in bank[role][::2]]
        keys = {v.casefold() for v in names}
        study.require(not keys & seen and digest(items[role]) == lock["hashes"][role], "overlap or order")
        seen.update(keys)
        selected = items["gather"][role]
        study.require(
            [{k: t[k] for k in ["intent", "start"]} for t in items[role]] == study.read(study.DATA / f"{role}.json"),
            "order",
        )
        x = np.stack([vector(t) for t in names])[selected]
        p = dest / (role + ".npy")
        np.save(p, x, allow_pickle=False)
        files[role] = study.sha(p)
    (dest / "ready.json").write_text(json.dumps(files, sort_keys=True) + "\n")


def loader(role, small):
    if small:
        return np.stack([vector(f"Synthetic {role} example {i} topic {i % 8}") for i in range(32)])
    d = Path(os.environ["FEATURE_STORE"])
    p = d / (role + ".npy")
    study.require(study.sha(p) == study.read(d / "ready.json")[role], "changed vector bank")
    rows = np.load(p, allow_pickle=False)
    study.require(
        rows.shape == ((1232 if role == "practice" else 3080), 4096) and np.isfinite(rows).all(), "feature coverage"
    )
    return rows


def training(args):
    return study.fit_block(args, loader=loader)


def forecasting(args):
    return study.choose_block(args, loader=loader)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
