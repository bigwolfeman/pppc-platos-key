"""Only the local controller joins examiner data. Run `freeze` before `grade`, never on a model worker."""

import sys
from pathlib import Path

from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

from . import banking, farm, join, run, score
from .data import HERE, parse


def verify(root):
    prior = None
    out = root / "field_views"
    for mode in ("smoke", "write", "read", "multi"):
        p = out / mode
        m = read(p / "manifest.json")
        require(
            m == read(root / (mode + "-seal.json"))
            and m["mode"] == mode
            and m["passed"]
            and m["source"] == run.source()
            and m["git"] == (root / "sha").read_text().strip()
            and m["parent"] == run.BASE,
            "stage",
        )
        require(m.get("previous") == prior and all(sha(p / n) == h for n, h in m["files"].items()), "manifest")
        if mode != "smoke":
            require(m["weights"] == sha(out / "write/states.pt"), "checkpoint")
        prior = digest(m)
    return prior


def freeze(root):
    head = verify(root)
    out = root / "field_views"
    frozen = join.freeze(
        run.sealed(root, "practice"),
        run.sealed(root, "questions"),
        *[read(out / m / "rows.json") for m in ("write", "read", "multi")],
    )
    record = {"chain": head, "rows": frozen}
    return record


def grade(root, seal):
    record = read(root / "frozen.json")
    require(digest(record) == seal and freeze(root) == record, "unsealed predictions")
    blob = read(root / "official.json")
    require(digest(blob) == read(HERE / "lock.json")["manifest"], "manifest changed")
    manifest = farm._modules()[3].TaskManifest.from_mapping(blob)
    bank = banking.build("ignored/score-memory")
    practice = run.sealed(root, "practice")
    questions = run.sealed(root, "questions")
    for key in ("practice", "questions"):
        require(bank[key] == [r for r in run.sealed(root, key) if r["stream"] != "farm"], "bank inputs")
    _, h = farm._split(manifest)
    current = [
        {"id": r["id"], "t": 20, "stream": "farm", "prompt": r["prompt"], "distinct": r["distinct"]}
        for group in ("d3", "d5")
        for r in farm._rows(h[group])
    ]
    require(current == [r for r in questions if r["stream"] == "farm"], "plan drift")
    path = root / "graded.json"
    require(not path.exists(), "grade already exists")
    truth = farm.evaluate(manifest)
    rows = join.merge(record["rows"], bank["truth"] + truth)
    write_json(path, rows)
    report = score.compare(rows)
    write_json(root / "report.json", report)

    def key(r):
        return tuple(sorted(parse(r["prompt"])[2].values()))

    seen = {key(r) for r in practice if r["stream"] == "farm"}
    write_json(root / "repeated.json", [r["id"] for r in current if key(r) in seen])
    for group in [report["banking"]["hidden"], report["farm"]["d5"]]:
        print(group["contrasts"]["four_one_minus_one_one"])


if __name__ == "__main__":
    root = Path(sys.argv[2])
    mode = sys.argv[1]
    if mode == "freeze":
        record = freeze(root)
        require(not (root / "frozen.json").exists(), "already frozen")
        write_json(root / "frozen.json", record)
        print(digest(record))
    elif mode == "grade":
        grade(root, sys.argv[3])
    else:
        raise ValueError("freeze or grade")
