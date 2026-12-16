"""Diagnostic removal after examining the static-mean control. See NOTES.md."""

import sys
from collections import Counter
from pathlib import Path

from lab.decision_replay.scorer import write_json
from lab.voice_transfer.prepare import read, require


def key(o):
    return tuple(o["raw"][:3])


def record(old, new, report):
    known = {key(o) for f in read(old / "trial/practice.json") for o in f["options"]}
    rows = read(new / "trial/grade/rows.json")
    novel = []
    values = []
    names = Counter()
    hit = Counter()
    coverage = Counter()
    for i, (t, f) in enumerate(zip(rows, read(new / "trial/audit.json"), strict=True)):
        missing = {j for j, o in enumerate(f["options"]) if key(o) not in known}
        novel.append(bool(missing))
        names.update(t["crops"][j] for j in missing)
        coverage[len(missing)] += 1
        choices = {k: report["rankings"][k][i] for k in ("learned", "mean", "static_crop")}
        choices["filtered"] = max(
            (j for j in range(len(f["options"])) if j not in missing), key=lambda j: t["scores"]["learned"][j]
        )
        hit.update({k: int(j in missing) for k, j in choices.items()})
        values.append({k: t["outcomes"][j]["score"] for k, j in choices.items()})
    require(len(rows) == 512 and sum(names.values()) == 5850 - report["seen_rows"], "coverage")
    out = {
        "new_triples": dict(names),
        "menus": dict(coverage),
        "new_choices": dict(hit),
        "filtered_average": sum(row["filtered"] for row in values) / len(rows),
    }
    for a, b in [("mean", "learned"), ("filtered", "learned"), ("mean", "filtered")]:
        for s in [True, False, None]:
            d = [v[a] - v[b] for v, n in zip(values, novel, strict=True) if s is None or n == s]
            out[f"{a}-{b}-novel={s}"] = {
                "n": len(d),
                "better": sum(v > 0 for v in d),
                "worse": sum(v < 0 for v in d),
                "mean": sum(d) / len(d) if d else None,
            }
    return out


if __name__ == "__main__":
    write_json(Path(sys.argv[4]), record(Path(sys.argv[1]), Path(sys.argv[2]), read(Path(sys.argv[3]))))
