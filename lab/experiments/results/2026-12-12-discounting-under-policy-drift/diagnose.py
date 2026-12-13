"""Descriptive diagnostic only. No model, test decisions or regrading. Run as a module from the repo root."""

import json
import sys
from pathlib import Path

from lab.score_memory.bridge import documents, validate_trace
from lab.score_memory.learn import fit, predict
from lab.score_memory.reference import codes, documented
from lab.score_memory.spec import Example


def diagnose(root):
    history = []
    docs = None
    with (root / "l2_rules/episodes.jsonl").open() as f:
        for r in map(json.loads, f):
            if r.get("phase") != "serving":
                continue
            case, act = validate_trace(r["trace"])
            x = case.entries[0][1]
            if x.kind == "lim" and act:
                docs = documents(r["trace"])
                history.append((r["window"], Example(x, act, int(r["reward"]), r["timestamp"])))
    last = max(w for w, _ in history)

    def fit_slice(rows):
        return fit(rows, [documented(e.item, *docs) for e in rows], codes(docs[1]), False, rows[-1].timestamp)

    full = fit_slice([e for _, e in history])
    partial = fit_slice([e for w, e in history if w == last])
    print("All and last-window exceptions:", len(full), len(partial))
    for w in sorted({w for w, _ in history}):
        rows = [e for j, e in history if j == w]
        changed = [e for e in rows if predict(partial, e.item, e.action) != e.action]
        print(
            w + 1,
            "n",
            len(rows),
            "historical approvals displaced",
            sum(e.action == "approve" for e in changed),
            "positive",
            sum(e.reward for e in changed),
            "negative",
            sum(1 - e.reward for e in changed),
        )


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]))
