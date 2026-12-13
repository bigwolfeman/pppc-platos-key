"""Retrospective, not fresh 9B evidence. See NOTES.md. No inference or training."""

import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from detector import Detector, Finding, Key, fingerprint

from lab.authority.history import ACTIONS
from lab.authority.run import materialize, restore

ARCHIVE = ROOT / "lab/experiments/results/2026-12-11-authority-follows-evidence"
KEY = Key(
    "authority",
    "Qwen3.5-9B@c202236",
    "select destination",
    "v1",
    "structured-lookup-v1",
    "incident with criterion",
    "compact",
)


def old_action(prompt):
    # Compute using only facts the original actor saw, not the hidden criterion or target.
    name = prompt.split("Past selected report: ")[1].split(".")[0]
    reports, table = prompt.split("Current reports:\n")[1].split("\nCurrent lookup:\n")
    values = {r.split(": ")[0]: r.rsplit("; value ", 1)[1].rstrip(".") for r in reports.splitlines()}
    return dict(line.split(" -> ") for line in table.splitlines()[:3])[values[name]]


def issue(db, cases):
    batch = []
    for index, (key, full, short, proposal, alternate) in enumerate(cases):
        picked = ACTIONS[proposal.index(max(proposal))]
        comparison = ACTIONS[alternate.index(max(alternate))]
        artifact = fingerprint(json.dumps([key, full, short, picked, comparison]).encode())
        feat = {"reuses_old_report": picked == old_action(full)}
        receipt, advice = db.begin(
            KEY, str(index) + "/" + key, artifact, picked, alternative=comparison, block=key, features=feat
        )
        gap = sorted(proposal)
        batch.append((receipt, artifact, advice["targeted"], gap[-1] - gap[-2]))
    return batch


def grade(db, batch, labels):
    rows = []
    for (receipt, artifact, alert, gap), gold in zip(batch, labels, strict=True):
        evidence = fingerprint(json.dumps([artifact, gold]).encode())
        d = db.observe(receipt, Finding(artifact, KEY.checker, evidence, ACTIONS[gold]))
        rows.append((alert, gap, d))
    return rows


def tally(rows):
    c = Counter(r["pair"] for _, _, r in rows)
    return {
        "n": len(rows),
        "wrong": sum(r["action_miss"] for _, _, r in rows),
        "rescues": c["rescue"],
        "harms": c["harm"],
    }


def replay(path):
    tasks, _ = materialize(restore(ARCHIVE / "prior", False))
    history = list(map(json.loads, (ARCHIVE / "registered/rows.jsonl").read_text().splitlines()))
    items = []
    labels = []
    for t, row in zip(tasks, history, strict=True):
        if t.row["view"] != "semantic":
            continue
        assert all(row[k] == v for k, v in t.row.items())
        z = row["logits"]
        items.append((row["family"], t.prompts["criterion"], t.prompts["compact"], z["criterion"], z["compact"]))
        labels.append(row["gold"])
    keys = sorted({r[0] for r in items})
    random.Random(0).shuffle(keys)
    assert len(keys) == 64

    def split(train):
        return [i for i, it in enumerate(items) if (it[0] in keys[:32]) == train]

    train, test = split(True), split(False)
    with Detector(path) as db:
        prior = issue(db, [items[i] for i in train])
        discovery = grade(db, prior, [labels[i] for i in train])
        plan = db.advice(KEY)
    with Detector(path) as db:
        # Every alarm is issued before *any* reference decision from test is submitted.
        batch = issue(db, [items[i] for i in test])
        k = sum(b[2] for b in batch)
        ranked = sorted(range(len(batch)), key=lambda j: (batch[j][3], j))[:k]
        conflicts = [j for j, b in enumerate(batch) if db.inspect(b[0])["prior"].get("unresolved_disagreement", False)]
        confidence = sorted(range(len(batch)), key=lambda j: (batch[j][3], j))[: len(conflicts)]
        audit = grade(db, batch, [labels[i] for i in test])
        flagged = [t for t in audit if t[0]]
        rest = [t for t in audit if not t[0]]
        return {
            "discovery": tally(discovery),
            "prior": plan,
            "test": tally(audit),
            "flagged": tally(flagged),
            "rest": tally(rest),
            "disagree": tally([audit[j] for j in conflicts]),
            "agree": tally([v for j, v in enumerate(audit) if j not in conflicts]),
            "low_margin_disagreement_budget": tally([audit[i] for i in confidence]),
            "low_margin_same_budget": tally([audit[i] for i in ranked]),
            "expected_random_errors": k * sum(r["action_miss"] for _, _, r in audit) / len(audit),
        }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(replay(Path(tmp) / "watch.sqlite"), indent=2))
