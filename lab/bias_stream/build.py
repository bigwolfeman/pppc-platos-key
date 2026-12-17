"""Reconstruct fresh Banking77 training-only subsplit and raw untagged utterance bank. See PROTOCOL.md."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from lab.bank_dates import build as prior
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import require

HERE = Path(__file__).parent


def generate(small, src):
    if small:
        groups = [
            [(k * 8 + j, f"New one-bit rehearsal group {k} synthetic turn {j}") for j in range(8)] for k in range(8)
        ]
        size = 4
    else:
        data, _ = prior.generate(False, src)
        names = json.loads((src / "categories.json").read_text())
        with (src / "train.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        with (src / "test.csv").open(newline="") as f:
            excluded = {t["text"].strip().casefold() for t in csv.DictReader(f)}
        excluded.update(rows[t["source_index"]]["text"].strip().casefold() for t in data["practice"])
        groups = [[] for _ in names]
        size = 8
        for i, item in enumerate(rows):
            text = item["text"].strip()
            key = text.casefold()
            if not key or key in excluded or re.search(r"@|\d{7,}|https?://", key):
                continue
            excluded.add(key)
            groups[names.index(item["category"])].append((i, text))
    rng = np.random.default_rng(20261721)
    chosen = []
    for k, g in enumerate(groups):
        require(len(g) >= 2 * size, "too few requests")
        chosen.append([(k, *g[i]) for i in rng.permutation(len(g))[: 2 * size]])
    items = {}
    bank = {}
    for role, offset, date in [("practice", 0, "2027-02-01"), ("audit", size, "2028-02-07")]:
        seq = [row for group in chosen for row in group[offset : offset + size]]
        order = rng.permutation(len(seq))
        items[role] = [{"intent": seq[j][0], "source_index": seq[j][1], "start": date} for j in order]
        bank[role] = [{"id": digest(seq[j][2]), "prompt": seq[j][2]} for j in order]
    require(len({r["prompt"].casefold() for rows in bank.values() for r in rows}) == len(groups) * 2 * size, "overlap")
    return items, bank


if __name__ == "__main__":
    root = Path(sys.argv[1])
    src = Path(sys.argv[2])
    for mode in ("smoke", "trial"):
        data, bank = generate(mode == "smoke", src)
        p = root / mode
        p.mkdir(exist_ok=False)
        write_json(p / "bank.json", bank)
        for role, rows in data.items():
            write_json(p / (role + ".json"), rows)
        write_json(
            root / (mode + "-info.json"), {"bank": digest(bank), "hashes": {k: digest(v) for k, v in data.items()}}
        )
