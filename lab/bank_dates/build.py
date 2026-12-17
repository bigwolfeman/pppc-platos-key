"""Pinned, text-only data read; fit and choice code never receives the hidden topic index."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from lab.deadline.build import public
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import require

HERE = Path(__file__).parent
HASH = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}


def generate(small, path):
    rng = np.random.default_rng(20261711)
    out = {}
    bank = {}
    seen = set()
    out["gather"] = {}
    nt = 8 if small else 77
    shots = 4 if small else 16
    if not small:
        require(all(hashlib.sha256((path / k).read_bytes()).hexdigest() == h for k, h in HASH.items()), "upstream hash")
        with (path / "test.csv").open(newline="") as f:
            seen.update(t["text"].strip() for t in csv.DictReader(f))
        names = json.loads((path / "categories.json").read_text())
        require(len(set(names)) == 77, "intents")
    for role, file, date in [("practice", "train.csv", "2027-02-01"), ("audit", "test.csv", "2028-02-07")]:
        if small:
            cases = [
                (i, f"Synthetic {role} rehearsal service request for group {i} example {j}.")
                for i in range(nt)
                for j in range(4)
            ]
        else:
            with (path / file).open(newline="") as f:
                cases = [(names.index(t["category"]), t["text"].strip()) for t in csv.DictReader(f)]
            require(len(cases) == (10003 if role == "practice" else 3080), "count")
        if role == "practice":
            order = []
            for j in range(nt):
                group = []
                for index in rng.permutation([i for i, (topic, _) in enumerate(cases) if topic == j]):
                    key = cases[index][1]
                    if key not in seen:
                        seen.add(key)
                        group.append(index)
                    if len(group) == shots:
                        break
                order.append(group)
            indices = np.concatenate([rng.permutation(v) for v in np.array(order).T])
            require(len(indices) == nt * shots, "budget")
        else:
            indices = np.random.default_rng(20261712).permutation(len(cases))
            require(np.all(np.bincount([k for k, _ in cases]) == (4 if small else 40)), "test balance")
        tasks = []
        b = []
        unique = {}
        gather = []
        for i in indices:
            topic, text = cases[i]
            require(text.strip() and not re.search(r"@|\d{7,}|https?://", text), "unexpected content")
            gather.append(unique.setdefault(text, len(unique)))
            tasks.append({"start": date, "intent": topic, "source_index": int(i)})
        out["gather"][role] = gather
        for text in unique:
            for prompt in public(text, date)[:2]:
                b.append({"id": digest(prompt), "prompt": prompt})
        out[role] = tasks
        bank[role] = b
    require(not {r["id"] for r in bank["practice"]} & {r["id"] for r in bank["audit"]}, "intersection")
    return out, bank


if __name__ == "__main__":
    root = Path(sys.argv[1])
    src = root / "upstream/banking_data"
    for small, mode in [(True, "smoke"), (False, "trial")]:
        items, bank = generate(small, src)
        p = root / mode
        p.mkdir(exist_ok=False)
        write_json(p / "bank.json", bank)
        for key, t in items.items():
            write_json(p / (key + ".json"), t)
        write_json(
            root / (mode + "-info.json"), {"bank": digest(bank), "hashes": {k: digest(t) for k, t in items.items()}}
        )
