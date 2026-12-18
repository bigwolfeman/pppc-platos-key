"""Repackage previously verified public states for the portable protocol; no LM or reward calls."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

LAB = Path(__file__).resolve().parents[1]
REF = LAB / "experiments/results/2026-12-17-public-intent-transfer"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, allow_nan=False).encode()).hexdigest()


def export(source, pilot, dest):
    seal = read(REF / "capture-seal.json")
    lock = read(LAB / "bank_dates/lock.json")["capture"]
    old = read(LAB / "bias_stream/lock.json")["capture"]
    assert seal["bank"] == lock["bank"]
    a = read(source / "trial/bank.json")
    b = read(pilot / "trial/bank.json")
    assert digest(a) == lock["bank"] and digest(b) == old["bank"]
    gather = read(source / "trial/gather.json")
    assert digest(gather) == lock["hashes"]["gather"]
    seen = {v["prompt"].strip().casefold() for vs in b.values() for v in vs}
    files = {}
    dest.mkdir(exist_ok=False)
    for role, n in [("practice", 1232), ("audit", 3080)]:
        texts = {v["prompt"].strip().casefold() for v in a[role][::2]}
        assert not seen & texts
        seen.update(texts)
        rows = read(source / f"trial/{role}.json")
        assert len(gather[role]) == len(rows) == n and digest(rows) == lock["hashes"][role]
        assert all(set(t) == {"source_index", "intent", "start"} for t in rows)
        src = source / "gpujob/farm_voice/capture" / (role + ".pt")
        assert sha(src) == seal["files"][src.name]
        x = torch.load(src, map_location="cpu", weights_only=True)["x"][::2, 3]
        assert x.dtype == torch.bfloat16 and torch.isfinite(x).all() and x.shape == (len(a[role]) // 2, 4096)
        data = x.view(torch.uint16).numpy()[gather[role]]
        assert data.shape == (n, 4096)
        for start in range(0, n, 768):
            path = dest / f"{role}-{start:04}.npz"
            part = data[start : start + 768]
            np.savez_compressed(path, bf16=part)
            np.testing.assert_array_equal(np.load(path, allow_pickle=False)["bf16"], part)
            files[path.name] = sha(path)
        # Evaluator metadata only, no raw release text or source row numbers.
        path = dest / (role + ".json")
        path.write_text(
            json.dumps([{"intent": r["intent"], "start": r["start"]} for r in rows], separators=(",", ":")) + "\n"
        )
        files[path.name] = sha(path)
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "source": "https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data",
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "attribution": "Casanueva et al., 2020. https://arxiv.org/abs/2003.04807",
                "origin": seal["git"],
                "parent": seal["parent"],
                "bank": seal["bank"],
                "disjoint_from": old["bank"],
                "representation": "Selected BF16 pre-head raw view; gather restored all rows. Synthetic workspace policy. No source text.",
                "files": files,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    export(*(Path(v) for v in sys.argv[1:]))
