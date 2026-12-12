"""Portable reconstruction for archived scope studies, including single-ULP probability diagnostics.

The original runner still requires exact equality on the scoring machine. Require signed-off
source and row hashes here too, and exact endpoint, CI, action, tie, and numerator equality.
Only derived softmax diagnostics are eligible for floating-point roundoff on other CPUs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from lab.decision_replay.scorer import digest
from lab.latent_scope.analysis import summarize
from lab.latent_scope.run import FAMILIES, SMOKE, inventory, sources


def compare(saved, rebuilt, path=()):
    if type(saved) is not type(rebuilt):
        raise ValueError(f"type mismatch at {path}")
    if isinstance(saved, dict):
        if saved.keys() != rebuilt.keys():
            raise ValueError(f"key mismatch at {path}")
        return sum(compare(saved[k], rebuilt[k], (*path, k)) for k in saved)
    if isinstance(saved, list):
        if len(saved) != len(rebuilt):
            raise ValueError(f"length mismatch at {path}")
        return sum(compare(v, rebuilt[i], (*path, i)) for i, v in enumerate(saved))
    if saved == rebuilt:
        return 0
    if (
        isinstance(saved, float)
        and len(path) >= 2
        and path[-2] == "softmax"
        and path[-1] in ("mean_top_prob", "mean_gold_prob", "sampling_minus_greedy")
        and math.isclose(saved, rebuilt, rel_tol=0, abs_tol=2e-15)
    ):
        print(f"Probability roundoff at {path}: {saved} vs {rebuilt}")
        return 1
    raise ValueError(f"mismatch at {path}")


def verify(folder):
    root = Path(folder)
    result = json.loads((root / "result.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    rows = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    if (
        digest(manifest) != result["manifest_sha256"]
        or sources() != manifest["source"]
        or inventory() != manifest["inventory"]
        or digest(rows) != result["rows_sha256"]
        or result["config"] != manifest["config"]
        or result["git"] != manifest["git"]
    ):
        raise ValueError("invalid provenance or scores")
    families = {"registered": FAMILIES, "smoke": (SMOKE,)}[manifest["config"]["mode"]]
    if {r["family"] for r in rows} != {f.key for f in families}:
        raise ValueError("wrong family set")
    for r in rows:
        oracle = r["scope"] == r["inferred_scope"]
        if r["logits"]["automatic"] != r["logits"]["projection" if oracle else "opposite"]:
            raise ValueError("automatic gate inconsistent with recorded intervention")
    count = compare(result["analysis"], summarize(rows, n_families=len(families)))
    print(f"{len(rows)} rows verified; probability roundoff count: {count}")


if __name__ == "__main__":
    verify(sys.argv[1])
