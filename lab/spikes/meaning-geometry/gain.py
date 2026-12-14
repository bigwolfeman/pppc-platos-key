"""Ideal fixed-gain versus suppressed-gain counterfactual. See NOTES.md."""

import json
import sys
from pathlib import Path

from lab.meaning.cases import materials
from lab.voice_transfer.prepare import read


def check(root):
    z = {r["id"]: r for r in read(root / "read/rows.json")}
    truth = materials()["truth"]
    g = read(root / "result.json")["calibrated_gain"]
    out = {}
    for group in ("novel", "familiar", "agree", "other"):
        subset = [t for t in truth if t["group"].startswith(group)]
        rows = []
        for t in subset:
            r = z[t["id"]]
            n, e = r["scores"]["native"]["logits"]
            m = e - n
            change = r["ideal"]["rewrite"]
            lo = m + g["low"] * change
            gated = m + r["ideal"]["gate"]
            real = r["scores"]["gate"]["logits"]
            rows.append(
                (
                    abs(m) > g["threshold"],
                    (lo > 0) != (gated > 0),
                    (lo > 0) == t["gold"],
                    (gated > 0) == t["gold"],
                    (gated > 0) != (real[1] > real[0]),
                )
            )
        out[group] = dict(
            zip(
                ("high_bin", "choices_changed", "fixed_low_correct", "gate_correct", "different_from_live"),
                map(sum, zip(*rows, strict=True)),
                strict=True,
            )
        )
    return out


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), sort_keys=True, indent=2))
