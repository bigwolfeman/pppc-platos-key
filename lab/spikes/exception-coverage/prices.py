"""Exact expectations under the specified class-conditional verifier, not a new trial."""

import json
from pathlib import Path


def estimate(b, m, f, r, a, c, v):
    attempts = (1 - a) * m + r * b
    return (1 - a) * f - r * b - c * attempts - v * (b + m)


def table(blocks):
    output = {}
    for i, k in enumerate(["balanced", "balanced_noisy", "skew", "skew_noisy"]):
        n = sum(sum(b[i]["all"]) for b in blocks)
        m = sum(sum(b[i]["miss"]) for b in blocks)
        f = sum(b[i]["distinct"][0] for b in blocks)
        b = n - m
        assert n == 78848 and f <= m
        rows = []
        for r, a in [(p, p) for p in [0, 0.05, 0.1, 0.2, 0.3]] + [(0.1, 0), (0, 0.1)]:
            rows.append(
                [
                    r,
                    a,
                    (1 - a) * m + r * b,
                    *[estimate(b, m, g, r, a, 0.25, v) for g, v in [(f, 0), (f, 0.05), (m / 3, 0)]],
                ]
            )
        output[k] = {
            "prior_correct": b,
            "miss": m,
            "possible": f,
            "max_r_at_a_10": [(0.9 * (f - 0.25 * m) - v * n) / (1.25 * b) for v in (0, 0.05)],
            "rows": rows,
        }
    return output


if __name__ == "__main__":
    p = Path(__file__).parent
    r = table(json.loads((p / "ranks.json").read_text()))
    (p / "prices.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r["skew"])
