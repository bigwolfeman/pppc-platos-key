"""See NOTES.md. Only uses archived logits; run with Python 3.12."""

import json
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "experiments/results/2026-12-11-reasons-across-actions/registered"


def rows(k):
    return list(map(json.loads, (P / (k + ".jsonl")).read_text().splitlines()))


def choose(z):
    return z.index(max(z))


def gap(z):
    a, b, _ = sorted(z, reverse=True)
    return a - b


def main():
    for method in ("", "_span", "_tail"):
        for gated in (False, True):
            total = []
            for signal in ("true", "false"):
                c = Counter()
                for row in rows("latent"):
                    a = row["logits"]["neutral"]
                    b = row["logits"][signal + method]
                    y = row["gold"]
                    before = choose(a)
                    after = choose(b) if not gated or gap(b) > gap(a) else before
                    c.update(
                        correct=int(after == y),
                        fixed=int(before != y and after == y),
                        broken=int(before == y and after != y),
                        flip=int(before != after),
                    )
                print(signal + method, "gate", gated, dict(c))
                total.append(c["correct"] - 122)
            good, bad = total
            if good > 0 > bad:
                print("break-even purity", -bad / (good - bad))
    d = rows("feedback")
    for step in ["stay", "old_is_other", "old_is_distractor"]:
        group = [
            r
            for r in d
            if ("stay" if r["step"] == 0 else "old_is_other" if r["past"] == r["other"] else "old_is_distractor")
            == step
        ]
        print(step, len(group))
        for method in ["answer", "which", "why", "rule", "padded", "fact"]:
            print(
                method,
                "correct/copied",
                sum(choose(r["logits"][method]) == r["gold"] for r in group),
                sum(choose(r["logits"][method]) == r["past"] for r in group),
            )
    m = defaultdict(list)
    for r in rows("boundary"):
        if r["side"] in ("high", "low") and r["direction"] != "mixed":
            m[r["family"], r["side"], r["reflected"]].append(r)
    c = Counter()
    for v in m.values():
        assert len(v) == 24 and len({r["gold"] for r in v}) == 1
        ok = [choose(r["logits"]) == r["gold"] for r in v]
        zs = [fsum(r["logits"][i] for r in v) for i in range(3)]
        c.update(
            always=int(all(ok)),
            never=int(not any(ok)),
            mixed=int(any(ok) and not all(ok)),
            pooled=int(choose(zs) == v[0]["gold"]),
            unanimous=int(len({choose(r["logits"]) for r in v}) == 1),
        )
    print(len(m), dict(c))


if __name__ == "__main__":
    main()
