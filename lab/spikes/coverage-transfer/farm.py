"""Feasible rival exchanges on Farm. See NOTES.md. No new execution or model training on audit labels."""

import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import write_json
from lab.farm_search.run import filehash
from lab.farm_voice import offline
from lab.voice_transfer.prepare import read, require

HERE = Path(__file__).parent


def allocations(train):
    names = [o["crop"] for f in train for o in f["options"]]
    order = []
    start = 0
    for f in train:
        opts = f["options"]
        order.append(
            sorted(range(start, start + len(opts)), key=lambda i, opts=opts, start=start: -opts[i - start]["prior"])
        )
        start += len(opts)
    anchors = np.array([o[0] for o in order])
    runner = np.array([o[1] for o in order])
    eligible = [{names[i]: i for i in o[1:]} for o in order]
    freq = Counter(names[k] for k in runner)
    calls = [("runner", runner)]
    for i, j in combinations(range(len(train)), 2):
        a, b = names[runner[i]], names[runner[j]]
        if train[i]["task"] == train[j]["task"] or a == b or a not in eligible[j] or b not in eligible[i]:
            continue
        alt = runner.copy()
        alt[i] = eligible[i][b]
        alt[j] = eligible[j][a]
        require(Counter(names[k] for k in alt) == freq, "counts")
        calls.append(("swap", alt))
    for kind in ["random", "coverage"]:
        for seed in range(32):
            rng = np.random.default_rng(seed)
            hist = Counter()
            picks = []
            for o in order:
                a = names[o[0]]
                candidates = o[1:]
                if kind == "coverage":
                    least = min(hist[a, names[k]] for k in candidates)
                    candidates = [k for k in candidates if hist[a, names[k]] == least]
                j = int(rng.choice(candidates))
                picks.append(j)
                hist[a, names[j]] += 1
            calls.append((kind, np.array(picks)))
    sizes = [len({(names[i], names[j]) for i, j in zip(anchors, alt, strict=True)}) for _, alt in calls]
    return anchors, calls, sizes


def freeze(base, out):
    trial = base / "trial"
    src = base / "gpujob/farm_voice/capture"
    m = read(src / "manifest.json")
    info = read(offline.HERE / "lock.json")["capture"]
    require(m == read(base / "gpujob/capture-seal.json"), "features")
    train, p = offline.features(trial, info, "practice", src, m)
    test, q = offline.features(trial, info, "audit", src, m)
    anchors, calls, sizes = allocations(train)
    x = p["context"].astype("d")
    z = q["context"].astype("d")
    G = x @ x.T
    H = z @ x.T
    fb = offline.load_role(trial, info, "feedback")
    u = np.array([item["profit"] for f in train for item in fb[f["id"]]])
    original = read(HERE.parent / "one-more-action/choices.json")
    ids = [f["task"] for f in test]
    require(ids == original["ids"], "audit order")
    splits = np.cumsum([len(t["options"]) for t in test])[:-1]
    record = {"ids": ids, "arms": [k for k, _ in calls], "coverage": sizes}
    for mode in ("sign", "gap"):
        preds = []
        ri = 0
        for index, (k, b) in enumerate(calls):
            take = (u[b] != u[anchors]) if mode == "sign" else np.ones(len(b), bool)
            i = anchors[take]
            j = b[take]
            r = u[j] - u[i]
            y = np.sign(r) if mode == "sign" else r / 1000
            gram = G[np.ix_(j, j)] + G[np.ix_(i, i)] - G[np.ix_(i, j)] - G[np.ix_(j, i)]
            s = np.trace(gram) / len(i)
            coeff = np.linalg.solve(gram + s * np.eye(len(i)), y)
            values = (H[:, j] - H[:, i]) @ coeff
            if index < 3 or k in ("random", "coverage"):
                d = x[j] - x[i]
                w = d.T @ np.linalg.solve(d @ d.T + np.eye(len(i)) * np.sum(d * d) / len(i), y)
                np.testing.assert_allclose(z @ w, values, atol=1.0e-7, rtol=1.0e-7)
            picks = [int(np.argmax(v)) for v in np.split(values, splits)]
            if mode == "sign" and k in ("random", "runner"):
                require(picks == original["variants"][k][ri]["choices"], "original mismatch")
                ri += int(k == "random")
            preds.append(picks)
        record[mode] = preds
    write_json(out, record)
    print(filehash(out))


def grade(base, out, h):
    require(filehash(out) == h, "unsealed")
    v = read(out)
    rows = read(base / "trial/rows.json")
    require(v["ids"] == [r["id"] for r in rows], "ids")
    result = {}
    for d in (3, 5):
        for mode in ["sign", "gap"]:
            tab = {}
            values = np.array(
                [
                    [t["outcomes"][j]["score"] for t, j in zip(rows, p, strict=True) if t["difficulty"] == d]
                    for p in v[mode]
                ]
            )
            for name in ["runner", "swap", "random", "coverage"]:
                ix = np.array(v["arms"]) == name
                u = values[ix]
                if len(u) == 0:
                    tab[name] = {"n": 0, "score": None, "reason": "no feasible assignments"}
                    continue
                delta = (u - values[0]).mean(1)
                tab[name] = {
                    "n": len(u),
                    "score": float(u.mean()),
                    "ordered_pairs": float(np.mean(np.array(v["coverage"])[ix])),
                    "mean_change": float(delta.mean()),
                    "better": int(sum(delta > 0)),
                    "tied": int(sum(delta == 0)),
                    "worse": int(sum(delta < 0)),
                    "range": [float(delta.min()), float(delta.max())],
                }
            result[f"d{d}_{mode}"] = tab
            print(
                d,
                mode,
                [
                    (k, r["n"], round(r["score"], 6), r["better"], r["worse"], round(r["ordered_pairs"], 1))
                    for k, r in tab.items()
                    if r["n"]
                ],
            )
    write_json(HERE / "farm.json", result)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        grade(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
