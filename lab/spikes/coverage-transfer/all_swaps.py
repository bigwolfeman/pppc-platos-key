"""All one-exchange assignments on the existing records, per NOTES.md. No encoder execution."""

import itertools
import sys
from pathlib import Path

import numpy as np
from check import checksum, masks, read, require, size_row, source, write_json

from lab.stream_voice.memory import GapMemory


def fit_terms(root):
    rows, assign = source(root)
    missing = read(Path(__file__).with_name("missing.json"))
    xs = []
    ys = []
    for r in rows:
        h = r["id"]
        obs = r["sizes"].copy()
        if h in missing:
            j, size = missing[h]
            obs[str(j)] = size
        xs.append(size_row(r["n"]))
        ys.append([-1000 * obs[str(i)] / r["n"] for i in range(3)])
    x = np.stack(xs)
    y = np.array(ys)
    policies = masks(rows, assign)
    a = np.array(policies["original"][0])
    idx = np.arange(len(a))
    other = 3 - a

    def terms(alt):
        d = x[idx, alt] - x[:, 0]
        z = (y[idx, alt] - y[:, 0]) / 1000
        return d, d[:, :, None] * d[:, None, :], d * z[:, None]

    d, aa, b = terms(a)
    e, cc, g = terms(other)
    require(np.allclose((d * d).sum(1), (e * e).sum(1)), "penalty")
    M = aa.sum(0) + np.eye(d.shape[1]) * np.mean((d * d).sum(1))
    v = b.sum(0)
    refs = {}
    for i, alt in enumerate(policies["swap1"]):
        changed = np.flatnonzero(a != alt)
        j, k = sorted(changed, key=lambda h: a[h])
        refs[(int(j), int(k))] = i
    for alt in [a, *policies["swap1"][:3]]:
        m = GapMemory(51, "reference")
        m.observe_batch([(f[[0, j]], r[[0, j]]) for f, r, j in zip(x, y, alt, strict=True)], verified=True)
        ix = np.flatnonzero(a != alt)
        w = np.linalg.solve(M + (cc - aa)[ix].sum(0), v + (g - b)[ix].sum(0))
        np.testing.assert_allclose(w, m.weights(), atol=1.0e-12)
    return a, M, v, cc - aa, g - b, refs


def outcome(root):
    rows = []
    groups = []
    for name in ["cpython", "django", "go"]:
        seq = (
            read(root / "transfer/trial/grade/rows.json")
            if name == "go"
            else read(root / f"trial/grade/{name}-rows.json")
        )
        for t in seq:
            rows.append(t)
            groups.append(name + "/" + t.get("role", t.get("domain")))
    return (
        np.stack([size_row(t["n"]) for t in rows]),
        np.array([t["sizes"] for t in rows]),
        np.array([t["n"] for t in rows]),
        np.array(groups),
        [t["id"] for t in rows],
    )


def counts(v):
    return {
        "improved": int(sum(v > 0)),
        "tied": int(sum(v == 0)),
        "worse": int(sum(v < 0)),
        "average": float(v.mean()),
        "range": [float(v.min()), float(v.max())],
    }


def run(root):
    a, M, b, dM, db, refs = fit_terms(root)
    x, size, n, group, ids = outcome(root)
    ix = np.arange(len(ids))
    file = root / "coverage/pred.npz"
    require(checksum(file) == read(Path(__file__).with_name("fit.json"))["frozen"], "seal")
    with np.load(file, allow_pickle=False) as q:
        prev = q["picks"]
        idx = {v: i for i, v in enumerate(q["ids"])}
        prev = prev[[idx[h] for h in ids]]
        old = prev[:, 0]
        sample = prev[:, q["labels"] == "swap1"]
        np.testing.assert_array_equal((x @ np.linalg.solve(M, b)).argmax(1), old)
    base = size[ix, old]
    cases = np.array(list(itertools.product(np.flatnonzero(a == 1), np.flatnonzero(a == 2))))
    keys = sorted(set(group))
    m = np.array([group == k for k in keys], dtype="d").T
    weigh = np.c_[m / n[:, None] / m.sum(0), m]
    values = []
    tested = 0
    for start in range(0, len(cases), 256):
        sub = cases[start : start + 256]
        i, j = sub.T
        w = np.linalg.solve(M + dM[i] + dM[j], (b + db[i] + db[j])[..., None])[..., 0]
        scores = (w @ x.reshape(-1, 51).T).reshape(len(sub), -1, 3)
        pick = scores.argmax(2)
        for k, pair in enumerate(sub):
            if tuple(pair) in refs:
                np.testing.assert_array_equal(pick[k], sample[:, refs[tuple(pair)]])
                tested += 1
        values.append((base - size[ix, pick]) @ weigh)
    require(tested == len(refs) == 64, "missing matches")
    s = np.vstack(values)
    K = len(keys)
    return {
        "assignments": len(cases),
        "matched_samples": tested,
        "all_six_improve_fraction": int((s[:, :K] > 0).all(1).sum()),
        "all_six_improve_bytes": int((s[:, K:] > 0).all(1).sum()),
        "results": {k: {"fraction": counts(s[:, j]), "bytes": counts(s[:, K + j])} for j, k in enumerate(keys)},
    }


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    write_json(Path(__file__).with_name("exhaustive.json"), result)
    print(result)
