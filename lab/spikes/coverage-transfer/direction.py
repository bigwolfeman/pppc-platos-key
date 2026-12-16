"""Normalized feature coverage, archive replay only. Pseudocode: NOTES.md."""

import sys
from pathlib import Path

import numpy as np

from lab.codec_transfer.run import checksum, read, require, size_row, write_json
from lab.farm_voice import offline
from lab.one_dream.learn import ridge

HERE = Path(__file__).parent


def choose(events):
    # Express (I + sum qq')^-1 as I - VV'. Only previous comparisons ever enter V.
    v = np.empty((events[0].shape[1], len(events)))
    choices = []
    for j, d in enumerate(events):
        q = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-15)
        u = v[:, :j]
        a = q @ u
        score = (q * q).sum(1) - (a * a).sum(1)
        i = int(np.argmax(score >= score.max() - 1.0e-10))
        choices.append(i)
        v[:, j] = (q[i] - u @ a[i]) / np.sqrt(1 + score[i])
    return np.array(choices)


def selfcheck():
    rng = np.random.default_rng(42)
    x = [rng.normal(size=(4, 9)) for _ in range(30)]
    x[4][2] = 0
    p = choose(x)
    c = np.eye(9)
    for a, d in zip(p, x, strict=True):
        q = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-15)
        s = np.diag(q @ np.linalg.inv(c) @ q.T)
        assert a == np.argmax(s >= max(s) - 1e-10)
        c += np.outer(q[a], q[a])
    assert np.array_equal(p[:10], choose(x[:10]))


def codecs(root):
    t = root / "trial"
    practice = read(t / "practice/practice.json")
    missing = read(HERE / "missing.json")
    assign = read(t / "calibrate/assignments.json")
    X = []
    Y = []
    for r in practice:
        s = r["sizes"].copy()
        h = r["id"]
        require(assign[h][0] == 0, "anchor")
        if h in missing:
            k, v = missing[h]
            s[str(k)] = v
        x = size_row(r["n"])
        X.append(x[1:] - x[0])
        Y.append([(s["0"] - s[str(i)]) / r["n"] for i in (1, 2)])
    x = np.stack(X)
    y = np.array(Y)
    ix = np.arange(len(x))
    methods = [choose(x), np.array([assign[r["id"]][2] - 1 for r in practice])] + [
        np.random.default_rng(seed).integers(0, 2, len(x)) for seed in range(32)
    ]
    coeff = []
    for mask in methods:
        d = x[ix, mask]
        target = y[ix, mask]
        coeff.append(np.linalg.solve(d.T @ d + np.eye(d.shape[1]) * np.mean((d * d).sum(1)), d.T @ target))
    # Public lengths only: no grade tables. Recover Go lengths from the signed choices.
    meta = [(r["id"], r["n"]) for r in read(t / "calibrate/manifest.json") if "/" in r["role"]] + [
        (r["id"], r["n"]) for r in read(root / "transfer/trial/choose/picks.json")
    ]
    picks = np.argmax(np.stack([size_row(n) for _, n in meta]) @ np.stack(coeff).T, axis=1)
    return {"ids": [h for h, _ in meta], "picks": picks.tolist(), "mask": methods[0].tolist()}


def farms(base):
    trial = base / "trial"
    src = base / "gpujob/farm_voice/capture"
    m = read(src / "manifest.json")
    info = read(offline.HERE / "lock.json")["capture"]
    require(m == read(base / "gpujob/capture-seal.json"), "seal")
    train, p = offline.features(trial, info, "practice", src, m)
    audit, q = offline.features(trial, info, "audit", src, m)
    x = p["context"].astype("d")
    z = q["context"].astype("d")
    events = []
    anchors = []
    others = []
    offset = 0
    for f in train:
        a = int(np.argmax([r["prior"] for r in f["options"]])) + offset
        b = [i for i in range(offset, offset + len(f["options"])) if i != a]
        events.append(x[b] - x[a])
        anchors.append(a)
        others.append(b)
        offset += len(b) + 1
    m = choose(events)
    i = np.array(anchors)
    j = np.array([v[k] for v, k in zip(others, m, strict=True)])
    fb = offline.load_role(trial, info, "feedback")
    pay = np.array([r["profit"] for f in train for r in fb[f["id"]]])
    gap = pay[j] - pay[i]
    s = gap != 0
    out = {"ids": [r["task"] for r in audit], "mask": m.tolist(), "strict": int(sum(s))}
    for key, w in [("sign", ridge(x, i[s], j[s], np.sign(gap[s]))), ("gap", ridge(x, i, j, gap / 1000))]:
        out[key] = [int(t.argmax()) for t in np.split(z @ w, np.cumsum([len(f["options"]) for f in audit])[:-1])]
    return out


def report(root, base, v):
    report = {}
    lookup = dict(zip(v["codec"]["ids"], v["codec"]["picks"], strict=True))
    for k in ("cpython", "django", "go"):
        rows = read(root / "transfer/trial/grade/rows.json") if k == "go" else read(root / f"trial/grade/{k}-rows.json")
        for role in sorted({r.get("domain", r.get("role")) for r in rows}):
            items = [r for r in rows if r.get("domain", r.get("role")) == role]
            p = np.array([lookup[t["id"]] for t in items])
            n = np.array([t["n"] for t in items])
            sizes = np.array([t["sizes"] for t in items])
            z = sizes[np.arange(len(items))[:, None], p]
            means = (z / n[:, None]).mean(0)
            if k == "go":
                require(np.array_equal(p[:, 1], [t["picks"]["runner"] for t in items]), "runner-up")
            report[k + "/" + role] = {
                "direction": float(means[0]),
                "runner": float(means[1]),
                "uniform": float(means[2:].mean()),
                "direction_better_than_draws": int(sum(means[0] < means[2:])),
                "bytes_saved_vs_uniform_mean": float(z[:, 2:].sum(0).mean() - z[:, 0].sum()),
            }
    rows = read(base / "trial/rows.json")
    require([r["id"] for r in rows] == v["farm"]["ids"], "ids")
    previous = read(HERE / "farm.json")
    for d in [3, 5]:
        for mode in ["sign", "gap"]:
            k = f"d{d}_{mode}"
            r = previous[k]
            scores = [
                t["outcomes"][a]["score"] for t, a in zip(rows, v["farm"][mode], strict=True) if t["difficulty"] == d
            ]
            report[k] = {
                "direction": float(np.mean(scores)),
                "uniform": r["random"]["score"],
                "runner": r["runner"]["score"],
                "least_tried": r["coverage"]["score"],
            }
    return report


if __name__ == "__main__":
    selfcheck()
    root, base = map(Path, sys.argv[2:4])
    file = root / "direction.json"
    if sys.argv[1] == "freeze":
        write_json(file, {"codec": codecs(root), "farm": farms(base)})
        print(checksum(file))
    elif sys.argv[1] == "grade":
        require(checksum(file) == sys.argv[4], "predictions")
        r = report(root, base, read(file))
        write_json(HERE / "direction.json", r)
        print(r)
