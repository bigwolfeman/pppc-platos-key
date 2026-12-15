"""Hold the original action fixed and expose one verified alternative. See NOTES.md."""

import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.farm_voice import offline
from lab.voice_transfer.prepare import read, require


def sample(forks, x, method, seed):
    rng = np.random.default_rng(seed)
    offset = 0
    records = []
    for f in forks:
        opts = f["options"]
        n = len(opts)
        require(n >= 2, "no choice")
        order = sorted(range(n), key=lambda i: -opts[i]["prior"])
        a = order[0]
        if method == "runner":
            j = order[1]
        elif method == "bottom":
            j = order[-1]
        elif method == "random":
            j = int(rng.choice(order[1:]))
        elif method == "distant":
            j = max(order[1:], key=lambda i: np.linalg.norm(x[offset + i] - x[offset + a]))
        else:
            raise ValueError(method)
        records.append((offset, a, j))
        offset += n
    require(offset == len(x), "size")
    return records


def fit(forks, x, feedback, sampled):
    ds = []
    sign = []
    anchors = {}
    for f, (start, i, j) in zip(forks, sampled, strict=True):
        g = feedback[f["id"]]
        a = g[i]["profit"]
        b = g[j]["profit"]
        require(anchors.setdefault(f["task"], a) == a, "anchor varies")
        if a != b:
            ds.append(x[start + j] - x[start + i])
            sign.append(1 if b > a else -1)
    d = np.stack(ds)
    s = np.sum(d * d) / len(d)
    w = d.T @ np.linalg.solve(d @ d.T + s * np.eye(len(d)), sign)
    return w, len(d), len(anchors)


def choices(forks, x, w):
    result = []
    start = 0
    for f in forks:
        stop = start + len(f["options"])
        result.append(int(np.argmax(x[start:stop] @ w)))
        start = stop
    return result


def freeze(base):
    trial = base / "trial"
    src = base / "gpujob/farm_voice/capture"
    m = read(src / "manifest.json")
    info = read(offline.HERE / "lock.json")["capture"]
    require(m == read(base / "gpujob/capture-seal.json"), "features")
    train, p = offline.features(trial, info, "practice", src, m)
    test, q = offline.features(trial, info, "audit", src, m)
    x = p["context"].astype("d")
    z = q["context"].astype("d")
    fb = offline.load_role(trial, info, "feedback")
    full = read(trial / "frozen.json")
    require(digest(full) == read(trial / "choose-receipt.json")["result"]["freeze"], "frozen")
    require(
        all(
            b["id"] == f["task"] and np.argmax(b["scores"]["rate"]) == np.argmax([o["prior"] for o in f["options"]])
            for f, b in zip(test, full, strict=True)
        ),
        "wrong anchor",
    )
    out = {}
    for name in ("runner", "bottom", "distant", "random"):
        out[name] = []
        for seed in range(32 if name == "random" else 1):
            sampled = sample(train, x, name, seed)
            w, n, anchors = fit(train, x, fb, sampled)
            out[name].append(
                {
                    "mask": digest(sampled),
                    "seed": seed,
                    "strict": n,
                    "base": anchors,
                    "extra": len(sampled),
                    "choices": choices(test, z, w),
                }
            )
    return {"ids": [f["task"] for f in test], "variants": out}


def evaluate(base, record):
    rows = read(base / "trial/rows.json")
    require([r["id"] for r in rows] == record["ids"], "mismatch")
    tab = {}
    for d in [3, 5]:
        ids = [i for i, r in enumerate(rows) if r["difficulty"] == d]

        def grade(picks, ids=ids):
            played = [rows[i]["outcomes"][picks[i]] for i in ids]
            return np.array([o["score"] for o in played]), sum(o["success"] for o in played)

        full, k = grade([int(np.argmax(r["scores"]["context"])) for r in rows])
        rate, n = grade([int(np.argmax(r["scores"]["rate"])) for r in rows])
        table = {"full": [float(full.mean()), k], "rate": [float(rate.mean()), n]}
        for name, rep in record["variants"].items():
            pairs = [grade(z["choices"]) for z in rep]
            scores = np.stack([z[0] for z in pairs])
            means = scores.mean(1)
            delta = scores.mean(0) - full
            ix = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))
            table[name] = {
                "n": len(rep),
                "strict": float(np.mean([z["strict"] for z in rep])),
                "mean": float(means.mean()),
                "minmax": [float(means.min()), float(means.max())],
                "reference": float(np.mean([z[1] for z in pairs])),
                "vs_full": float(delta.mean()),
                "ci95": np.percentile(delta[ix].mean(1), [2.5, 97.5]).tolist(),
                "better": float(np.mean((scores > full).sum(1))),
                "worse": float(np.mean((scores < full).sum(1))),
                "recovered": float((means.mean() - rate.mean()) / (full.mean() - rate.mean())),
            }
        tab[str(d)] = table
    return tab


if __name__ == "__main__":
    base = Path(sys.argv[1])
    root = Path(__file__).parent
    if sys.argv[2] == "freeze":
        frozen = freeze(base)
        write_json(root / "choices.json", frozen)
        print(digest(frozen))
    else:
        frozen = read(root / "choices.json")
        require(digest(frozen) == sys.argv[3], "changed")
        result = evaluate(base, frozen)
        write_json(root / "result.json", result)
        print(result)
