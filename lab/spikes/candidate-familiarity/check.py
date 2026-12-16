"""Post-hoc robustness check. See NOTES.md. Takes previous and current active bank scratch directories."""

import hashlib
import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import write_json
from lab.state_map import maps, parser
from lab.state_map import offline as base
from lab.voice_transfer.prepare import read, require


def fold(t):
    return int.from_bytes(hashlib.sha256(("%d,%d,%d" % t).encode()).digest(), "big") % 5


def source(root, here, role):
    src = root / "gpujob/farm_voice/capture"
    meta = read(src / "manifest.json")
    info = read(here / "lock.json")["capture"]
    f, feat = base.source.inputs(root / "trial", src, meta, info, role)
    a = np.vstack(feat["qwen"]).astype("d")
    y = base.typed(f)
    rows = [o for t in f for o in t["options"]]
    keys = [tuple(int(z) for z in r["raw"][:3]) for r in rows]
    return a, y, f, keys


def ridge(x, y):
    x = x - x.mean(0)
    u = y.mean(0)
    a = 0.01 * np.sum(x * x) / len(x)
    g = x @ x.T
    g.flat[:: len(g) + 1] += a
    return x.T @ np.linalg.solve(g, y - u), u


def run(old, new):
    x, y, f, keys = source(old, base.source.HERE, "practice")
    q, t, practice, k = source(new, base.HERE, "practice")
    r, u, audit, h = source(new, base.HERE, "audit")
    allx = np.vstack([q, r])
    ls = k + h
    order = np.array([fold(key) for key in ls])
    known = set(keys)
    print("dimensions", x.shape, q.shape, r.shape, "distinct", len(known), len(set(h)), flush=True)
    weights = base.load(new / "trial/teacher/map.npz", read(new / "trial/teacher/receipt.json")["result"]["hash"])
    pred = maps.apply(weights, allx)["learned"]
    a = maps.apply(weights, x)["learned"]
    centers = {key: a[[s == key for s in keys]].mean(0) for key in known}
    mean = np.stack([centers.get(key, a.mean(0)) if key not in centers else centers[key] for key in ls])
    z = {
        "learned": pred,
        "mean": mean,
        "static_crop": np.c_[mean[:, :7], pred[:, 7:]],
        "static_state": np.c_[pred[:, :7], mean[:, 7:]],
    }
    ends = np.array([fold(i) for i in keys]).reshape(-1, 2)
    catalog = np.array(
        [[fold(tuple(map(int, m))) for m in parser._TRIPLE_ONLY.findall(v["options"][0]["prompt"])] for v in f]
    )
    require(catalog.shape == (2048, 8), "catalog")
    stats = {}
    split = {}
    for label, table in [("endpoint", ends), ("catalog", catalog)]:
        z[label] = np.zeros_like(pred)
        z[label + "_control"] = np.zeros_like(pred)
        split[label] = []
        for i in range(5):
            sel = np.flatnonzero((table != i).all(1))
            split[label].append(len(sel))
            test = order == i
            require(len(sel) > 8, "small")
            for k2, j in [
                (label, sel),
                (label + "_control", np.random.default_rng(i).choice(len(table), len(sel), replace=False)),
            ]:
                subset = (2 * j[:, None] + np.arange(2)).ravel()
                w, b = ridge(x[subset], y[subset])
                z[k2][test] = (allx[test] - x[subset].mean(0)) @ w + b
        print(label, split[label], flush=True)
    fb = read(new / "trial/fit/pairs.json")
    sizes = [len(t["options"]) for t in audit]
    choices = {}
    details = {}
    for name, est in z.items():
        train = est[: len(q)]
        v = est[len(q) :]
        D = (train[1::2] - train[::2]).reshape(32, 8, -1)
        w = []
        for i, d in enumerate(D):
            delta = np.array([(v0["profit"][1] - v0["profit"][0]) / 1000 for v0 in fb[8 * i : 8 * i + 8]])
            w.append(np.linalg.solve(d.T @ d + np.eye(17) * np.sum(d * d) / 8, d.T @ delta))
        choices[name] = [int(np.argmax(c @ w[i // 16])) for i, c in enumerate(np.split(v, np.cumsum(sizes)[:-1]))]
        details[name] = maps.diagnostics(u, v, sizes)["groups"]
    # Baseline parity and old grades opened only after final choices for all arms.
    rows = read(new / "trial/grade/rows.json")
    require(choices["learned"] == [np.argmax(t["scores"]["learned"]) for t in rows], "changed ranking")
    values = {}
    for key, ch in choices.items():
        pick = [t["outcomes"][j] for j, t in zip(ch, rows, strict=True)]
        values[key] = np.array([v["score"] for v in pick])
        stats[key] = {
            "best": sum(o["score"] == max(v["score"] for v in t["outcomes"]) for o, t in zip(pick, rows, strict=True)),
            "reference": sum(o["success"] for o in pick),
            "mean": float(values[key].mean()),
            "crop": details[key]["action"]["within_menu_r2"],
            "interaction": details[key]["interaction"]["within_menu_r2"],
        }
        print(key, stats[key])
    pairs = {}
    for k1, k2 in [
        ("learned", "mean"),
        ("learned", "static_state"),
        ("learned", "static_crop"),
        ("endpoint", "endpoint_control"),
        ("catalog", "catalog_control"),
    ]:
        d = values[k1] - values[k2]
        pairs[k1 + "-" + k2] = {
            "gain": float(d.mean()),
            "better": int(sum(d > 0)),
            "worse": int(sum(d < 0)),
            "same_action": int(sum(np.array(choices[k1]) == choices[k2])),
        }
        print(k1, k2, pairs[k1 + "-" + k2])
    return {
        "original": len(known),
        "audit": len(set(h)),
        "seen": len(set(h) & known),
        "seen_rows": sum(key in known for key in h),
        "groups": split,
        "scores": stats,
        "pairs": pairs,
        "rankings": choices,
    }


if __name__ == "__main__":
    write_json(Path(sys.argv[3]), run(Path(sys.argv[1]), Path(sys.argv[2])))
