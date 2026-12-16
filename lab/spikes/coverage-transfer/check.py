"""Allocation diagnostic; see NOTES.md. Run stages masks, fit, grade with a separate workspace."""

import sys
from pathlib import Path

import numpy as np

from lab.codec_choice import corpus, tools
from lab.codec_transfer.run import bucket, checksum, digest, files, read, require, size_row, write_json


def source(root):
    base = root / "trial"
    f = base / "practice/practice.json"
    a = base / "calibrate/assignments.json"
    require(
        checksum(f) == "5a3696408886698f227ad1d4026946d0cddf2264e4ba77ad56e8705f8f02cf8e"
        and checksum(a) == "702e8eddcc48a11a638b9c451d692e831160dd837e6d6479f0f5ab5c9aec9f13",
        "inputs",
    )
    return read(f), read(a)


def masks(rows, assign):
    anchor, _, runner = zip(*(assign[r["id"]] for r in rows), strict=True)
    require(set(anchor) == {0}, "anchor")
    z = np.array(runner)
    ix = np.array([bucket(r["n"]) for r in rows])
    m = {"original": [list(runner)]}
    groups = {k: np.flatnonzero(ix == k) for k in set(ix)}
    require(all(len(set(z[v])) == 1 for v in groups.values()), "not constant within bin")
    for seed in range(64):
        rng = np.random.default_rng(seed)
        m.setdefault("global", []).append(rng.permutation(z).tolist())
        a, b = [rng.permutation(np.flatnonzero(z == k)) for k in [1, 2]]
        for n in (1, 4, 16, 64):
            alt = z.copy()
            alt[a[:n]] = 2
            alt[b[:n]] = 1
            m.setdefault(f"swap{n}", []).append(alt.tolist())
        shuffled = z.copy()
        for v in groups.values():
            shuffled[v] = rng.permutation(z[v])
        require(np.array_equal(z, shuffled), "within-bin control")
    require(all(sorted(alt) == sorted(runner) for seq in m.values() for alt in seq), "counts changed")
    return m


def fit(root, rows, assign, m):
    require(m == masks(rows, assign), "changed masks")
    manifest, bank, _ = corpus.prepare(root, False)
    require([r["id"] for r in manifest if r["role"] == "practice"] == [r["id"] for r in rows], "wrong practice")
    missing = {}
    ys = []
    features = []
    for r in rows:
        h = r["id"]
        observed = r["sizes"].copy()
        for j in set(range(3)) - set(map(int, observed)):
            require(j in (1, 2), "bad anchor")
            observed[str(j)] = tools.verified_size(bank[h], j)
            missing[h] = [j, observed[str(j)]]
        ys.append([-1000 * observed[str(i)] / r["n"] for i in range(3)])
        features.append(size_row(r["n"]))
    x = np.stack(features)
    y = np.array(ys)
    i = np.arange(len(rows))
    w = []
    labels = []
    coverage = []
    keys = np.array([bucket(r["n"]) for r in rows])
    for k in ("original", "swap1", "swap4", "swap16", "swap64", "global"):
        for alt in m[k]:
            j = np.array(alt)
            d = x[i, j] - x[:, 0]
            target = (y[i, j] - y[:, 0]) / 1000
            reg = np.mean(np.sum(d * d, axis=1))
            b = np.linalg.solve(d.T @ d + reg * np.eye(d.shape[1]), d.T @ target)
            if k == "original":
                with np.load(root / "transfer/trial/train/weights.npz", allow_pickle=False) as f:
                    np.testing.assert_allclose(b, f["runner"], atol=1e-12, rtol=1e-12)
            w.append(b)
            labels.append(k)
            coverage.append(sum(len(set(j[keys == c])) == 2 for c in set(keys)))
    # Numeric state for every audit file is only its length. Do not open a previous outcome table here.
    items = [(r["id"], r["n"]) for r in manifest if "/" in r["role"]] + [
        (h, len(data)) for h, _, _, data in files(root, False)
    ]
    test = np.stack([size_row(n) for _, n in items])
    picks = np.argmax(test @ np.array(w).T, axis=1).astype(np.int8)
    out = root / "coverage"
    write_json(out / "missing.json", missing)
    np.savez_compressed(out / "pred.npz", ids=[h for h, _ in items], labels=labels, coverage=coverage, picks=picks)
    return {"new_plays": len(missing), "n": len(items), "frozen": checksum(out / "pred.npz")}


def grade(root, h):
    out = root / "coverage"
    require(checksum(out / "pred.npz") == h, "selection seal")
    result = {}
    with np.load(out / "pred.npz", allow_pickle=False) as f:
        choices = dict(zip(f["ids"], f["picks"], strict=True))
        labels = f["labels"]
        cov = f["coverage"]
    seen = set()
    for project in ("cpython", "django", "go"):
        rows = (
            read(root / "transfer/trial/grade/rows.json")
            if project == "go"
            else read(root / f"trial/grade/{project}-rows.json")
        )
        for domain in sorted({r.get("domain", r.get("role")) for r in rows}):
            sub = [r for r in rows if r.get("domain", r.get("role")) == domain]
            seen.update(r["id"] for r in sub)
            pick = np.stack([choices[r["id"]] for r in sub])
            n = np.array([r["n"] for r in sub])
            raw = np.array([r["sizes"] for r in sub])
            sizes = raw[np.arange(len(sub))[:, None], pick]
            frac = (sizes / n[:, None]).mean(0)
            byte = sizes.sum(0)
            best = (sizes == raw.min(1)[:, None]).sum(0)
            if project == "go":
                require(np.all(pick[:, 0] == [r["picks"]["runner"] for r in sub]), "wrong starting policy")
            cell = {"n": len(sub), "arms": {}}
            for arm in dict.fromkeys(labels.tolist()):
                use = labels == arm
                saving = frac[0] - frac[use]
                b = byte[0] - byte[use]
                cell["arms"][arm] = {
                    "masks": int(sum(use)),
                    "bins_with_both_mean": float(cov[use].mean()),
                    "fraction": float(frac[use].mean()),
                    "best_mean": float(best[use].mean()),
                    "better_draws": int(sum(saving > 0)),
                    "mean_saving": float(saving.mean()),
                    "range": [float(saving.min()), float(saving.max())],
                    "total_saved_mean": float(b.mean()),
                    "bytes_better_draws": int(sum(b > 0)),
                }
            result[project + "/" + domain] = cell
    require(seen == set(choices), "incomplete audit")
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    mode = sys.argv[2]
    out = root / "coverage"
    if mode == "masks":
        out.mkdir()
        m = masks(*source(root))
        write_json(out / "masks.json", m)
        print(digest(m))
    elif mode == "fit":
        m = read(out / "masks.json")
        require(digest(m) == sys.argv[3], "mask seal")
        r = fit(root, *source(root), m)
        write_json(out / "fit.json", r)
        print(r["frozen"])
    elif mode == "grade":
        r = grade(root, sys.argv[3])
        write_json(out / "result.json", r)
        for name, c in r.items():
            print(
                name,
                c["n"],
                [
                    (k, round(z["mean_saving"] * 100, 3), z["better_draws"], round(z["total_saved_mean"]))
                    for k, z in c["arms"].items()
                ],
            )
