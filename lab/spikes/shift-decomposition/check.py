"""See NOTES.md. Run from repository root with PYTHONPATH=. and active environment."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from lab.local_reference.analysis import matrix, split
from lab.local_reference.world import family_set, route
from platokey.stats import paired_diff

P = Path(__file__).resolve().parents[2] / "experiments/results/2026-12-11-local-reference-transfer"


def delta(x):
    ci = paired_diff(x, np.zeros_like(x))
    return [round(100 * ci[k], 2) for k in ("mean", "lo", "hi")]


def parts(pred, truth):
    actual = (pred == truth).mean(1)
    expectation = (pred[:, :, None] == truth[:, None, :]).mean((1, 2))
    return np.stack([actual, expectation, actual - expectation])


def ordering(z, y):
    i, j = np.array(list(combinations(range(y.shape[1]), 2))).T
    a, b = y[:, i], y[:, j]
    diff = z[:, i] - z[:, j]
    v = np.take_along_axis(diff, a[:, :, None], axis=-1) - np.take_along_axis(diff, b[:, :, None], axis=-1)
    valid = v.squeeze(-1)[a != b]
    return [int((valid > 0).sum()), int((valid < 0).sum()), int((valid == 0).sum())]


def inspect():
    g = split([json.loads(line) for line in (P / "future/rows.jsonl").read_text().splitlines()])
    mem = json.loads((P / "history/memory.json").read_text())["means"]
    keys = [a[0]["family"] for a in g["primary"]]
    perm = np.asarray([route(k) for k in keys])
    domain = np.array([k.split("/")[0] for k in keys])
    diffs = {}
    for mode in ["name", "chat"]:
        means = np.array([mem[mode][k] for k in keys])[:, None, :]
        peer = np.roll(means.reshape(4, 32, 3), 1, axis=1).reshape(means.shape)
        for group in ["primary", "skew"]:
            z = matrix(g[group], "logits", mode)
            y = matrix(g[group], "gold")
            adj = z - means

            def bins(p):
                return np.take_along_axis(perm.argsort(1), p, axis=1)

            print(mode, group, "truth low/mid/high", np.bincount(bins(y).ravel()), "order +/-/tie", ordering(z, y))
            assert ordering(z, y) == ordering(adj, y)
            arms = {"raw": z, "local": adj, "peer": z - peer, "add": z + means}
            if mode == "name":
                arms["null"] = z - matrix(g["null"], "logits", "name")
            original = parts(z.argmax(-1), y)
            local = parts(adj.argmax(-1), y)
            diffs[mode, group] = local - original
            for label, scores in arms.items():
                pred = scores.argmax(-1)
                metrics = parts(pred, y)
                print(
                    label,
                    "hits/shuffle/remainder",
                    np.round(metrics.sum(1) * y.shape[1], 3),
                    "pred bins",
                    np.bincount(bins(pred).ravel(), minlength=3),
                    "local minus this arm",
                    delta(local[0] - metrics[0]),
                )
            print("decomposition (pp)", [delta(a) for a in local - original])
            for d in sorted(set(domain)):
                sel = domain == d
                print(
                    d,
                    "raw/local",
                    int(original[0, sel].sum() * y.shape[1]),
                    int(local[0, sel].sum() * y.shape[1]),
                    "gain/shuffle/remainder",
                    np.round((local - original)[:, sel].sum(1) * y.shape[1], 3),
                )
        print(mode, "shift interaction", [delta(a) for a in diffs[mode, "skew"] - diffs[mode, "primary"]])
        probe = matrix(g["matched"], "logits", mode)
        for label, s in [("raw", probe), ("local", probe - means)]:
            v = s.argmax(-1)
            edits = (v[:, 1:] != v[:, 0:1]).astype(float)
            print(label, "stay/change switches", edits.sum(0), "difference", delta(edits[:, 1] - edits[:, 0]))

    # Retrospective error localization. The ordering statistic above also uses gold.
    families = family_set(False)
    vals = matrix(g["primary"], "y")
    y = matrix(g["primary"], "gold")
    truth = np.take_along_axis(perm.argsort(1), y, axis=1)
    low = np.asarray([families[k][1].low for k in keys])[:, None]
    high = np.asarray([families[k][1].high for k in keys])[:, None]
    for mode in ["name", "checked", "chat", "chat_checked"]:
        pred = np.take_along_axis(perm.argsort(1), matrix(g["primary"], "logits", mode).argmax(-1), axis=1)
        print(
            mode, "counts by true then selected bin", np.bincount((truth * 3 + pred).ravel(), minlength=9).reshape(3, 3)
        )
        miss = pred != truth
        upper = vals == high + 1
        lower = vals == low - 1
        both = upper.any(1) & lower.any(1)
        print("one above, one below misses/total", [(int((miss & m).sum()), int(m.sum())) for m in (upper, lower)])

        def rates(mask, miss=miss, both=both):
            return (mask & miss).sum(1)[both] / mask.sum(1)[both]

        gap = rates(upper) - rates(lower)
        print(
            "within",
            int(both.sum()),
            "families, upper minus lower miss rate pp",
            delta(gap),
            "higher/tied/lower",
            int((gap > 0).sum()),
            int((gap == 0).sum()),
            int((gap < 0).sum()),
        )
        print(
            "misses at exact edges",
            int((miss & ((vals == high) | (vals == low))).sum()),
            "of",
            int(((vals == high) | (vals == low)).sum()),
        )


if __name__ == "__main__":
    inspect()
