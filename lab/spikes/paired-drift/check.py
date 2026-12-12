"""Post hoc on the archived grid only. See NOTES.md."""

import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def scores(rows, view):
    if view == "name":
        return np.array([r["name_scores"] for r in rows])
    ids = {"unbalanced": [0, 3, 4]}.get(view, [0, 1, 2])
    key = view if view in ("rename", "clause", "view") else "plain"
    z = np.array([r["logits"][key] for r in rows])[:, ids]
    orders = np.array([r["orders"] for r in rows])[:, ids]
    return np.take_along_axis(z, np.argsort(orders, axis=2), axis=2).sum(1)


def contrast(z):
    return z - z[:, ::-1, :]


def count(z, y):
    index = z.argmax(-1)
    ok = index == y
    both = ok.all(1)
    ties = ((z == z.max(axis=-1, keepdims=True)).sum(-1) > 1).any(1)
    return {
        k: int(v)
        for k, v in [
            ("pairs", len(y)),
            ("decisions", ok.sum()),
            ("both", both.sum()),
            ("tie", ties.sum()),
            ("unique_both", (both & ~ties).sum()),
            ("stale", (index[:, 0] == index[:, 1]).sum()),
        ]
    }


def movement(z, y):
    # Answer-aware diagnosis, never a decoder.
    stale = z.argmax(-1)[:, 0] == z.argmax(-1)[:, 1]
    m = np.take_along_axis(contrast(z)[:, 0, :], y, axis=1)
    v = m[:, 0] - m[:, 1]
    return [[int(sum(t > 0)), int(sum(t < 0)), int(sum(t == 0))] for t in [v, v[:96], v[96:], v[stale]]]


def inspect(rows):
    assert len(rows) == 384 and all(len({r["family"] for r in rows[i : i + 6]}) == 1 for i in range(0, 384, 6))
    y = np.array([r["gold"] for r in rows]).reshape(-1, 2)
    for v in ["plain", "unbalanced", "name", "rename", "clause", "view"]:
        z = scores(rows, v).reshape(-1, 2, 3)
        print(v, movement(z, y), count(contrast(z), y))
    z = scores(rows, "plain").reshape(-1, 2, 3)
    joint = np.array(list(permutations(range(3), 2)))
    t = z[:, 0, joint[:, 0]] + z[:, 1, joint[:, 1]]
    print(
        "require different, maximize raw sum",
        int((joint[t.argmax(1)] == y).all(1).sum()),
        "joint ties",
        int(((t == t.max(axis=1, keepdims=True)).sum(1) > 1).sum()),
    )
    # A cyclic shift by one complete family, wrapping separately in each domain.
    unrelated = np.roll(z.reshape(2, 32, 3, 2, 3), 1, axis=1).reshape(z.shape)
    centered = (6 * z.reshape(-1, 6, 3) - z.reshape(-1, 6, 3).sum(axis=1, keepdims=True)).reshape(z.shape)
    base = (z.argmax(-1) == y).all(1)
    for name, a in [
        ("raw", z),
        ("paired", contrast(z)),
        ("unrelated", z - unrelated[:, ::-1, :]),
        ("family_center", centered),
    ]:
        both = (a.argmax(-1) == y).all(1)
        print(
            name,
            count(a, y),
            "fixed/broken",
            int((both & ~base).sum()),
            int((base & ~both).sum()),
            "by domain",
            both.reshape(2, -1).sum(1),
        )
    ind = np.array(list(combinations(range(6), 2)))
    gold = y.reshape(-1, 6)[:, ind].reshape(-1, 2)
    same = gold[:, 0] == gold[:, 1]
    all_z = z.reshape(-1, 6, 3)[:, ind].reshape(-1, 2, 3)
    for name, a in [
        ("raw", all_z),
        ("paired", contrast(all_z)),
        ("family_center", centered.reshape(-1, 6, 3)[:, ind].reshape(-1, 2, 3)),
    ]:
        print(name, "same", count(a[same], gold[same]), "different", count(a[~same], gold[~same]))

    z = z.reshape(-1, 6, 3)
    labels = y.reshape(-1, 6)
    # Original disjoint pairs: the remaining four references are necessarily skewed
    # away from the two correct classes. This may confer a benchmark-specific advantage.
    for view in ["plain", "name", "unbalanced"]:
        p = scores(rows, view).reshape(-1, 3, 2, 3)
        prior = p.sum((1, 2))[:, None, :] - p.sum(2)
        for k, offset in [
            ("raw", np.zeros_like(prior)),
            ("local", prior),
            ("other", np.roll(prior.reshape(2, 32, 3, 3), 1, axis=1).reshape(prior.shape)),
        ]:
            a = (4 * p - offset[:, :, None, :]).reshape(-1, 2, 3)
            print("original", view, k, count(a, y))
        # Privileged control only: exact equal reference mass per class.
        adjusted = []
        for family, truth in zip(p.reshape(-1, 6, 3), labels, strict=True):
            for j in range(3):
                keep = np.arange(6) // 2 != j
                sums = np.stack([family[keep & (truth == k)].mean(axis=0) for k in range(3)])
                adjusted.append(3 * family[~keep] - sums.sum(0))
        print("equal-class references (privileged)", view, count(np.stack(adjusted), y))
    for size in range(1, 5):
        pairs = []
        base_z = []
        targets = []
        for ref in combinations(range(6), size):
            hold = [i for i in range(6) if i not in ref]
            idx = np.array(list(combinations(hold, 2)))
            adj = size * z - z[:, list(ref)].sum(axis=1, keepdims=True)
            pairs.append(adj[:, idx])
            base_z.append(z[:, idx])
            targets.append(labels[:, idx])
        gold = np.concatenate(targets).reshape(-1, 2)
        same = gold[:, 0] == gold[:, 1]
        for name, a in [("base", base_z), ("local", pairs)]:
            data = np.concatenate(a).reshape(-1, 2, 3)
            print(size, name, "same", count(data[same], gold[same]), "different", count(data[~same], gold[~same]))


if __name__ == "__main__":
    inspect(
        list(
            map(
                json.loads,
                (ROOT / "experiments/results/2026-12-11-invariant-decision-audit/rows.jsonl").read_text().splitlines(),
            )
        )
    )
