"""Fixed external references and family-paired estimates. See PROTOCOL.md."""

from __future__ import annotations

from collections import Counter
from itertools import groupby

import numpy as np

from lab.invariance.render import require
from platokey.stats import paired_diff


def split(rows):
    groups = {}
    for g in sorted({r["group"] for r in rows}):
        by = {}
        for r in rows:
            if r["group"] == g:
                by.setdefault(r["family"], []).append(r)
        groups[g] = [by[k] for k in sorted(by)]
    return groups


def matrix(group, field, mode=None):
    return np.asarray([[r[field] if mode is None else r[field][mode] for r in fam] for fam in group])


def freeze(rows):
    """Learn three numbers per rule and interface. No x, labels or query outcomes needed."""
    groups = split(rows)["history"]
    keys = [fam[0]["family"] for fam in groups]
    require(
        len(rows) == 4 * len(keys) and all([r["index"] for r in f] == list(range(4)) for f in groups), "bad history"
    )
    out = {}
    for mode in ("name", "chat"):
        z = matrix(groups, "logits", mode)
        require(z.shape == (len(keys), 4, 3) and np.isfinite(z).all(), "bad reference scores")
        out[mode] = dict(zip(keys, z.mean(axis=1).tolist(), strict=True))
    return out


def compare(a, b):
    require(a.shape == b.shape and a.ndim == 2, "need aligned family matrix")
    return {
        "correct": int(a.sum()),
        "base": int(b.sum()),
        "n": int(a.size),
        "fixed": int((a & ~b).sum()),
        "broken": int((b & ~a).sum()),
        "ci": paired_diff(a.mean(1), b.mean(1)),
    }


def predictions(scores, order=None):
    require(np.isfinite(scores).all() and scores.shape[-1] == 3, "bad scores")
    pred = scores.argmax(-1)
    ties = (scores == scores.max(axis=-1, keepdims=True)).sum(axis=-1) > 1
    if order is not None:
        pred = np.take_along_axis(order, pred[:, :, None], axis=-1).squeeze(-1)
    return pred, int(ties.sum())


def summarize(rows, refs, bias):
    groups = split(rows)
    p = groups["primary"]
    keys = [f[0]["family"] for f in p]
    require(set(groups) == {"primary", "matched", "null", "skew"}, "missing group")
    for g, n in [("primary", 8), ("null", 1), ("matched", 3), ("skew", 4)]:
        require(
            [f[0]["family"] for f in groups[g]] == keys
            and all([r["index"] for r in fam] == list(range(n)) for fam in groups[g]),
            "incomplete grid",
        )
    require(all(sorted(refs[m]) == keys for m in ("name", "chat")), "missing prior")
    local, chat = (np.asarray([refs[k][f] for f in keys])[:, None, :] for k in ("name", "chat"))
    other = []
    for d, block in groupby(range(len(keys)), key=lambda i: keys[i].split("/")[0]):
        ix = list(block)
        require(len(ix) > 1, f"need peer for {d}")
        other += ix[-1:] + ix[:-1]
    null = matrix(groups["null"], "logits", "name")
    name = matrix(p, "logits", "name")
    native = matrix(p, "logits", "chat")
    letters = matrix(p, "logits", "letter")
    order = matrix(p, "order")
    gold = matrix(p, "gold")
    drift = matrix(p, "logits", "drift")
    z = {
        "raw": name,
        "local": name - local,
        "other": name - local[other],
        "plus": name + local,
        "null_only": np.broadcast_to(null, name.shape),
        "minus_null": name - null,
        "chat": native,
        "chat_local": native - chat,
        "verified": matrix(p, "logits", "checked"),
        "chat_verified": matrix(p, "logits", "chat_checked"),
        "letter": letters,
        "letter_corrected": letters - np.array(bias),
        "drift": drift,
        "stale": drift - local,
        "remap": drift - np.roll(local, 1, axis=-1),
    }
    hits = {}
    ties = {}
    mix = {}
    for k, v in z.items():
        pred, ties[k] = predictions(v, order if k.startswith("letter") else None)
        hits[k] = pred == ((gold + 1) % 3 if k in ("drift", "stale", "remap") else gold)
        mix[k] = np.bincount(pred.ravel(), minlength=3).tolist()
    require(sum(bool(x) for x in mix["raw"]) > 1, "constant primary reader")

    def diff(a, b):
        return compare(hits[a], hits[b])

    result = {
        "primary": diff("local", "raw"),
        "secondary": {
            "local_vs_other": diff("local", "other"),
            "letter_corrected_vs_letter": diff("letter_corrected", "letter"),
        },
        "contrasts": {
            a + "_vs_" + b: diff(a, b)
            for a, b in [
                ("chat_local", "chat"),
                ("verified", "raw"),
                ("chat_verified", "chat"),
                ("chat", "raw"),
                ("local", "chat"),
                ("local", "minus_null"),
                ("plus", "raw"),
                ("stale", "drift"),
                ("remap", "drift"),
            ]
        },
        "vs_raw": {m: diff(m, "raw") for m in z if m not in ("drift", "stale", "remap")},
        "ties": ties,
        "mix": mix,
        "gold_counts": np.bincount(gold.ravel(), minlength=3).tolist(),
        "n_families": len(keys),
    }
    delta = hits["local"].sum(1) - hits["raw"].sum(1)
    result["family_change"] = {
        "better": int((delta > 0).sum()),
        "same": int((delta == 0).sum()),
        "worse": int((delta < 0).sum()),
    }
    result["domains"] = {}
    for d in sorted({k.split("/")[0] for k in keys}):
        idx = [i for i, k in enumerate(keys) if k.startswith(d + "/")]
        result["domains"][d] = compare(hits["local"][idx], hits["raw"][idx])
    result["probes"] = {}
    for mode, prior in [("name", local), ("chat", chat)]:
        skew = matrix(groups["skew"], "logits", mode)
        target = matrix(groups["skew"], "gold")
        probes = {"skew": compare(predictions(skew - prior)[0] == target, predictions(skew)[0] == target)}
        tests = matrix(groups["matched"], "logits", mode)
        y = matrix(groups["matched"], "gold")
        raw = predictions(tests)[0]
        adj = predictions(tests - prior)[0]
        for j, key in [(1, "stay"), (2, "change")]:
            require(np.all((y[:, 0] == y[:, j]) == (j == 1)), "bad probe")
            both = lambda a, y=y, j=j: ((a[:, 0] == y[:, 0]) & (a[:, j] == y[:, j]))[:, None]
            probes[key] = {
                **compare(both(adj), both(raw)),
                "raw_same": int((raw[:, 0] == raw[:, j]).sum()),
                "local_same": int((adj[:, 0] == adj[:, j]).sum()),
            }
        result["probes"][mode] = probes
    result["tokens"] = {
        g: {mode: int(matrix(group, "tokens", mode).sum()) for mode in group[0][0]["tokens"]}
        for g, group in groups.items()
    }
    return result


def exposure(history, future, families):
    """Audit after prediction. No return path into the decoder."""
    from .world import checked, route

    hist = split(history)["history"]
    test = split(future)["primary"]
    skew = Counter()
    overlap = 0
    collisions = 0
    matches = 0
    for a, b in zip(hist, test, strict=True):
        k = a[0]["family"]
        r = families[k][1]
        dest = route(k)
        counts = Counter(dest[checked(r, h["x"])[1]] for h in a)
        skew[":".join(map(str, sorted(counts.values(), reverse=True)))] += 1
        overlap += sum(any(h["x"] == q["x"] for h in a) for q in b)
        collisions += len(b) - len({repr(q["x"]) for q in b})
        majority = max(range(3), key=lambda i: counts[i])
        matches += sum(q["gold"] == majority for q in b)
    return {
        "history_skew": dict(skew),
        "exact_history_hits": overlap,
        "duplicate_future_rows": collisions,
        "history_majority_correct": matches,
        "history_tokens": {m: int(matrix(hist, "tokens", m).sum()) for m in ("name", "chat")},
    }
