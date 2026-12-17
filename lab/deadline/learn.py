"""Only accepts public input features and a complete four-receipt vector; never request metadata."""

import re
from collections import Counter

import numpy as np


def unit(x):
    return x / np.maximum(1.0e-12, np.linalg.norm(x, axis=1, keepdims=True))


def tokens(text, kind):
    text = " ".join(text.casefold().split())
    words = re.findall(r"[^\W_]+", text)
    return Counter(
        [text[j : j + n] for n in (3, 4, 5) for j in range(len(text) - n + 1)]
        if kind == "char"
        else [" ".join(words[j : j + n]) for n in (1, 2) for j in range(len(words) - n + 1)]
    )


def vocab(texts, kind):
    df = Counter(k for t in texts for k in tokens(t, kind))
    return {k: (i, float(1 + np.log((1 + len(texts)) / (1 + df[k])))) for i, k in enumerate(sorted(df))}


def encode(texts, kind, book):
    a = np.zeros((len(texts), len(book)))
    for i, t in enumerate(texts):
        for k, v in tokens(t, kind).items():
            if k in book:
                j, idf = book[k]
                a[i, j] = idf * v
    return unit(a)


def inputs(x, texts, books):
    avg = x[:, :2].mean(1)
    a, b = [encode(texts, k, books[k]) for k in ["word", "char"]]
    return {
        "semantic": avg[:, 1],
        "raw": x[:, 0, 1],
        "op": x[:, 1, 1],
        "calendar": x[:, 2, 1],
        "early": avg[:, 0],
        "late": avg[:, 2],
        "head": avg[:, 3],
        "word": a,
        "char": b,
        "lexical": np.c_[a, b] / np.sqrt(2.0),
    }


def fit(features, receipts):
    if (
        receipts.ndim != 3
        or receipts.shape[2] != 4
        or not np.isin(receipts, [0, 1]).all()
        or not np.all(receipts.sum(2) == 1)
    ):
        raise ValueError("receipts")
    n = receipts.shape[1]
    shuf = np.random.default_rng(20261703).permutation(n)
    models = {"base": receipts.mean(1), "memory": receipts}
    target = (receipts - models["base"][:, None, :]).transpose(1, 0, 2).reshape(n, -1)
    for key, v in features.items():
        center = v.mean(0)
        a = unit(v - center)
        g = a @ a.T + 0.1 * np.eye(n)
        W = a.T @ np.linalg.solve(g, target)
        models["mu_" + key] = center
        models["w_" + key] = W
        if key == "semantic":
            models["shuf"] = a.T @ np.linalg.solve(g, target[shuf])
        if key in ("semantic", "lexical"):
            models["support_" + key] = a
    return models


def predict(features, w, logits):
    m = len(w["base"])
    n = len(logits)
    scores = {"native": np.broadcast_to(logits[:, 2], (m, n, 4)), "fixed": np.zeros((m, n, 4))}
    for k, x in features.items():
        a = unit(x - w["mu_" + k])
        scores[k] = (a @ w["w_" + k]).reshape(n, m, 4).transpose(1, 0, 2) + w["base"][:, None, :]
        if k == "semantic":
            scores["shuffled"] = (a @ w["shuf"]).reshape(n, m, 4).transpose(1, 0, 2) + w["base"][:, None, :]
        if k in ("semantic", "lexical"):
            ix = (a @ w["support_" + k].T).argmax(1)
            scores[k + "_nearest"] = w["memory"][:, ix]
    return scores
