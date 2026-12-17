"""Closed-form ridge. Sparse lexical and dense LM Gram matrices; no access to intent identity."""

import numpy as np

from lab.deadline.learn import tokens, vocab


def sparse(texts, kind, book):
    # postings fitted independently of the audit batch
    columns = [[] for _ in book]
    norm = np.zeros(len(texts))
    for i, text in enumerate(texts):
        for k, count in tokens(text, kind).items():
            if k in book:
                j, idf = book[k]
                v = idf * count
                columns[j].append((i, v))
                norm[i] += v * v
    scale = np.sqrt(np.maximum(norm, 1.0e-24))
    out = []
    for col in columns:
        ix = np.array([i for i, _ in col], dtype=int)
        out.append((ix, np.array([v for _, v in col]) / scale[ix]))
    return out, (norm > 0).astype(float)


def dot(a, b, n, m):
    out = np.zeros((n, m))
    for (i, x), (j, y) in zip(a, b, strict=True):
        if len(i) and len(j):
            out[np.ix_(i, j)] += np.outer(x, y)
    return out


def center(K, C, lengths):
    mu = K.mean(0)
    mean = float(mu.mean())
    kc = K - mu - mu[:, None] + mean
    cm = C.mean(1)
    cross = C - mu - cm[:, None] + mean
    s = np.sqrt(np.maximum(np.diag(kc), 1e-24))
    t = np.sqrt(np.maximum(lengths + mean - 2 * cm, 1e-24))
    return kc / s[:, None] / s, cross / t[:, None] / s


def grams(x, texts, z=None, queries=None):
    # For a fit, reuse the training matrix as a placeholder for an empty audit.
    n = len(x)
    m = len(z) if z is not None else 0
    mix = None
    for kind in ("word", "char"):
        book = vocab(texts, kind)
        a, _ = sparse(texts, kind, book)
        b, diag = sparse(queries if m else [], kind, book)
        k = dot(a, a, n, n)
        c = dot(b, a, m, n)
        if mix is None:
            mix = (k, c, diag)
        else:
            mix = tuple((p + q) / 2 for p, q in zip(mix, (k, c, diag), strict=True))
        yield kind, center(k, c, diag)
    yield "lexical", center(*mix)
    for name, layer, view in [
        ("head", 3, None),
        ("early", 0, None),
        ("middle", 1, None),
        ("late", 2, None),
        ("raw", 3, 0),
        ("op", 3, 1),
    ]:
        a = x[:, :, layer].mean(1) if view is None else x[:, view, layer]
        b = (z[:, :, layer].mean(1) if view is None else z[:, view, layer]) if m else np.empty((0, x.shape[-1]))
        yield name, center(a @ a.T, b @ a.T, (b * b).sum(1))


def train(x, texts, y):
    if y.shape[1:] != (len(x), 4) or not np.all(y.sum(2) == 1):
        raise ValueError("labels")
    target = (y - y.mean(1)[:, None, :]).transpose(1, 0, 2).reshape(len(x), -1)
    w = {"base": y.mean(1), "nearest": y}
    for k, (a, _) in grams(x, texts):
        mat = a + 0.1 * np.eye(len(x))
        w[k] = np.linalg.solve(mat, target)
        if k == "head":
            w["shuffled"] = np.linalg.solve(mat, target[np.random.default_rng(20261714).permutation(len(x))])
    return w


def choose(x, texts, z, queries, w):
    n = len(z)
    r = len(w["base"])
    out = {"fixed": np.zeros((r, n), dtype="u1")}
    for key, (_, C) in grams(x, texts, z, queries):
        for k in [key, "shuffled"] if key == "head" else [key]:
            v = (C @ w[k]).reshape(n, r, 4).transpose(1, 0, 2) + w["base"][:, None, :]
            if not np.isfinite(v).all():
                raise ValueError("margin")
            out[k] = v.argmax(2).astype("u1")
            out[k + "_outside"] = (2 + v[:, :, 2:].argmax(2)).astype("u1")
        if key in ("head", "middle", "lexical"):
            out[key + "_nearest"] = w["nearest"][:, C.argmax(1)].argmax(2).astype("u1")
    return out
