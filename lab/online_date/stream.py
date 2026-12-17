"""One mapping block: matched streams for every learner. Evaluator side (holds tables); learners see x, a, bit only."""

from dataclasses import dataclass

import numpy as np

from . import learners as L
from .features import serve_features, stream_features
from .provider import PrivilegedProvider, StrictProvider
from .world import block_draws


@dataclass
class Corpus:
    xp: np.ndarray  # [T, d] float32 raw practice rows, original job order
    xa: np.ndarray  # [Na, d] float32 raw test rows
    y_prac: np.ndarray  # [workspaces, T, 4] receipt table (evaluator only)
    y_aud: np.ndarray  # [workspaces, Na, 4]
    intents_a: np.ndarray  # [Na] evaluator only
    n_intents: int


def play(bank, provider, X, u1, u2, prefixes=(), on_prefix=None, start=0):
    """The learner loop. Learner sees (x), then (x, a, bit); nothing else. Returns actions and greedy shadows."""
    T = len(X)
    acts = np.zeros((bank.R, T), dtype=np.int8)
    shadow = np.zeros((bank.R, T), dtype=np.int8)
    full = isinstance(provider, PrivilegedProvider)
    for t in range(start, T):
        x = X[t]
        a, greedy = bank.act(x, u1[t], u2[t])
        if full:
            bank.update_full(x, provider.query_full(t))
        else:
            bank.update(x, a, provider.query(t, a))
        acts[:, t], shadow[:, t] = a, greedy
        if on_prefix is not None and t + 1 in prefixes:
            on_prefix(bank, t + 1)
    return acts, shadow


def _metrics(logits, truth_a, fixed_ok, intents, n_intents):
    """logits [Na,R,4]; truth_a [R,Na]; returns per-replica unseen metrics (evaluator side)."""
    greedy = logits.argmax(2).T  # [R,Na]
    ok = greedy == truth_a
    z = logits.astype(np.float64)
    z -= z.max(2, keepdims=True)
    p = np.exp(z)
    p /= p.sum(2, keepdims=True)
    ptrue = np.take_along_axis(p, truth_a.T[:, :, None], 2)[:, :, 0].mean(0)
    onehot = np.eye(n_intents, dtype=np.float32)[intents]
    share = np.stack([(greedy == k).mean(1) for k in range(4)], 1).max(1)
    return {
        "correct": ok.sum(1).astype(np.float64),
        "better": (ok & ~fixed_ok).sum(1).astype(np.float64),
        "worse": (~ok & fixed_ok).sum(1).astype(np.float64),
        "ptrue": ptrue,
        "maxshare": share,
        "intent": ok.astype(np.float32) @ onehot,
    }


def _stack(per_prefix):
    keys = per_prefix[0].keys()
    return {k: np.stack([m[k] for m in per_prefix], 1) for k in keys}  # [R, P, ...]


def windows(hit, prefixes):
    edges = [0, *prefixes]
    return np.stack([hit[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:], strict=True)], 1).astype(np.float64)


def run_block(block, corpus, spec):
    """spec: dict(prefixes, noise, arms=[(name, rule, eta)], eps, alpha, ridge_lambda). Returns {arm: metrics}."""
    prefixes = tuple(spec["prefixes"])
    noise = list(spec["noise"])
    T = len(corpus.xp)
    perm, u1, u2, v = block_draws(block, T)
    X, cs = stream_features(corpus.xp[perm])
    ws = slice(4 * block, 4 * block + 4)
    tab = corpus.y_prac[ws][:, perm]  # [4,T,4]
    truth = tab.argmax(2)  # [4,T] evaluator only
    ya = corpus.y_aud[ws]
    truth_a = ya.argmax(2)
    fixed_ok = ya[:, :, 0].astype(bool)
    xa = {p: serve_features(corpus.xa, cs, p) for p in prefixes}
    d = X.shape[1]
    out = {}

    def evaluate_into(store, truth_r, fixed_r):
        def hook(bank, p):
            store.append(_metrics(bank.audit(xa[p]), truth_r, fixed_r, corpus.intents_a, corpus.n_intents))

        return hook

    # no-learning controls (no receipts charged)
    fixed_hit = tab[:, :, 0].astype(bool)
    first = np.zeros((len(corpus.xa), 4, 4), dtype=np.float32)
    first[:, :, 0] = 1.0  # logits that always pick action 0
    fixed_m = _metrics(first, truth_a, fixed_ok, corpus.intents_a, corpus.n_intents)
    out["fixed_first"] = {
        **{k: np.repeat(v[:, None], len(prefixes), 1) for k, v in fixed_m.items()},
        "realized": windows(fixed_hit, prefixes),
        "shadow": windows(fixed_hit, prefixes),
        "calls": 0,
    }
    a_uni = np.minimum((4 * u1).astype(int), 3)
    uni_hit = tab[np.arange(4)[:, None], np.arange(T)[None, :], a_uni[None, :]].astype(bool)
    uni_m = {k: np.repeat(v[:, None], len(prefixes), 1) for k, v in fixed_m.items()}
    uni_m["correct"] = np.full((4, len(prefixes)), 0.25 * len(corpus.xa))  # expectation of a uniform policy
    uni_m["ptrue"] = np.full((4, len(prefixes)), 0.25)
    uni_m["better"] = uni_m["worse"] = np.zeros((4, len(prefixes)))
    uni_m["maxshare"] = np.full((4, len(prefixes)), 0.25)
    out["uniform_random"] = {**uni_m, "realized": windows(uni_hit, prefixes), "shadow": windows(uni_hit, prefixes),
                             "calls": 0}

    # one-receipt learners: replicas = noise x rotation
    R = 4 * len(noise)
    q = np.repeat(np.array(noise, dtype=np.float64), 4)
    tab_r = np.tile(tab, (len(noise), 1, 1))
    truth_r, ta_r, fx_r = np.tile(truth, (len(noise), 1)), np.tile(truth_a, (len(noise), 1)), np.tile(fixed_ok,
                                                                                                     (len(noise), 1))
    for name, rule, eta in spec["arms"]:
        priv = rule in L.PRIVILEGED
        if priv:
            bank = L.Bank(rule, eta, 4, d, spec["eps"], spec["alpha"])
            prov = PrivilegedProvider(tab, np.zeros(4), v)
            tr, tar, fx = truth, truth_a, fixed_ok
        else:
            bank = L.Bank(rule, eta, R, d, spec["eps"], spec["alpha"])
            prov = StrictProvider(tab_r, q, v)
            tr, tar, fx = truth_r, ta_r, fx_r
        store = []
        acts, shadow = play(bank, prov, X, u1, u2, prefixes, evaluate_into(store, tar, fx))
        m = _stack(store)
        m["realized"] = windows(acts == tr, prefixes)
        m["shadow"] = windows(shadow == tr, prefixes)
        m["calls"] = prov.calls
        out[name] = m

    # offline privileged ridge (not an acting policy)
    gram = X @ X.T
    store = []
    for p in prefixes:
        s = L.ridge_scores(X[:p], truth[:, :p].T, xa[p], spec["ridge_lambda"], gram)
        store.append(_metrics(s, truth_a, fixed_ok, corpus.intents_a, corpus.n_intents))
    m = _stack(store)
    m["ptrue"] = np.full((4, len(prefixes)), np.nan)  # ridge scores are not probabilities
    m["realized"] = np.full((4, len(prefixes)), np.nan)
    m["shadow"] = np.full((4, len(prefixes)), np.nan)
    m["calls"] = 4 * 4 * T
    out["ridge_privileged"] = m
    return out
