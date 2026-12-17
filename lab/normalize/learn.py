"""Receipt logs and learners (per kind). NumPy only.

pseudocode
    log = ordered receipt events (record index, submitted output, accepted?); budget B = the first B events
    labels(record) = {output: accepted}; an action is labelled when its output was submitted or is invalid (free fail)
    gate:      per expert j, ridge logistic on disagreement records with >=1 accepted expert; pick output with best score
    detector:  ridge logistic p(no expert output accepted | x) on records with complete expert receipts
    residual:  per action a, ridge logistic on all-fail records only
    decomposed decide(x): if detector(x) > 0.5 and a residual action outside the expert outputs exists -> argmax q(x,a) else gate
    value_all: per action a, ridge logistic on every labelled (record, action) pair
    table:     majority accepted action per key
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .world import KINDS, N_ACT, Rec, attrs

L2 = 1.0
NEWTON = 8
E0_BONUS = 0.05
DET_THRESHOLD = 0.5
PROBE_CAP = 3
LEX_MAX = 400


# ---------------------------------------------------------------- tokens and vocab
def typed_tokens(r: Rec) -> list[str]:
    c = r.cache.get("tt")
    if c is None:
        a, h = attrs(r.obs), r.obs.hint
        c = ["h=" + h] + [f"{k}={v}" for k, v in a.items()] + [f"h={h}|{k}={v}" for k, v in a.items()]
        r.cache["tt"] = c
    return c


def lexical_tokens(r: Rec) -> list[str]:
    c = r.cache.get("lt")
    if c is None:
        t = re.sub(r"\s+", " ", r.obs.text.replace(r.obs.src, "SRC").lower())
        c = sorted({"w=" + w for w in re.findall(r"[a-z]+", t)} | {"c=" + t[i:i + 3] for i in range(len(t) - 2)})
        r.cache["lt"] = c
    return c


class Vocab:
    def __init__(self, tok, recs, min_df=1, max_features=None):
        df = Counter(t for r in recs for t in set(tok(r)))
        keep = [t for t, n in df.most_common() if n >= min_df]
        if max_features:
            keep = keep[:max_features]
        self.tok, self.index = tok, {t: i + 1 for i, t in enumerate(sorted(keep))}

    def X(self, recs) -> np.ndarray:
        m = np.zeros((len(recs), len(self.index) + 1))
        m[:, 0] = 1.0
        for i, r in enumerate(recs):
            for t in self.tok(r):
                j = self.index.get(t)
                if j:
                    m[i, j] = 1.0
        return m


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = L2) -> np.ndarray:
    d = X.shape[1]
    w = np.zeros(d)
    for _ in range(NEWTON):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * w
        h = (X.T * (p * (1 - p))) @ X + l2 * np.eye(d)
        w = w - np.linalg.solve(h, g)
    return w


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ---------------------------------------------------------------- receipt logs (event = (record index, output, accepted))
def uniq(xs):
    seen, out = set(), []
    for x in xs:
        if x is not None and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def log_gate(recs, bmax):
    ev = []
    for i, r in enumerate(recs):
        for o in uniq(r.expert_outs):
            ev.append((i, o, r.accepted(o)))
        if len(ev) >= bmax:
            break
    return ev[:bmax]


NULL_P = 0.3  # accept rate of the random-receipt null control


def log_dec(recs, bmax, rng, acc=None):
    """acc(rec, output) -> accepted; default is the real downstream receipt. The null control passes a random one."""
    acc = acc or (lambda r, o: r.accepted(o))
    ev = []
    for i, r in enumerate(recs):
        ex = uniq(r.expert_outs)
        ok = False
        for o in ex:
            a = acc(r, o)
            ev.append((i, o, a))
            ok = ok or a
        if not ok:
            cands = [o for o in uniq(r.outs) if o not in ex]
            rng.shuffle(cands)
            for o in cands[:PROBE_CAP]:
                a = acc(r, o)
                ev.append((i, o, a))
                if a:
                    break
        if len(ev) >= bmax:
            break
    return ev[:bmax]


def log_full(recs, bmax):
    ev = []
    for i, r in enumerate(recs):
        for o in uniq(r.outs):
            ev.append((i, o, r.accepted(o)))
        if len(ev) >= bmax:
            break
    return ev[:bmax]


def log_bandit(recs, bmax, rng):
    ev, done = [], [set() for _ in recs]
    for _ in range(4):  # sweeps; later sweeps submit a not-yet-submitted output
        for i, r in enumerate(recs):
            c = [o for o in uniq(r.outs) if o not in done[i]]
            if not c:
                continue
            o = c[int(rng.integers(len(c)))]
            done[i].add(o)
            ev.append((i, o, r.accepted(o)))
            if len(ev) >= bmax:
                return ev
    return ev


def executed(events) -> dict:
    ex: dict = {}
    for i, o, ok in events:
        ex.setdefault(i, {})[o] = ok
    return ex


def labels(r: Rec, ex_i: dict) -> dict:
    """action -> 0/1 for actions whose output was submitted (invalid outputs are free failures, left out)."""
    return {a: int(ex_i[o]) for a, o in enumerate(r.outs) if o is not None and o in ex_i}


def by_kind(recs, idx):
    out = {k: [] for k in KINDS}
    for i in idx:
        out[recs[i].obs.kind].append(i)
    return out


def _pick(r: Rec, scores: dict, e0out) -> str | None:
    """scores: action -> value; choose best, ties to the E0 output."""
    best, bo = -1e18, e0out
    for a, s in scores.items():
        o = r.outs[a]
        s2 = s + (1e-9 if o == e0out else 0.0)
        if s2 > best:
            best, bo = s2, o
    return bo


# ---------------------------------------------------------------- learners
class ValueModel:
    """per kind, per action ridge logistic on every labelled (record, action) pair."""

    def __init__(self, train, events, tok=typed_tokens, min_df=1, max_features=None):
        self.tok = tok
        ex = executed(events)
        self.w, self.vocab = {}, {}
        for k, idx in by_kind(train, ex.keys()).items():
            if not idx:
                continue
            recs = [train[i] for i in idx]
            v = Vocab(tok, recs, min_df, max_features)
            X = v.X(recs)
            lab = [labels(train[i], ex[i]) for i in idx]
            self.vocab[k] = v
            for a in range(N_ACT[k]):
                rows = [j for j, d in enumerate(lab) if a in d]
                if rows:
                    self.w[(k, a)] = fit_logreg(X[rows], np.array([lab[j][a] for j in rows], float))

    def decide(self, recs):
        out = [None] * len(recs)
        for k in KINDS:
            idx = [i for i, r in enumerate(recs) if r.obs.kind == k]
            if not idx:
                continue
            ws = {a: self.w[(k, a)] for a in range(N_ACT[k]) if (k, a) in self.w}
            X = self.vocab[k].X([recs[i] for i in idx]) if ws else None
            for n, i in enumerate(idx):
                r = recs[i]
                sc = {a: float(sigmoid(X[n] @ w)) for a, w in ws.items() if r.outs[a] is not None}
                out[i] = _pick(r, sc, r.expert_outs[0]) if sc else r.expert_outs[0]
        return out


class Decomposed:
    """gate on disagreements + detector + residual on all-fail records. residual=False gives the gate alone."""

    def __init__(self, train, events, residual=True):
        self.residual = residual
        ex = executed(events)
        self.gate, self.det, self.res, self.vocab = {}, {}, {}, {}
        for k, idx in by_kind(train, ex.keys()).items():
            if not idx:
                continue
            recs = [train[i] for i in idx]
            v = Vocab(typed_tokens, recs)
            X = v.X(recs)
            self.vocab[k] = v
            comp, gate_rows, allfail = [], [], []
            for n, i in enumerate(idx):
                r = train[i]
                eo = uniq(r.expert_outs)
                done = all(o in ex[i] for o in eo)
                comp.append(done)
                if not done:
                    allfail.append(False)
                    continue
                ok = [ex[i][o] for o in eo]
                allfail.append(not any(ok))
                if len(eo) >= 2 and any(ok):
                    gate_rows.append(n)
            if len(gate_rows) >= 2:
                for j in range(3):
                    y = np.array([float(ex[idx[n]].get(train[idx[n]].expert_outs[j], False)) for n in gate_rows])
                    self.gate[(k, j)] = fit_logreg(X[gate_rows], y)
            if not residual:
                continue
            crows = [n for n, c in enumerate(comp) if c]
            if len(crows) >= 2:
                self.det[k] = fit_logreg(X[crows], np.array([float(allfail[n]) for n in crows]))
            arows = [n for n, f in enumerate(allfail) if f]
            lab = {n: labels(train[idx[n]], ex[idx[n]]) for n in arows}
            for a in range(N_ACT[k]):
                rows = [n for n in arows if a in lab[n]]
                y = np.array([lab[n][a] for n in rows], float)
                if len(rows) >= 2 and y.sum() >= 1:
                    self.res[(k, a)] = fit_logreg(X[rows], y)

    def decide(self, recs):
        out = [r.expert_outs[0] for r in recs]
        for k in KINDS:
            idx = [i for i, r in enumerate(recs) if r.obs.kind == k]
            if not idx or k not in self.vocab:
                continue
            X = self.vocab[k].X([recs[i] for i in idx])
            for n, i in enumerate(idx):
                r = recs[i]
                if self.residual and k in self.det and sigmoid(X[n] @ self.det[k]) > DET_THRESHOLD:
                    eo = set(uniq(r.expert_outs))
                    sc = {a: float(sigmoid(X[n] @ self.res[(k, a)])) for a in range(N_ACT[k])
                          if (k, a) in self.res and r.outs[a] is not None and r.outs[a] not in eo}
                    if sc:
                        out[i] = _pick(r, sc, None)
                        continue
                if (k, 0) in self.gate:
                    best, bo = -1.0, r.expert_outs[0]
                    for j in range(3):
                        o = r.expert_outs[j]
                        if o is None:
                            continue
                        s = float(sigmoid(X[n] @ self.gate[(k, j)])) + (E0_BONUS if j == 0 else 0.0)
                        if s > best:
                            best, bo = s, o
                    out[i] = bo
        return out


class Table:
    """majority accepted action per key with back-off over `keys` (finest first).
    A level is used when some valid action has >= MIN_N labels in the cell; no usable level -> E0 output."""

    def __init__(self, train, events, keys):
        self.keys = keys
        ex = executed(events)
        self.t = [{} for _ in keys]
        for i, e in ex.items():
            r = train[i]
            for a, y in labels(r, e).items():
                for lv, key in enumerate(keys):
                    c = self.t[lv].setdefault(key(r), {}).setdefault(a, [0, 0])
                    c[0] += y
                    c[1] += 1

    def decide(self, recs):
        out = []
        for r in recs:
            res = r.expert_outs[0]
            for lv, key in enumerate(self.keys):
                d = self.t[lv].get(key(r))
                sc = {a: (c[0] + 0.5) / (c[1] + 1.0) for a, c in (d or {}).items()
                      if r.outs[a] is not None and c[1] >= MIN_N}
                if sc:
                    res = _pick(r, sc, r.expert_outs[0])
                    break
            out.append(res)
        return out


MIN_N = 3


def typed_key(r):
    return (r.obs.kind, r.obs.hint, tuple(sorted(attrs(r.obs).items())))


def hint_key(r):
    return (r.obs.kind, r.obs.hint)


def kind_key(r):
    return (r.obs.kind,)


def src_key(r):
    return (r.obs.kind, r.obs.src)
