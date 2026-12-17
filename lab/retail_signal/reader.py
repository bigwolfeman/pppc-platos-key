"""The detachable reader: an online pointwise logistic scorer of (public view, candidate action) -> P(paid reward = 1).

No example is retained. State is a sparse weight dict and per-feature update counts. Training uses only the single
scalar reward of the one action that was actually taken (no counterfactual label). Read-time choice is the argmax of
``logit + prior * [cand == documented] + kappa * uncertainty + jitter``.

Arms (same actor, same candidate vocabulary, same update rule; only the feature set or the gate values differ):

* ``typed``    features: (op, cand), (op, documented decision, cand), agree flag. No gate values.
* ``local``    typed features plus every public gate value and every gate-value pair, each with the candidate, and
               each gate value with the "cand agrees with the documented decision" flag.
* ``shuffled`` identical to ``local`` except every gate value is redrawn from its public vocabulary by a hash of the
               request. It has the same capacity and exploration schedule but no relevant locality.

Pseudocode::

    choose(case):  argmax_c  w.phi(case,c) + prior[c==d0] + kappa * mean_f 1/sqrt(1+n_f) + jitter(seed,request,c)
    update(case, c, r):
        p = sigmoid(w.phi(case,c) + prior[c==d0]);  for f in phi: w_f += eta*(r-p); n_f += 1
        w *= (1 - decay)                              # passive forgetting; no window or change signal
"""

from __future__ import annotations

import hashlib
import json
import math

from .gates import VOCAB, Case

ARMS = ("docs", "typed", "local", "shuffled")
ETA = 0.4
DECAY = 0.003
PRIOR = 1.5
KAPPA = 0.8
JITTER = 0.25


def _u(*parts) -> float:
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def shuffled_gates(case: Case, key: str) -> tuple:
    out = []
    for g, v in case.gates:
        voc = VOCAB.get(g)
        out.append((g, voc[int(_u("shuf", key, g) * len(voc))] if voc else v))
    return tuple(out)


def features(case: Case, cand: str, arm: str, key: str = "") -> list:
    op, agree = case.op, cand == case.d0
    f = [f"c|{op}|{cand}", f"d|{op}|{case.d0}|{cand}"]
    if agree:
        f.append(f"A|{op}")
    if arm == "typed":
        return f
    gates = shuffled_gates(case, key) if arm == "shuffled" else case.gates
    gv = [f"{g}={v}" for g, v in gates]
    for x in gv:
        f.append(f"g|{op}|{x}|{cand}")
        if agree:
            f.append(f"a|{op}|{x}")
    for i in range(len(gv)):
        for j in range(i + 1, len(gv)):
            f.append(f"p|{op}|{gv[i]}&{gv[j]}|{cand}")
            if agree:
                f.append(f"ap|{op}|{gv[i]}&{gv[j]}")
    return f


class Reader:
    def __init__(self, arm: str, seed: int = 0, w=None, n=None):
        if arm not in ARMS or arm == "docs":
            raise ValueError("unknown learning arm")
        self.arm, self.seed = arm, seed
        self.w = dict(w or {})
        self.n = dict(n or {})

    # -- read ---------------------------------------------------------------------------------
    def logit(self, case, cand, key="") -> float:
        return sum(self.w.get(x, 0.0) for x in features(case, cand, self.arm, key))

    def prob(self, case, cand, key="") -> float:
        z = self.logit(case, cand, key) + (PRIOR if cand == case.d0 else 0.0)
        return 1 / (1 + math.exp(-z))

    def scores(self, case, key="") -> dict:
        out = {}
        for c in case.cands:
            fs = features(case, c, self.arm, key)
            z = sum(self.w.get(x, 0.0) for x in fs)
            unc = sum(1 / math.sqrt(1 + self.n.get(x, 0)) for x in fs) / len(fs)
            jit = 0.0 if c == case.d0 else JITTER * _u("jit", self.seed, key, c)
            out[c] = z + (PRIOR if c == case.d0 else 0.0) + KAPPA * unc + jit
        return out

    def choose(self, case, key="") -> str:
        s = self.scores(case, key)
        best = max(s.values())
        top = [c for c in case.cands if s[c] >= best - 1e-12]
        return case.d0 if case.d0 in top else top[0]

    # -- write --------------------------------------------------------------------------------
    def update(self, case, cand, reward, key="") -> None:
        fs = features(case, cand, self.arm, key)
        p = self.prob(case, cand, key)
        g = ETA * (reward - p)
        keep = 1 - DECAY
        self.w = {k: v * keep for k, v in self.w.items() if abs(v * keep) > 1e-4}
        for x in fs:
            self.w[x] = self.w.get(x, 0.0) + g
            self.n[x] = self.n.get(x, 0) + 1

    # -- portable state -----------------------------------------------------------------------
    def dump(self) -> str:
        w = {k: round(v, 5) for k, v in sorted(self.w.items()) if round(v, 5) != 0}
        return json.dumps({"arm": self.arm, "seed": self.seed, "w": w, "n": dict(sorted(self.n.items()))}, separators=(",", ":"), sort_keys=True)

    @classmethod
    def load(cls, text: str) -> "Reader":
        o = json.loads(text)
        return cls(o["arm"], o["seed"], o["w"], o["n"])
