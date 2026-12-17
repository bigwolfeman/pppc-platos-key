"""The L1 pointwise reader with a signed evidence term ``kappa``.

The L1 class hard-codes kappa = +0.8 (a bonus for rarely tried candidates). Here kappa is a parameter, so one class
gives the optimistic arm (+0.8, bit-equal to the L1 reader, tested) and the conservative arm (-0.8, a lower confidence
bound: a rarely tried candidate is penalised, so an override needs evidence).

Pseudocode::

    score(c)  = w.phi(case,c) + prior*[c==d0] + kappa * mean_f 1/sqrt(1+n_f) + jitter(seed,request,c)*[c != d0]
    choose    = argmax score, ties to d0
    update    = unchanged from L1 (one scalar reward of the taken action; passive decay; no phase or window signal)
"""

from __future__ import annotations

import json
import math

from lab.retail_signal.reader import JITTER, KAPPA, PRIOR, Reader, _u

KAPPA_OPTIMISTIC = KAPPA  # +0.8, the L1 value
KAPPA_CONSERVATIVE = -KAPPA
ARMS = {
    "docs": None,
    "local_optimistic": ("local", KAPPA_OPTIMISTIC),
    "local_conservative": ("local", KAPPA_CONSERVATIVE),
    "typed_conservative": ("typed", KAPPA_CONSERVATIVE),
}
LEARNERS = tuple(a for a in ARMS if a != "docs")


class GuardReader(Reader):
    def __init__(self, arm: str, seed: int = 0, w=None, n=None, kappa: float = KAPPA_OPTIMISTIC):
        super().__init__(arm, seed, w, n)
        self.kappa = float(kappa)

    def scores(self, case, key="") -> dict:
        from lab.retail_signal.reader import features

        out = {}
        for c in case.cands:
            fs = features(case, c, self.arm, key)
            z = sum(self.w.get(x, 0.0) for x in fs)
            unc = sum(1 / math.sqrt(1 + self.n.get(x, 0)) for x in fs) / len(fs)
            jit = 0.0 if c == case.d0 else JITTER * _u("jit", self.seed, key, c)
            out[c] = z + (PRIOR if c == case.d0 else 0.0) + self.kappa * unc + jit
        return out

    def dump(self) -> str:
        w = {k: round(v, 5) for k, v in sorted(self.w.items()) if round(v, 5) != 0}
        return json.dumps({"arm": self.arm, "kappa": self.kappa, "seed": self.seed, "w": w, "n": dict(sorted(self.n.items()))}, separators=(",", ":"), sort_keys=True)

    @classmethod
    def load(cls, text: str) -> "GuardReader":
        o = json.loads(text)
        return cls(o["arm"], o["seed"], o["w"], o["n"], o["kappa"])
