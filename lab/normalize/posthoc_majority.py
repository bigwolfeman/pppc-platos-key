"""Post-hoc, unregistered check: accuracy of a no-receipt majority vote of the three experts minus E0 on the trial seeds.
usage: python -m lab.normalize.posthoc_majority   (prints regime, mean difference, 95% interval, streams positive)"""

from collections import Counter

import numpy as np

from . import stats as S
from .world import make_stream


def majority(r):
    c = Counter(o for o in r.expert_outs if o is not None)
    if not c:
        return None
    top = max(c.values())
    cand = [o for o in c if c[o] == top]
    return r.expert_outs[0] if r.expert_outs[0] in cand else cand[0]


if __name__ == "__main__":
    for regime in ("inherited", "novel"):
        d = []
        for s in range(32):
            t = make_stream(20261217, s, regime)["test"]
            d.append(np.mean([r.accepted(majority(r)) for r in t]) - np.mean([r.accepted(r.expert_outs[0]) for r in t]))
        d = np.array(d)
        print(regime, S.boot_ci(d), int((d > 0).sum()))
