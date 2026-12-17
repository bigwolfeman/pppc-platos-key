"""Receipt-log policies. Each loop checks the remaining budget before every call: a log has exactly the
charged receipts, never an executed remainder. Random choices are keyed by record, so log(B) is a prefix of log(B').

pseudocode
    gate:   for record: for each distinct valid expert output: submit
    dec:    gate; if every expert output was rejected: up to PROBE_CAP distinct other valid outputs, random order, stop at accept
    full:   for record: every distinct valid output
    bandit: 4 sweeps; per record one random not-yet-submitted valid output
"""

from __future__ import annotations

import numpy as np

from lab.normalize.learn import PROBE_CAP, uniq

TAG_PROBE, TAG_BANDIT = 11, 13


def run_gate(P, prov):
    for r in P:
        for o in uniq(r.expert_outs):
            if prov.remaining == 0:
                return prov.events
            prov.submit(r.idx, o)
    return prov.events


def run_dec(P, prov, key):
    for r in P:
        ex = uniq(r.expert_outs)
        ok = False
        for o in ex:
            if prov.remaining == 0:
                return prov.events
            ok = prov.submit(r.idx, o) or ok
        if not ok:
            cands = [o for o in uniq(r.outs) if o not in ex]
            np.random.default_rng([*key, TAG_PROBE, r.idx]).shuffle(cands)
            for o in cands[:PROBE_CAP]:
                if prov.remaining == 0:
                    return prov.events
                if prov.submit(r.idx, o):
                    break
    return prov.events


def run_full(P, prov):
    for r in P:
        for o in uniq(r.outs):
            if prov.remaining == 0:
                return prov.events
            prov.submit(r.idx, o)
    return prov.events


def run_bandit(P, prov, key, sweeps=4):
    done = {r.idx: set() for r in P}
    for s in range(sweeps):
        for r in P:
            c = [o for o in uniq(r.outs) if o not in done[r.idx]]
            if not c:
                continue
            if prov.remaining == 0:
                return prov.events
            o = c[int(np.random.default_rng([*key, TAG_BANDIT, s, r.idx]).integers(len(c)))]
            done[r.idx].add(o)
            prov.submit(r.idx, o)
    return prov.events
