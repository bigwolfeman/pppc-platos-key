"""One stream: build receipt logs, fit every arm at every budget, score on fresh-source test records.

pseudocode
    logs = gate/dec/full/bandit receipt sequences on the shuffled practice pool (budget B = first B events)
    for B: fit arms on log[:B]; decide test records, flip pairs and hint-permuted test records; count by stratum
    privileged arms (rule oracle, menu oracle, best constant) never touch receipts
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import learn as L
from .world import KINDS, N_ACT, Rec


class Fixed:
    def __init__(self, fn):
        self.fn = fn

    def decide(self, recs):
        return [self.fn(r) for r in recs]


def strata(r: Rec) -> str:
    if r.accepted(r.expert_outs[0]):
        return "e0"
    return "ad" if any(r.accepted(o) for o in r.expert_outs) else "af"


def count(recs, outs) -> dict:
    d = {"n": 0, "ok": 0, "e0_n": 0, "e0_ok": 0, "ad_n": 0, "ad_ok": 0, "af_n": 0, "af_ok": 0, "inf_n": 0,
         "inf_ok": 0, "fc": 0}
    for k in KINDS:
        d[f"{k}_n"] = d[f"{k}_ok"] = 0
    for r, o in zip(recs, outs):
        ok = int(r.accepted(o))
        s = strata(r)
        d["n"] += 1
        d["ok"] += ok
        d[s + "_n"] += 1
        d[s + "_ok"] += ok
        if len({x for x in r.outs if x is not None}) > 1:
            d["inf_n"] += 1
            d["inf_ok"] += ok
        d[f"{r.obs.kind}_n"] += 1
        d[f"{r.obs.kind}_ok"] += ok
        if s == "e0" and not ok and o != r.expert_outs[0]:
            d["fc"] += 1
    return d


def permute_hints(recs, codes):
    m = {c: codes[(i + 1) % len(codes)] for i, c in enumerate(codes)}
    out = []
    for r in recs:
        o = r.obs
        new = m[o.hint]
        text = o.text.replace(o.hint, new)
        out.append(dataclasses.replace(r, obs=dataclasses.replace(o, hint=new, text=text), cache={}))
    return out


def pair_flat(pairs):
    return [r for p in pairs for r in p]


def best_constant(test):
    pick = {}
    for k in KINDS:
        rs = [r for r in test if r.obs.kind == k]
        pick[k] = max(range(N_ACT[k]), key=lambda a: (sum(r.accepted(r.outs[a]) for r in rs), -a))
    return Fixed(lambda r: r.outs[pick[r.obs.kind]])


def run_stream(stream: dict, budgets, seed_base: int, sidx: int, regime: str) -> tuple[list, list]:
    practice, test, pairs = stream["practice"], stream["test"], stream["pairs"]
    codes = stream["world"]["codes"]
    # gates 1, 3: oracle accepted everywhere; split disjoint
    for r in practice + test + pair_flat(pairs):
        assert r.outs[r.true_action] == r.truth and r.accepted(r.truth)
    assert not {r.source for r in practice} & {r.source for r in test}
    assert not {r.obs.text for r in practice} & {r.obs.text for r in test}
    assert not {r.source for r in pair_flat(pairs)} & ({r.source for r in practice} | {r.source for r in test})
    bmax = max(budgets)
    rng = np.random.default_rng([int(seed_base), int(sidx), 1])
    gl, dl = L.log_gate(practice, bmax), L.log_dec(practice, bmax, rng)
    fl, bl = L.log_full(practice, bmax), L.log_bandit(practice, bmax, rng)
    nrng = np.random.default_rng([int(seed_base), int(sidx), 2])  # random-receipt null control: receipts ignore the output
    nl = L.log_dec(practice, bmax, nrng, acc=lambda r, o: bool(nrng.random() < L.NULL_P))
    flat, shuf = pair_flat(pairs), permute_hints(test, codes)
    rows, diag = [], []

    def score(name, arm, B, receipts, nrec):
        t_out = arm.decide(test)
        p_out = arm.decide(flat)
        s_out = arm.decide(shuf)
        d = count(test, t_out)
        d["hs_ok"] = sum(r.accepted(o) for r, o in zip(test, s_out))
        d["pair_n"] = len(pairs)
        d["pair_ok"] = sum(flat[2 * i].accepted(p_out[2 * i]) and flat[2 * i + 1].accepted(p_out[2 * i + 1])
                           for i in range(len(pairs)))
        d["pair_resp"] = sum(p_out[2 * i] != p_out[2 * i + 1] for i in range(len(pairs)))
        rows.append({"regime": regime, "stream": sidx, "arm": name, "B": B, "receipts": receipts, "records": nrec, **d})

    fixed = {
        "rule_oracle": Fixed(lambda r: r.truth),
        "menu_oracle": Fixed(lambda r: next((o for o in r.expert_outs if r.accepted(o)), r.expert_outs[0])),
        "frozen_e0": Fixed(lambda r: r.expert_outs[0]),
        "best_constant": best_constant(test),
    }
    for name, arm in fixed.items():
        score(name, arm, 0, 0, 0)
    for B in budgets:
        g, d_, f, b = gl[:B], dl[:B], fl[:B], bl[:B]
        assert max(len(g), len(d_), len(f), len(b)) <= B
        dec = L.Decomposed(practice, d_)
        arms = {
            "gate_only": (L.Decomposed(practice, g, residual=False), g),
            "decomposed": (dec, d_),
            "decomposed_no_residual": (L.Decomposed(practice, d_, residual=False), d_),
            "value_all": (L.ValueModel(practice, d_), d_),
            "direct_full": (L.ValueModel(practice, f), f),
            "direct_bandit": (L.ValueModel(practice, b), b),
            "typed_table": (L.Table(practice, f, [L.typed_key, L.hint_key, L.kind_key]), f),
            "kind_table": (L.Table(practice, f, [L.kind_key]), f),
            "source_id_table": (L.Table(practice, f, [L.src_key]), f),
            "lexical_full": (L.ValueModel(practice, f, tok=L.lexical_tokens, min_df=2, max_features=L.LEX_MAX), f),
        }
        if B == 512:
            arms["null_decomposed"] = (L.Decomposed(practice, nl[:B]), nl[:B])
            arms["null_value_all"] = (L.ValueModel(practice, nl[:B]), nl[:B])
        for name, (arm, ev) in arms.items():
            score(name, arm, B, len(ev), len({e[0] for e in ev}))
        ex = L.executed(d_)
        n_af = sum(1 for i, e in ex.items() if all(o in e for o in L.uniq(practice[i].expert_outs))
                   and not any(e[o] for o in L.uniq(practice[i].expert_outs)))
        n_dis = sum(1 for i, e in ex.items() if len(L.uniq(practice[i].expert_outs)) >= 2
                    and any(e.get(o) for o in L.uniq(practice[i].expert_outs)))
        diag.append({"regime": regime, "stream": sidx, "B": B, "dec_records": len(ex), "dec_all_fail": n_af,
                     "dec_gate_rows": n_dis, "gate_records": len(L.executed(g)),
                     "full_records": len(L.executed(f)), "bandit_records": len(L.executed(b))})
    return rows, diag
