"""One stream: public views, strictly budgeted logs, arms, scoring and per-stream gate evidence.

pseudocode
    P, T = publicize(practice texts), publicize(test texts)           # decision objects: text only
    for B: logs built by providers with budget B (gate, dec, full, bandit, null=random receipts)
           assert calls == len(log) == B
           arms fit on (P, log) -> decide(T) -> scorer (holds test digests) counts
    gates: oracle/coverage, poison, split, budget, receipt independence, test isolation
"""

from __future__ import annotations

import numpy as np

from lab.normalize import learn as L
from lab.normalize.arms import count, strata
from lab.normalize.world import KINDS, N_ACT

from . import logs as G
from .public import RandomReceiptProvider, ReceiptProvider, PUBLIC_FIELDS, PublicRec, poisoned, to_public

TAG_NULL, TAG_RANDOM = 15, 21


class Fixed:
    def __init__(self, fn):
        self.fn = fn

    def decide(self, recs):
        return [self.fn(r) for r in recs]


class RandomPick:
    """Reward-free input-only policy: uniform over valid expert outputs ('expert') or valid menu outputs ('menu')."""

    def __init__(self, key, mode):
        self.key, self.mode = key, mode

    def decide(self, recs):
        out = []
        for r in recs:
            c = L.uniq(r.expert_outs if self.mode == "expert" else r.outs)
            if not c:  # every expert output invalid: nothing to choose from, fall back to the E0 output
                out.append(r.expert_outs[0])
                continue
            rng = np.random.default_rng([*self.key, TAG_RANDOM, 0 if self.mode == "expert" else 1, r.idx])
            out.append(c[int(rng.integers(len(c)))])
        return out


def pairs_equal(a, b):
    return all(x.idx == y.idx and x.obs == y.obs and x.outs == y.outs and x.expert_outs == y.expert_outs
               for x, y in zip(a, b)) and len(a) == len(b)


def score(test, outs) -> dict:
    d = count(test, outs)
    d["off_n"] = d["off_ok"] = 0
    for r, o in zip(test, outs):
        if o not in r.expert_outs:
            d["off_n"] += 1
            d["off_ok"] += int(r.accepted(o))
    return d


def best_constant_outs(test):
    pick = {}
    for k in KINDS:
        rs = [r for r in test if r.obs.kind == k]
        pick[k] = max(range(N_ACT[k]), key=lambda a: (sum(r.accepted(r.outs[a]) for r in rs), -a))
    return [r.outs[pick[r.obs.kind]] for r in test]


def run_stream(stream: dict, budgets, seed_base: int, sidx: int, regime: str):
    practice, test = stream["practice"], stream["test"]
    key = (int(seed_base), int(sidx))
    gates = {}
    # ---- gate 1: oracle, public round trip, coverage (counted, not assumed)
    g1 = all(r.outs[r.true_action] == r.truth and r.accepted(r.truth) for r in practice + test)
    P = [to_public(i, r) for i, r in enumerate(practice)]
    T = [to_public(i, r) for i, r in enumerate(test)]
    g1 = g1 and all(p.outs == r.outs and p.expert_outs == r.expert_outs for p, r in zip(P + T, practice + test))
    gates["g1_oracle_roundtrip"] = bool(g1)
    # ---- gate 2: poisoned hidden fields do not change any public view; allowlisted fields only
    Pp = [to_public(i, poisoned(r)) for i, r in enumerate(practice)]
    Tp = [to_public(i, poisoned(r)) for i, r in enumerate(test)]
    gates["g2_public_view"] = bool(pairs_equal(P, Pp) and pairs_equal(T, Tp)
                                   and tuple(PublicRec.__dataclass_fields__) == PUBLIC_FIELDS)
    # ---- gate 3: split
    gates["g3_split"] = bool(not {r.source for r in practice} & {r.source for r in test}
                             and not {r.obs.text for r in practice} & {r.obs.text for r in test})
    digests = [r.digest for r in practice]
    perm = digests[1:] + digests[:1]
    bmax = max(budgets)

    def real(B, ds=digests):
        return ReceiptProvider(B, ds)

    def null_log(B, recs):
        prov = RandomReceiptProvider(B, np.random.default_rng([*key, TAG_NULL]), L.NULL_P)
        G.run_dec(recs, prov, (*key, 5))
        return prov

    rows, diag = [], []
    g4 = True
    g5a = g5c = True
    g8 = True
    ref, pending = {}, []
    # reward-free and privileged arms (B = 0)
    fixed = {
        "frozen_e0": Fixed(lambda r: r.expert_outs[0]),
        "random_expert": RandomPick(key, "expert"),
        "random_valid": RandomPick(key, "menu"),
    }
    cover = score(test, [r.expert_outs[0] for r in test])
    scored = {name: arm.decide(T) for name, arm in fixed.items()}
    scored["rule_oracle"] = [r.truth for r in test]
    scored["menu_oracle"] = [next((o for o in r.expert_outs if r.accepted(o)), r.expert_outs[0]) for r in test]
    scored["best_constant"] = best_constant_outs(test)
    for name, outs in scored.items():
        rows.append({"regime": regime, "stream": sidx, "arm": name, "B": 0, "receipts": 0, "records": 0,
                     **score(test, outs)})
    for name, arm in fixed.items():  # gate 5b/8: same decisions when every hidden field is poisoned
        g5a = g5a and arm.decide(Tp) == scored[name]

    for B in budgets:
        provs = {"gate": real(B), "dec": real(B), "full": real(B), "bandit": real(B)}
        G.run_gate(P, provs["gate"])
        G.run_dec(P, provs["dec"], (*key, 3))
        G.run_full(P, provs["full"])
        G.run_bandit(P, provs["bandit"], (*key, 4))
        pn = null_log(B, P)
        pn_poison = null_log(B, Pp)  # a null log built from poisoned views
        logs_ = {k: v.events for k, v in provs.items()}
        logs_["null"] = pn.events
        for k, v in list(provs.items()) + [("null", pn)]:
            g4 = g4 and v.calls == len(v.events) == B and len(set((i, o) for i, o, _ in v.events)) == B
        g5a = g5a and pn.events == pn_poison.events and pn._digests is None
        if B == bmax:
            ref = logs_
        pending.append((B, logs_))
        arms = {
            "gate_only": (L.Decomposed(P, logs_["gate"], residual=False), "gate"),
            "decomposed": (L.Decomposed(P, logs_["dec"]), "dec"),
            "decomposed_no_residual": (L.Decomposed(P, logs_["dec"], residual=False), "dec"),
            "value_all": (L.ValueModel(P, logs_["dec"]), "dec"),
            "direct_full": (L.ValueModel(P, logs_["full"]), "full"),
            "direct_bandit": (L.ValueModel(P, logs_["bandit"]), "bandit"),
            "typed_table": (L.Table(P, logs_["full"], [L.typed_key, L.hint_key, L.kind_key]), "full"),
            "kind_table": (L.Table(P, logs_["full"], [L.kind_key]), "full"),
            "source_id_table": (L.Table(P, logs_["full"], [L.src_key]), "full"),
            "null_decomposed": (L.Decomposed(P, logs_["null"]), "null"),
            "null_value_all": (L.ValueModel(P, logs_["null"]), "null"),
        }
        for name, (arm, lg) in arms.items():
            outs = arm.decide(T)
            g8 = g8 and arm.decide(Tp) == outs  # gate 8: hidden test fields (poisoned) change nothing
            rows.append({"regime": regime, "stream": sidx, "arm": name, "B": B, "receipts": len(logs_[lg]),
                         "records": len({e[0] for e in logs_[lg]}), **score(test, outs)})
        # gate 5c: positive control. The real logs must respond to the digests (permuted digests change them).
        alt = ReceiptProvider(B, perm)
        G.run_dec(P, alt, (*key, 3))
        alt2 = ReceiptProvider(B, perm)
        G.run_gate(P, alt2)
        g5c = g5c and (alt.events != logs_["dec"] or alt2.events != logs_["gate"])
        ex = L.executed(logs_["dec"])
        af = sum(1 for i, e in ex.items() if all(o in e for o in L.uniq(P[i].expert_outs))
                 and not any(e[o] for o in L.uniq(P[i].expert_outs)))
        diag.append({"regime": regime, "stream": sidx, "B": B, "dec_records": len(ex), "dec_all_fail": af,
                     "gate_records": len(L.executed(logs_["gate"])), "full_records": len(L.executed(logs_["full"])),
                     "bandit_records": len(L.executed(logs_["bandit"])),
                     "dec_accept": sum(e[2] for e in logs_["dec"]), "null_accept": sum(e[2] for e in logs_["null"]),
                     "null_true_accept": sum(practice[i].accepted(o) for i, o, _ in logs_["null"]),
                     "test_n": cover["n"], "test_e0_n": cover["e0_n"], "test_ad_n": cover["ad_n"],
                     "test_af_n": cover["af_n"]})
    # gate 4 prefix: every log(B) is a prefix of the log at the largest budget
    for B, lg in pending:
        for k, ev in lg.items():
            g4 = g4 and ev == ref[k][:B]
    gates["g4_budget"] = bool(g4)
    gates["g5_independence"] = bool(g5a and g5c)
    gates["g5a_null_and_reward_free_invariant"] = bool(g5a)
    gates["g5c_positive_control_logs_respond"] = bool(g5c)
    gates["g8_test_isolation"] = bool(g8)
    return rows, diag, gates
