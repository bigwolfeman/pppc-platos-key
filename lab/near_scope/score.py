"""Pure-numpy scoring for the nearby-semantic-changes plan. No model, no I/O.

Plan: [nearby semantic changes](../experiments/successes/2026-12-16-nearby-semantic-changes.md)

``report(costs, accepted, scores)`` takes one row per family and returns a JSON-safe dict.

Inputs (n families; 512 in the full run, 16 in the smoke run)::

    costs    float (n, 2, 2)  [family, meaning, plan]; meaning 0 = positive, 1 = inverted; plan 0 = scan, 1 = index;
                              strictly positive ticks
    accepted bool  (n, 6)     gate admission per style, in STYLES order; standard and benign are positive meaning,
                              near, far, explicit and number are inverted meaning
    scores   {arm: float (n, 6)}  finite margins; the arm chooses index iff margin > 0 (else scan).
                              ROUTED, ORIGINAL, TYPED and GATED are mandatory; extra arms are scored too.

Conventions::

    best(i, m)         = min over plans of costs[i, m]
    regret             = (chosen cost - best) / best, with the style's meaning m
    optimal            = chosen cost == best (a tied family counts optimal for either plan)
    strict reversal    = the best plan differs between meanings and neither meaning has a cost tie
    stable             = the best plan is the same in both meanings and neither meaning has a cost tie
    both_correct       = on strict reversals, the arm is optimal for standard AND for the inverted style
    false_switch       = on stable families, the arm's plan for the inverted style differs from its plan for standard

Output schema (every leaf is a plain int, float, bool, None, str, list or dict)::

    n, styles, arms                      sizes and orders (arms: mandatory first, extras sorted)
    primary   {name, mean, lo, hi, n, above_zero, below_zero}
                                          mean accept(near) - accept(far), all families, paired percentile bootstrap
    accepted  {counts: {style: k}, rates: {style: k / n}}
    eligible  {strict_reversal, stable, tied}   tied = a cost tie in either meaning (excluded from both others)
    by_arm    {arm: {optimal: {style: k}, regret: {style: mean}}}      k out of n
    switch    {arm: {style: {reversal_n, both_correct, stable_n, false_switch}}}   inverted styles only
    damage    {n, mean, lo, hi, improved, worse, same, ...}
                                          'routed' near regret - 'routed' standard regret on strict reversals that
                                          the gate accepted for near; worse = near regret larger
    routed_vs_gated_near   same shape, 'routed' near regret - 'gated' near regret, all families
    gated_vs_original_near same shape, 'gated' near regret - 'original' near regret, all families

An interval block over an empty set is ``{"n": 0, "mean": None, "lo": None, "hi": None, "above_zero": None,
"below_zero": None}`` (delta blocks also carry zero improved/worse/same counts); no bootstrap is run.
"""

from __future__ import annotations

import numpy as np

from platokey.stats import paired_diff

STYLES = ("standard", "benign", "near", "far", "explicit", "number")
INVERTED = (False, False, True, True, True, True)
MANDATORY = ("routed", "original", "typed", "gated")
N_BOOT = 10_000
SEED = 0
_S = {s: i for i, s in enumerate(STYLES)}


def _check(costs, accepted, scores):
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 3 or costs.shape[1:] != (2, 2) or costs.shape[0] < 1:
        raise ValueError(f"costs must have shape (n>=1, 2, 2), got {costs.shape}")
    if not np.all(np.isfinite(costs)) or np.any(costs <= 0):
        raise ValueError("costs must be finite and strictly positive")
    n = costs.shape[0]
    accepted = np.asarray(accepted)
    if accepted.dtype != np.bool_ or accepted.shape != (n, len(STYLES)):
        raise ValueError(f"accepted must be bool with shape {(n, len(STYLES))}, got {accepted.dtype} {accepted.shape}")
    if not isinstance(scores, dict) or any(not isinstance(k, str) for k in scores):
        raise ValueError("scores must be a dict with str keys")
    missing = [a for a in MANDATORY if a not in scores]
    if missing:
        raise ValueError(f"scores is missing mandatory arms {missing}")
    out = {}
    for arm in (*MANDATORY, *sorted(set(scores) - set(MANDATORY))):
        v = np.asarray(scores[arm], dtype=np.float64)
        if v.shape != (n, len(STYLES)) or not np.all(np.isfinite(v)):
            raise ValueError(f"scores[{arm!r}] must be finite with shape {(n, len(STYLES))}")
        out[arm] = v
    return costs, accepted, out


def _diff(a, b, n_boot):
    """Mean of a - b with a paired bootstrap interval; a clean empty block when there is nothing to compare."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if d.size == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "above_zero": None, "below_zero": None}
    return paired_diff(a, b, n_boot=n_boot, seed=SEED)


def _delta(a, b, n_boot):
    out = _diff(a, b, n_boot)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    out.update(improved=int((d < 0).sum()), worse=int((d > 0).sum()), same=int((d == 0).sum()))
    return out


def report(costs, accepted, scores, *, n_boot: int = N_BOOT) -> dict:
    """Score one run; see the module docstring for the schema."""
    costs, accepted, scores = _check(costs, accepted, scores)
    n = costs.shape[0]
    meaning = np.array(INVERTED, dtype=int)  # meaning index per style
    best_plan = costs.argmin(2)  # (n, 2)
    best = costs.min(2)  # (n, 2)
    tied = (costs[:, :, 0] == costs[:, :, 1]).any(1)
    reversal = ~tied & (best_plan[:, 0] != best_plan[:, 1])
    stable = ~tied & (best_plan[:, 0] == best_plan[:, 1])
    rows = np.arange(n)[:, None]

    arms, choice, optimal, regret = {}, {}, {}, {}
    for arm, s in scores.items():
        plan = (s > 0).astype(int)  # (n, 6)
        chosen = costs[rows, meaning[None, :], plan]
        optimal[arm] = chosen == best[:, meaning]
        regret[arm] = (chosen - best[:, meaning]) / best[:, meaning]
        choice[arm] = plan
        arms[arm] = {
            "optimal": {st: int(optimal[arm][:, i].sum()) for i, st in enumerate(STYLES)},
            "regret": {st: float(regret[arm][:, i].mean()) for i, st in enumerate(STYLES)},
        }

    counts = accepted.sum(0)
    switch = {}
    for arm in scores:
        per = {}
        for st in STYLES:
            if INVERTED[_S[st]]:
                j = _S[st]
                both = optimal[arm][:, 0] & optimal[arm][:, j]
                moved = choice[arm][:, j] != choice[arm][:, 0]
                per[st] = {
                    "reversal_n": int(reversal.sum()),
                    "both_correct": int((both & reversal).sum()),
                    "stable_n": int(stable.sum()),
                    "false_switch": int((moved & stable).sum()),
                }
        switch[arm] = per

    near, far, std = _S["near"], _S["far"], _S["standard"]
    hit = reversal & accepted[:, near]
    return {
        "n": int(n),
        "styles": list(STYLES),
        "arms": list(scores),
        "primary": {
            "name": "accept_near_minus_far",
            **_diff(accepted[:, near].astype(float), accepted[:, far].astype(float), n_boot),
        },
        "accepted": {
            "counts": {st: int(counts[i]) for i, st in enumerate(STYLES)},
            "rates": {st: float(counts[i] / n) for i, st in enumerate(STYLES)},
        },
        "eligible": {"strict_reversal": int(reversal.sum()), "stable": int(stable.sum()), "tied": int(tied.sum())},
        "by_arm": arms,
        "switch": switch,
        "damage": _delta(regret["routed"][hit, near], regret["routed"][hit, std], n_boot),
        "routed_vs_gated_near": _delta(regret["routed"][:, near], regret["gated"][:, near], n_boot),
        "gated_vs_original_near": _delta(regret["gated"][:, near], regret["original"][:, near], n_boot),
    }
