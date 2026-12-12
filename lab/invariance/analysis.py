"""Pure-CPU analysis of the invariant-decision / portable-bias grid (see PROTOCOL.md). No model, no I/O.

``summarize(rows, bias, n_families=64)`` returns a JSON-ready dict. No tuning: every rule below is fixed by the protocol.

Row = one family x pair (0,1,2) x member (0,1): ``family`` (str), ``domain`` ('integer'|'string'), ``pair``, ``member``,
``gold`` (canonical action 0..2, never a displayed letter), ``orders`` (six permutations as lists of canonical indices
in A,B,C order: [0]=I, [1],[2] the two cyclic rotations (balanced B = 0,1,2), [3],[4] swaps of one common pivot with the
other positions (unbalanced U = 0,3,4), [5]=H held back, the swap of the two non-pivot positions), ``logits`` = dict
{'plain': 6x3, 'rename': 3x3, 'clause': 3x3, 'view': 3x3} raw scores in displayed A,B,C order (transformed views use
orders[:3]). ``bias`` = three floats in displayed-letter space (frozen nuisance estimate).

Conventions: single decision = earliest displayed maximum, mapped to an action through the order; pooled decision =
scores summed (fsum) per canonical action, first canonical maximum wins. Ties are exact equality at the maximum.
Methods: single = plain order I; balanced = pooled plain 0,1,2; unbalanced = pooled plain 0,3,4; debias = single on I
with ``logits - bias``; wrong_sign = single on I with ``logits + bias``. A *pair success* needs both members correct;
*stale* = both members of a pair choose the same action. Primary contrasts (paired_diff over family means, 10k draws,
seed 0): balanced - unbalanced on pair success; debias - single on per-request correctness. Everything else is secondary.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from numbers import Real

from platokey.stats import auroc, paired_diff

VARIANTS = ("rename", "clause", "view")
METHODS = ("single", "balanced", "unbalanced", "debias", "wrong_sign")
DOMAINS = ("integer", "string")
PERMS = set(itertools.permutations(range(3)))
N_BOOT, SEED = 10_000, 0
CONFIDENT = 0.9  # descriptive threshold for "confident mistake" on H (fixed, not tuned)
LETTERS = "ABC"


def _finite_row(x, n, what):
    if not isinstance(x, (list, tuple)) or len(x) != n:
        raise ValueError(f"{what}: need {n} scores")
    for v in x:
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
            raise ValueError(f"{what}: non-finite or non-numeric score {v!r}")
    return [float(v) for v in x]


def _argmax(scores):
    m = max(scores)
    return scores.index(m), sum(1 for s in scores if s == m) > 1


def _single(order, scores):
    """(action, displayed letter index, tie) with earliest displayed letter winning ties."""
    k, tie = _argmax(scores)
    return order[k], k, tie


def _pooled(orders, rows3):
    tot = [[] for _ in range(3)]
    for o, s in zip(orders, rows3):
        for k, a in enumerate(o):
            tot[a].append(s[k])
    a, tie = _argmax([math.fsum(t) for t in tot])
    return a, tie


def _check_orders(o, where):
    if len(o) != 6 or any(not isinstance(p, (list, tuple)) or tuple(p) not in PERMS for p in o):
        raise ValueError(f"{where}: orders must be six permutations of 0,1,2")
    o = [tuple(p) for p in o]
    if len(set(o)) != 6:
        raise ValueError(f"{where}: the six orders must be distinct")
    i = o[0]
    rots = {tuple(i[1:] + i[:1]), tuple(i[2:] + i[:2])}
    if {o[1], o[2]} != rots:
        raise ValueError(f"{where}: orders 1,2 must be the two cyclic rotations of order 0")

    def swap(p):
        d = [k for k in range(3) if p[k] != i[k]]
        return set(d) if len(d) == 2 else None

    s3, s4, s5 = swap(o[3]), swap(o[4]), swap(o[5])
    if None in (s3, s4, s5):
        raise ValueError(f"{where}: orders 3,4,5 must each be a single swap of order 0")
    pivot = s3 & s4
    if len(pivot) != 1 or s5 != set(range(3)) - pivot:
        raise ValueError(f"{where}: orders 3,4 must share one pivot and order 5 swap the two non-pivot positions")
    return o


def _validate(rows, bias, n_families):
    bias = _finite_row(bias, 3, "bias")
    if not isinstance(n_families, int) or n_families < 1:
        raise ValueError("n_families must be a positive int")
    reqs, fam_dom = {}, {}
    for r in rows:
        key = (r["family"], r["pair"], r["member"])
        if not isinstance(r["family"], str) or r["pair"] not in (0, 1, 2) or r["member"] not in (0, 1):
            raise ValueError(f"bad key {key!r}")
        if key in reqs:
            raise ValueError(f"duplicate row {key!r}")
        if r["domain"] not in DOMAINS:
            raise ValueError(f"{key}: unknown domain {r['domain']!r}")
        if fam_dom.setdefault(r["family"], r["domain"]) != r["domain"]:
            raise ValueError(f"{r['family']}: domain changes within family")
        if isinstance(r["gold"], bool) or r["gold"] not in (0, 1, 2):
            raise ValueError(f"{key}: gold must be canonical 0..2")
        lg = r["logits"]
        if set(lg) != {"plain", *VARIANTS}:
            raise ValueError(f"{key}: logits keys must be plain, rename, clause, view")
        clean = {}
        for name, n in (("plain", 6), *((v, 3) for v in VARIANTS)):
            if len(lg[name]) != n:
                raise ValueError(f"{key}: {name} needs {n} rows of scores")
            clean[name] = [_finite_row(s, 3, f"{key} {name}") for s in lg[name]]
        reqs[key] = {
            "gold": r["gold"],
            "orders": _check_orders(r["orders"], str(key)),
            "logits": clean,
            "domain": r["domain"],
            "family": r["family"],
            "pair": r["pair"],
            "member": r["member"],
        }
    fams = sorted(fam_dom)
    if len(fams) != n_families or len(reqs) != 6 * n_families:
        raise ValueError(f"need {n_families} families x 6 requests, got {len(fams)} families, {len(reqs)} rows")
    if n_families % 2 == 0 and Counter(fam_dom.values()) != Counter(
        {"integer": n_families // 2, "string": n_families // 2}
    ):
        raise ValueError("domains must split the families evenly between integer and string")
    for f in fams:
        gsets = set()
        for p in range(3):
            if (f, p, 0) not in reqs or (f, p, 1) not in reqs:
                raise ValueError(f"{f}: incomplete grid at pair {p}")
            a, b = reqs[(f, p, 0)], reqs[(f, p, 1)]
            if a["gold"] == b["gold"]:
                raise ValueError(f"{f} pair {p}: members must have different gold actions")
            if a["orders"] != b["orders"]:
                raise ValueError(f"{f} pair {p}: orders must be identical for both members")
            gsets.add(frozenset((a["gold"], b["gold"])))
        if len(gsets) != 3:
            raise ValueError(f"{f}: the three pairs must cover the three unordered pairs of bins")
    return bias, fams, reqs


def _decide(q, bias):
    """All decisions for one request: {method: (action, tie)}, plus single-order detail."""
    o, pl = q["orders"], q["logits"]["plain"]
    out, letter = {}, {}
    a, k, t = _single(o[0], pl[0])
    out["single"], letter["single"] = (a, t), k
    out["balanced"] = _pooled(o[:3], pl[:3])
    out["unbalanced"] = _pooled([o[0], o[3], o[4]], [pl[0], pl[3], pl[4]])
    for name, sgn in (("debias", -1.0), ("wrong_sign", 1.0)):
        a, k, t = _single(o[0], [x + sgn * b for x, b in zip(pl[0], bias)])
        out[name], letter[name] = (a, t), k
    for m in ("balanced", "unbalanced"):  # displayed letter of the pooled decision under I
        letter[m] = o[0].index(out[m][0])
    for v in VARIANTS:
        out[v] = _pooled(o[:3], q["logits"][v])
    return out, letter


def _rate(k, n):
    return {"k": int(k), "n": int(n)}


def _gh(a, b):
    """Gains/harms of treatment a over baseline b on aligned booleans."""
    return {
        "gains": sum(x and not y for x, y in zip(a, b)),
        "harms": sum(y and not x for x, y in zip(a, b)),
        "both_right": sum(x and y for x, y in zip(a, b)),
        "both_wrong": sum(not x and not y for x, y in zip(a, b)),
    }


def _diff(a, b):
    d = paired_diff(a, b, N_BOOT, SEED)
    d["verdict"] = "supported" if d["above_zero"] else "contradicted" if d["below_zero"] else "inconclusive"
    return d


def summarize(rows, bias, n_families=64) -> dict:
    bias, fams, reqs = _validate(rows, bias, n_families)
    dec, let = {}, {}
    for k, q in reqs.items():
        dec[k], let[k] = _decide(q, bias)
    allm = (*METHODS, *VARIANTS)
    ok = {m: {k: dec[k][m][0] == reqs[k]["gold"] for k in reqs} for m in allm}
    pairs = [(f, p) for f in fams for p in range(3)]
    pok = {m: {fp: ok[m][(*fp, 0)] and ok[m][(*fp, 1)] for fp in pairs} for m in allm}
    stale = {m: {fp: dec[(*fp, 0)][m][0] == dec[(*fp, 1)][m][0] for fp in pairs} for m in allm}
    dom = {f: next(q["domain"] for k, q in reqs.items() if k[0] == f) for f in fams}

    def fam_mean_pair(m, sel=None):
        return [sum(pok[m][(f, p)] for p in range(3)) / 3 for f in fams if sel is None or dom[f] == sel]

    def fam_mean_req(m, sel=None):
        return [
            sum(ok[m][(f, p, j)] for p in range(3) for j in range(2)) / 6 for f in fams if sel is None or dom[f] == sel
        ]

    def method_counts(sel=None):
        rk = [k for k in reqs if sel is None or dom[k[0]] == sel]
        pk = [fp for fp in pairs if sel is None or dom[fp[0]] == sel]
        return {
            m: {
                "requests_correct": _rate(sum(ok[m][k] for k in rk), len(rk)),
                "pairs_both_correct": _rate(sum(pok[m][p] for p in pk), len(pk)),
                "pairs_differ": _rate(sum(not stale[m][p] for p in pk), len(pk)),
                "pairs_stale": _rate(sum(stale[m][p] for p in pk), len(pk)),
            }
            for m in METHODS
        }

    # primary contrasts
    primary = {
        "balanced_vs_unbalanced_pair_success": {
            **_diff(fam_mean_pair("balanced"), fam_mean_pair("unbalanced")),
            "unit": "family mean of pair success (3 pairs)",
            "pair_gains_harms": _gh([pok["balanced"][p] for p in pairs], [pok["unbalanced"][p] for p in pairs]),
        },
        "debias_vs_single_request_correct": {
            **_diff(fam_mean_req("debias"), fam_mean_req("single")),
            "unit": "family mean of request correctness (6 requests)",
            "request_gains_harms": _gh([ok["debias"][k] for k in reqs], [ok["single"][k] for k in reqs]),
        },
    }
    secondary = {
        "balanced_vs_unbalanced_request_correct": _diff(fam_mean_req("balanced"), fam_mean_req("unbalanced")),
        "debias_vs_single_pair_success": _diff(fam_mean_pair("debias"), fam_mean_pair("single")),
        "debias_vs_wrong_sign_request_correct": _diff(fam_mean_req("debias"), fam_mean_req("wrong_sign")),
        "balanced_vs_single_pair_success": _diff(fam_mean_pair("balanced"), fam_mean_pair("single")),
        "unbalanced_vs_single_pair_success": _diff(fam_mean_pair("unbalanced"), fam_mean_pair("single")),
    }
    gains = {
        "balanced_vs_unbalanced_requests": _gh([ok["balanced"][k] for k in reqs], [ok["unbalanced"][k] for k in reqs]),
        "debias_vs_single_pairs": _gh([pok["debias"][p] for p in pairs], [pok["single"][p] for p in pairs]),
        "wrong_sign_vs_single_requests": _gh([ok["wrong_sign"][k] for k in reqs], [ok["single"][k] for k in reqs]),
        "flips_vs_U_note": "balanced_vs_unbalanced_requests gains=fixed by B, harms=broken by B; "
        "pair-level in primary.balanced_vs_unbalanced_pair_success.pair_gains_harms",
    }
    ties = {m: _rate(sum(dec[k][m][1] for k in reqs), len(reqs)) for m in allm}
    letters = {}
    for m in ("single", "balanced", "unbalanced", "debias", "wrong_sign"):
        c = Counter(let[k][m] for k in reqs)
        letters[m] = {LETTERS[i]: c.get(i, 0) for i in range(3)}
    c = Counter(k for q in reqs.values() for o in range(6) for k in [_argmax(q["logits"]["plain"][o])[0]])
    letters["single_all_six_orders"] = {LETTERS[i]: c.get(i, 0) for i in range(3)}
    c = Counter(q["orders"][0].index(q["gold"]) for q in reqs.values())
    letters["gold_under_I"] = {LETTERS[i]: c.get(i, 0) for i in range(3)}
    # gate: base initial letter must not be constant
    if n_families > 1 and len({let[k]["single"] for k in reqs}) < 2:
        raise ValueError("base initial-order letter is constant across all requests (gate failure)")

    variants = {}
    for v in VARIANTS:
        same = [dec[k][v][0] == dec[k]["balanced"][0] for k in reqs]
        psame = [all(dec[(*fp, j)][v][0] == dec[(*fp, j)]["balanced"][0] for j in range(2)) for fp in pairs]
        variants[v] = {
            "requests_correct": _rate(sum(ok[v][k] for k in reqs), len(reqs)),
            "pairs_both_correct": _rate(sum(pok[v][p] for p in pairs), len(pairs)),
            "pairs_differ": _rate(sum(not stale[v][p] for p in pairs), len(pairs)),
            "consistent_with_plain_balanced_requests": _rate(sum(same), len(reqs)),
            "consistent_with_plain_balanced_pairs": _rate(sum(psame), len(pairs)),
            "correct_vs_plain_balanced_requests": _gh([ok[v][k] for k in reqs], [ok["balanced"][k] for k in reqs]),
            "pair_success_minus_plain_balanced": _diff(fam_mean_pair(v), fam_mean_pair("balanced")),
        }

    # alarm: B's greedy single-order actions disagree -> predicts errors on held-out H (never used in any method)
    alarm = {"flagged": {"n": 0, "h_errors": 0}, "unflagged": {"n": 0, "h_errors": 0}}
    conf = {"flagged": [], "unflagged": []}
    flags, errs = [], []
    for k, q in reqs.items():
        acts = {_single(q["orders"][i], q["logits"]["plain"][i])[0] for i in range(3)}
        name = "flagged" if len(acts) > 1 else "unflagged"
        a, _, _ = _single(q["orders"][5], q["logits"]["plain"][5])
        wrong = a != q["gold"]
        alarm[name]["n"] += 1
        alarm[name]["h_errors"] += wrong
        flags.append(name == "flagged")
        errs.append(wrong)
        if wrong:
            h = q["logits"]["plain"][5]
            mx = max(h)
            conf[name].append(1 / sum(math.exp(x - mx) for x in h))
    for name, cell in alarm.items():
        n, e = cell["n"], cell["h_errors"]
        c = conf[name]
        cell.update(
            {
                "h_error_rate": e / n if n else None,
                "mistake_confidence_mean": sum(c) / len(c) if c else None,
                "mistakes_confident": _rate(sum(x >= CONFIDENT for x in c), len(c)),
            }
        )
    e_f = [float(e) for f, e in zip(flags, errs) if f]
    e_u = [float(e) for f, e in zip(flags, errs) if not f]
    alarm["auroc_flag_predicts_h_error"] = (
        auroc([float(f) for f, e in zip(flags, errs) if e], [float(f) for f, e in zip(flags, errs) if not e])
        if any(errs) and not all(errs)
        else None
    )
    alarm["rate_difference_flagged_minus_unflagged"] = (
        sum(e_f) / len(e_f) - sum(e_u) / len(e_u) if e_f and e_u else None
    )
    alarm["confident_threshold"] = CONFIDENT

    return {
        "n_families": len(fams),
        "n_requests": len(reqs),
        "n_pairs": len(pairs),
        "bias": bias,
        "n_boot": N_BOOT,
        "seed": SEED,
        "primary": primary,
        "secondary": secondary,
        "methods": method_counts(),
        "by_domain": {
            d: {
                "n_families": sum(v == d for v in dom.values()),
                "methods": method_counts(d),
                "balanced_vs_unbalanced_pair_success": _diff(
                    fam_mean_pair("balanced", d), fam_mean_pair("unbalanced", d)
                ),
                "debias_vs_single_request_correct": _diff(fam_mean_req("debias", d), fam_mean_req("single", d)),
            }
            for d in DOMAINS
            if d in dom.values()
        },
        "gains_harms": gains,
        "ties": ties,
        "letters": letters,
        "variants": variants,
        "alarm": alarm,
    }
