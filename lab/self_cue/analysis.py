"""Pure-CPU analysis of the self-cue grid (see PROTOCOL.md). No model, no I/O.

``summarize(rows)`` takes wide rows, one per family x binding x scope x order, and returns a JSON-ready dict.

Row fields used: ``family`` (str), ``binding`` ('original'|'reversed'), ``scope`` (0 ordinary, 1 exception), ``order``
(3-list of canonical action indices shown as A, B, C), ``inferred_scope`` and ``direct_scope`` (0/1, constant over the
six orders of a request) and ``logits`` (dict with exactly ``LOGIT_KEYS``; each a list of 3 raw scores in A, B, C order).
An optional `gold` field is validated (canonical int == scope XOR reversed); other fields are ignored.

Conventions: gold action = scope XOR int(binding == 'reversed'); choice = first maximum over the three raw letter scores
(exact ties go to the earliest letter, canonical action order for pooled scores), mapped to an action through ``order``;
ties are still counted. A *request* is family x binding x scope (six orders). Derived arms are exact lookups, no model.
"""

from __future__ import annotations

import itertools
from numbers import Integral, Real

import numpy as np

from platokey.stats import paired_diff

LOGIT_KEYS = ("base", "self", "neutral", "projection", "default_text", "exception_text", "copy7", "copy15")
BINDINGS = ("original", "reversed")
SCOPES = ("ordinary", "exception")
PERMUTATIONS = tuple(itertools.permutations(range(3)))
DERIVED = ("self_text", "opposite_text", "direct_text", "oracle_text", "gated_self_text", "gated_direct_text")
ARMS = ("base", "self", "neutral", "projection", "default_text", "exception_text", "copy7", "copy15") + DERIVED
N_BOOT, SEED, LEVEL = 10_000, 0, 0.95

# (minuend, subtrahend, role). Only the first entry is the registered primary endpoint (reversed binding).
CONTRASTS = (
    ("self_text", "base", "primary"),
    ("self_text", "projection", "secondary"),
    ("self_text", "oracle_text", "secondary"),
    ("self_text", "direct_text", "secondary"),
    ("self_text", "opposite_text", "secondary"),
    ("self_text", "neutral", "secondary"),
    ("projection", "base", "secondary"),
    ("copy7", "base", "secondary"),
    ("copy15", "base", "secondary"),
    ("copy7", "self_text", "secondary"),
    ("copy15", "self_text", "secondary"),
    ("gated_self_text", "base", "diagnostic"),
    ("gated_self_text", "self_text", "diagnostic"),
    ("gated_direct_text", "base", "diagnostic"),
    ("gated_direct_text", "direct_text", "diagnostic"),
    ("pooled_base", "base", "diagnostic"),
)
PRIMARY_NAME = "primary_reversed_self_text_minus_base"


def _is_int(x) -> bool:
    return isinstance(x, Integral) and not isinstance(x, bool)


def _parse(row, i: int) -> dict:
    def bad(msg):
        raise ValueError(f"row {i}: {msg}")

    for key in ("family", "binding", "scope", "order", "inferred_scope", "direct_scope", "logits"):
        if key not in row:
            bad(f"missing {key!r}")
    if not isinstance(row["family"], str):
        bad("family must be str")
    if row["binding"] not in BINDINGS:
        bad(f"binding {row['binding']!r}")
    for key in ("scope", "inferred_scope", "direct_scope"):
        if not _is_int(row[key]) or row[key] not in (0, 1):
            bad(f"{key} must be int 0/1, got {row[key]!r}")
    order = row["order"]
    if (
        not isinstance(order, (list, tuple))
        or len(order) != 3
        or not all(_is_int(o) for o in order)
        or tuple(order) not in PERMUTATIONS
    ):
        bad(f"order must be a permutation of range(3), got {order!r}")
    if "gold" in row:
        expected = int(row["scope"]) ^ int(row["binding"] == "reversed")
        if not _is_int(row["gold"]) or row["gold"] != expected:
            bad(f"gold must be canonical int scope XOR reversed == {expected}, got {row['gold']!r}")
    lg = row["logits"]
    if not isinstance(lg, dict) or set(lg) != set(LOGIT_KEYS):
        bad(f"logits keys must be exactly {LOGIT_KEYS}")
    scores = {}
    for key in LOGIT_KEYS:
        v = lg[key]
        if (
            not isinstance(v, (list, tuple))
            or len(v) != 3
            or not all(isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x) for x in v)
        ):
            bad(f"logits[{key!r}] must be three finite real scores")
        scores[key] = [float(x) for x in v]
    return {
        "family": row["family"],
        "binding": BINDINGS.index(row["binding"]),
        "scope": int(row["scope"]),
        "order": tuple(int(o) for o in order),
        "inferred": int(row["inferred_scope"]),
        "direct": int(row["direct_scope"]),
        "scores": scores,
    }


def _first_max(scores: np.ndarray):
    """(M,3) -> argmax (first max) and whether the maximum is attained more than once."""
    idx = scores.argmax(1)
    top = scores.max(1)
    return idx, (scores == top[:, None]).sum(1) > 1


def _kn(mask) -> dict:
    mask = np.asarray(mask, dtype=bool)
    return {"k": int(mask.sum()), "n": int(mask.size)}


def _cells(vec, binding, scope) -> dict:
    """{binding: {all, ordinary, exception}: kn} for a boolean vector aligned with binding/scope arrays."""
    out = {}
    for b, bname in enumerate(BINDINGS):
        mb = binding == b
        out[bname] = {"all": _kn(vec[mb])} | {s: _kn(vec[mb & (scope == k)]) for k, s in enumerate(SCOPES)}
    return out


def _flip(a, b) -> dict:
    return {
        "gained": int((a & ~b).sum()),
        "lost": int((~a & b).sum()),
        "both_correct": int((a & b).sum()),
        "both_wrong": int((~a & ~b).sum()),
        "n": int(a.size),
    }


def _flips_by(a, b, binding, scope) -> dict:
    out = {}
    for k, bname in enumerate(BINDINGS):
        mb = binding == k
        out[bname] = {"all": _flip(a[mb], b[mb])} | {
            s: _flip(a[mb & (scope == j)], b[mb & (scope == j)]) for j, s in enumerate(SCOPES)
        }
    return out


def _parse_grid(rows, n_families: int) -> list[dict]:
    parsed = [_parse(r, i) for i, r in enumerate(rows)]
    fams = sorted({p["family"] for p in parsed})
    if len(fams) != n_families:
        raise ValueError(f"expected {n_families} families, found {len(fams)}")
    seen = set()
    for p in parsed:
        key = (p["family"], p["binding"], p["scope"], p["order"])
        if key in seen:
            raise ValueError(f"duplicate row {key}")
        seen.add(key)
    expected = {(f, b, s, o) for f in fams for b in (0, 1) for s in (0, 1) for o in PERMUTATIONS}
    if seen != expected:
        raise ValueError(f"incomplete grid: {len(expected - seen)} cells missing")
    bits = {}
    for p in parsed:
        got = bits.setdefault((p["family"], p["binding"], p["scope"]), (p["inferred"], p["direct"]))
        if got != (p["inferred"], p["direct"]):
            raise ValueError(
                f"inferred/direct scope varies across orders for {(p['family'], p['binding'], p['scope'])}"
            )
    return parsed


def summarize(rows, n_families: int = 48) -> dict:
    parsed = _parse_grid(rows, n_families)
    fams = sorted({p["family"] for p in parsed})
    f_of = {f: i for i, f in enumerate(fams)}
    n = len(parsed)
    fam = np.array([f_of[p["family"]] for p in parsed])
    binding = np.array([p["binding"] for p in parsed])
    scope = np.array([p["scope"] for p in parsed])
    order = np.array([p["order"] for p in parsed])
    inferred = np.array([p["inferred"] for p in parsed])
    direct = np.array([p["direct"] for p in parsed])
    raw = {k: np.array([p["scores"][k] for p in parsed]) for k in LOGIT_KEYS}
    rid = (fam * 2 + binding) * 2 + scope  # request id
    n_req = n_families * 4
    gold = scope ^ binding  # binding 1 == reversed

    if n_families > 1 and len(np.unique(raw["base"], axis=0)) == 1:
        raise ValueError("base logits are constant across the whole grid")
    base_letter = raw["base"].argmax(1)
    if n_families > 1 and len(np.unique(base_letter)) == 1:
        raise ValueError("base argmax letter is constant across the whole grid")
    if not np.array_equal(raw["self"], raw["base"]):
        raise ValueError("self write is not an exact identity: self logits differ from base logits")

    # Derived arms: exact lookup of the cue branch by matching bit.
    def text(bit):
        return np.where(bit[:, None] == 1, raw["exception_text"], raw["default_text"])

    opposite_bit = 1 - inferred
    scores = dict(raw)
    scores["self_text"], scores["opposite_text"] = text(inferred), text(opposite_bit)
    scores["direct_text"], scores["oracle_text"] = text(direct), text(scope)

    letters, tie, action, correct = {}, {}, {}, {}
    for arm in LOGIT_KEYS + DERIVED[:4]:
        letters[arm], tie[arm] = _first_max(scores[arm])
        action[arm] = np.take_along_axis(order, letters[arm][:, None], 1)[:, 0]
    # Inconsistency gate: at least two canonical base actions among the six orders of a request.
    amin = np.full(n_req, 99)
    amax = np.full(n_req, -1)
    np.minimum.at(amin, rid, action["base"])
    np.maximum.at(amax, rid, action["base"])
    incons_req = amin != amax
    incons = incons_req[rid]
    for gated, src in (("gated_self_text", "self_text"), ("gated_direct_text", "direct_text")):
        scores[gated] = np.where(incons[:, None], scores[src], raw["base"])
        letters[gated], tie[gated] = _first_max(scores[gated])
        action[gated] = np.take_along_axis(order, letters[gated][:, None], 1)[:, 0]
    for arm in ARMS:
        correct[arm] = action[arm] == gold

    # Pooled base: sum raw base scores per request after mapping letters back to canonical actions.
    canon = np.zeros((n, 3))
    np.put_along_axis(canon, order, raw["base"], 1)
    pooled = np.zeros((n_req, 3))
    np.add.at(pooled, rid, canon)
    pooled_action, pooled_tie = _first_max(pooled)
    req_first = np.zeros(n_req, dtype=int)
    req_first[rid] = np.arange(n)  # any representative row
    r_binding, r_scope, r_fam = binding[req_first], scope[req_first], fam[req_first]
    r_inferred, r_direct = inferred[req_first], direct[req_first]
    r_gold = gold[req_first]
    pooled_correct = pooled_action == r_gold

    # Request-level derived views.
    def all_orders(arm):
        return np.bincount(rid, weights=correct[arm].astype(float), minlength=n_req) == 6

    # Family x binding scores for the bootstrap: mean over 2 requests x 6 orders (pooled: 2 requests).
    fb = fam * 2 + binding
    fscore = {
        arm: np.bincount(fb, weights=correct[arm].astype(float), minlength=n_families * 2).reshape(-1, 2) / 12
        for arm in ARMS
    }
    fscore["pooled_base"] = (
        np.bincount(r_fam * 2 + r_binding, weights=pooled_correct.astype(float), minlength=n_families * 2).reshape(
            -1, 2
        )
        / 2
    )

    contrasts = []
    for plus, minus, role in CONTRASTS:
        for b, bname in enumerate(BINDINGS):
            res = paired_diff(fscore[plus][:, b], fscore[minus][:, b], n_boot=N_BOOT, seed=SEED, level=LEVEL)
            res["verdict"] = "supports" if res["above_zero"] else "contradicts" if res["below_zero"] else "inconclusive"
            name = f"{plus}_minus_{minus}"
            contrasts.append(
                {
                    "name": name,
                    "binding": bname,
                    "role": role if not (role == "primary" and b == 0) else "secondary",
                    **res,
                }
            )
    primary = next(c for c in contrasts if c["role"] == "primary")
    primary = {"name": PRIMARY_NAME, **{k: v for k, v in primary.items() if k not in ("name", "role")}}

    # Scope classifiers per request, by binding and true scope: predicted-bit counts.
    def classifier(bit):
        return {
            bname: {
                s: {
                    "pred_ordinary": int(((r_binding == b) & (r_scope == k) & (bit == 0)).sum()),
                    "pred_exception": int(((r_binding == b) & (r_scope == k) & (bit == 1)).sum()),
                }
                for k, s in enumerate(SCOPES)
            }
            | {"correct": _kn(bit[r_binding == b] == r_scope[r_binding == b])}
            for b, bname in enumerate(BINDINGS)
        }

    differ = r_inferred != r_direct
    row_differ = differ[rid]
    disagreement = {
        "requests": _kn(differ),
        "by_binding": {bname: _kn(differ[r_binding == b]) for b, bname in enumerate(BINDINGS)},
        "inferred_correct_when_differ": _kn((r_inferred == r_scope)[differ]),
        "direct_correct_when_differ": _kn((r_direct == r_scope)[differ]),
        "rows_correct_when_differ": {
            arm: _cells(correct[arm][row_differ], binding[row_differ], scope[row_differ])
            for arm in ("base", "self_text", "direct_text", "oracle_text")
        },
        "rows_when_differ": {bname: _kn(row_differ[binding == b]) for b, bname in enumerate(BINDINGS)},
    }

    # Gains and harms by whether the scope estimate that selected the cue was right.
    by_inference = {}
    for arm, bit, label in (("self_text", inferred, "inferred"), ("direct_text", direct, "direct")):
        right = bit == scope
        by_inference[arm] = {"estimate": label}
        for b, bname in enumerate(BINDINGS):
            by_inference[arm][bname] = {}
            for flag, lab in ((True, "scope_correct"), (False, "scope_wrong")):
                m = (binding == b) & (right == flag)
                by_inference[arm][bname][lab] = {
                    "rows": int(m.sum()),
                    "arm_correct": _kn(correct[arm][m]),
                    "base_correct": _kn(correct["base"][m]),
                    **_flip(correct[arm][m], correct["base"][m]),
                }

    gate = {"inconsistent_requests": _cells(incons_req, r_binding, r_scope)}
    gate["rows_inconsistent"] = {bname: _kn(incons[binding == b]) for b, bname in enumerate(BINDINGS)}
    gate["policies"] = {
        arm: {"rows": _cells(correct[arm], binding, scope)}
        for arm in ("base", "self_text", "gated_self_text", "direct_text", "gated_direct_text")
    }
    gate["on_inconsistent_rows"] = {
        arm: {bname: _kn(correct[arm][incons & (binding == b)]) for b, bname in enumerate(BINDINGS)}
        for arm in ("base", "self_text", "direct_text")
    }
    gate["on_inconsistent_requests_pooled"] = {
        bname: _kn(pooled_correct[incons_req & (r_binding == b)]) for b, bname in enumerate(BINDINGS)
    }

    pairs = [(p, m) for p, m, _ in CONTRASTS if p != "pooled_base"]
    return {
        "n_families": n_families,
        "n_requests": n_req,
        "n_rows": n,
        "conventions": {
            "gold": "scope XOR int(binding == 'reversed')",
            "choice": "first maximum over raw A/B/C scores (earliest letter on exact ties); ties counted",
            "pooled_base": "sum of raw base scores over six orders after undoing permutation; canonical first maximum",
            "inconsistent": "request whose six base canonical actions are not all equal",
            "family_score": "mean correct over the family's 2 requests x 6 orders (pooled: 2 requests)",
            "bootstrap": f"{N_BOOT} paired whole-family draws, seed {SEED}, {LEVEL:.0%} percentile",
            "self_identity": "self logits must equal base logits exactly (validated)",
        },
        "primary": primary,
        "contrasts": contrasts,
        "arms": {arm: _cells(correct[arm], binding, scope) for arm in ARMS},
        "ties": {
            **{arm: {"rows": int(tie[arm].sum())} for arm in ARMS},
            "pooled_base": {"requests": int(pooled_tie.sum())},
        },
        "all_orders_correct": {arm: _cells(all_orders(arm), r_binding, r_scope) for arm in ARMS},
        "pooled_base": {
            "requests": _cells(pooled_correct, r_binding, r_scope),
            "ties": int(pooled_tie.sum()),
            "ties_by_binding": {bname: int(pooled_tie[r_binding == b].sum()) for b, bname in enumerate(BINDINGS)},
        },
        "paired_flips": {f"{p}_vs_{m}": _flips_by(correct[p], correct[m], binding, scope) for p, m in pairs},
        "by_inference_correctness": by_inference,
        "scope_classifiers": {"inferred": classifier(r_inferred), "direct": classifier(r_direct)},
        "disagreement": disagreement,
        "gate": gate,
    }
