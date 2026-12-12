"""Pure-CPU analysis of the latent-scope transfer grid. No model, no fitting, no I/O.

``summarize(rows)`` takes wide rows (one family x binding x scope x permutation each) and returns a JSON-ready dict.
Conventions (see PROTOCOL.md):

* ``order`` lists canonical action indices (0..2) in A, B, C order, so letter k denotes action ``order[k]``.
* canonical gold = scope XOR int(binding == "reversed"); gold is always action 0 or 1, action 2 is the third option.
* choice = ``np.argmax`` over the three raw letter scores (an exact top tie goes to the first maximum, i.e. the
  earliest letter), as in the registered convention. Exact top ties are still counted and reported as ``n_ties``.
* in the reversed binding the "counterpart" of gold (gold ^ 1) is the action the original binding prescribes for the
  same scope, so choosing it means sticking to the old action instead of following the rule reversal.
"""

from __future__ import annotations

import itertools
from numbers import Integral, Real

import numpy as np

from platokey.stats import paired_diff

ARMS = ("base", "text", "self", "projection", "opposite", "random", "automatic", "cued_copy")
BINDINGS = ("original", "reversed")
LETTERS = ("A", "B", "C")
PERMUTATIONS = tuple(itertools.permutations(range(3)))
N_BOOT = 10_000
SEED = 0
LEVEL = 0.95

# (name, role, binding, minuend arm, subtrahend arm). Only the first is the registered primary endpoint.
CONTRASTS = (
    ("projection_minus_base", "primary", "reversed", "projection", "base"),
    ("projection_minus_opposite", "other_prediction", "reversed", "projection", "opposite"),
    ("automatic_minus_base", "other_prediction", "reversed", "automatic", "base"),
    ("projection_minus_base", "secondary", "original", "projection", "base"),
    ("projection_minus_opposite", "secondary", "original", "projection", "opposite"),
    ("automatic_minus_base", "secondary", "original", "automatic", "base"),
    ("projection_minus_random", "secondary", "reversed", "projection", "random"),
    ("projection_minus_random", "secondary", "original", "projection", "random"),
    ("text_minus_base", "secondary", "reversed", "text", "base"),
    ("text_minus_base", "secondary", "original", "text", "base"),
    ("cued_copy_minus_base", "secondary", "reversed", "cued_copy", "base"),
    ("cued_copy_minus_base", "secondary", "original", "cued_copy", "base"),
    ("projection_minus_text", "secondary", "reversed", "projection", "text"),
    ("projection_minus_text", "secondary", "original", "projection", "text"),
    ("automatic_minus_projection", "secondary", "reversed", "automatic", "projection"),
    ("automatic_minus_projection", "secondary", "original", "automatic", "projection"),
)


def _is_int(x) -> bool:
    return isinstance(x, Integral) and not isinstance(x, bool)


def _parse(row, i: int) -> dict:
    """Validate one row, return a normalized dict. Raises ValueError naming the row."""

    def bad(msg):
        raise ValueError(f"row {i}: {msg}")

    try:
        fam, binding, scope, order, gold, inf, logits = (
            row[k] for k in ("family", "binding", "scope", "order", "gold", "inferred_scope", "logits")
        )
    except (KeyError, TypeError) as e:
        raise ValueError(f"row {i}: missing field {e}") from None
    if not isinstance(fam, str) or not fam:
        bad(f"family must be a non-empty str, got {fam!r}")
    if binding not in BINDINGS:
        bad(f"binding must be one of {BINDINGS}, got {binding!r}")
    if not _is_int(scope) or scope not in (0, 1):
        bad(f"scope must be int 0/1, got {scope!r}")
    if not _is_int(inf) or inf not in (0, 1):
        bad(f"inferred_scope must be int 0/1, got {inf!r}")
    if not isinstance(order, (list, tuple, np.ndarray)) or len(order) != 3 or not all(_is_int(a) for a in order):
        bad(f"order must be 3 integers, got {order!r}")
    order = tuple(int(a) for a in order)
    if sorted(order) != [0, 1, 2]:
        bad(f"order must be a permutation of 0,1,2, got {order!r}")
    if not _is_int(gold) or gold not in (0, 1, 2):
        bad(f"gold must be int 0..2, got {gold!r}")
    expected = int(scope) ^ int(binding == "reversed")
    if int(gold) != expected:
        bad(f"gold {gold} != scope XOR reversed = {expected} ({fam}, {binding}, scope {scope})")
    if not isinstance(logits, dict) or set(logits) != set(ARMS):
        bad(f"logits must have exactly the arms {ARMS}, got {sorted(logits) if isinstance(logits, dict) else logits!r}")
    arr = np.zeros((len(ARMS), 3))
    for a, arm in enumerate(ARMS):
        v = logits[arm]
        if (
            not isinstance(v, (list, tuple, np.ndarray))
            or len(v) != 3
            or not all(isinstance(x, Real) and not isinstance(x, bool) for x in v)
        ):
            bad(f"logits[{arm!r}] must be three numbers, got {v!r}")
        arr[a] = [float(x) for x in v]
        if not np.isfinite(arr[a]).all():
            bad(f"logits[{arm!r}] not finite: {v!r}")
    return {
        "family": fam,
        "binding": BINDINGS.index(binding),
        "scope": int(scope),
        "order": order,
        "gold": int(gold),
        "inferred": int(inf),
        "logits": arr,
    }


def _validate_grid(parsed: list[dict], n_families: int) -> list[str]:
    seen: dict[tuple, int] = {}
    for i, r in enumerate(parsed):
        key = (r["family"], r["binding"], r["scope"], r["order"])
        if key in seen:
            raise ValueError(f"duplicate cell {key}: rows {seen[key]} and {i}")
        seen[key] = i
    families = sorted({r["family"] for r in parsed})
    if len(families) != n_families:
        raise ValueError(f"expected {n_families} families, found {len(families)}")
    missing = [
        (f, b, s, o)
        for f in families
        for b in range(2)
        for s in range(2)
        for o in PERMUTATIONS
        if (f, b, s, o) not in seen
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} missing cells, e.g. {missing[:3]}; need every family x binding x scope x 6 permutations"
        )
    return families


def _choose(scores: np.ndarray, order: np.ndarray):
    """scores (N,3), order (N,3) -> letter (N,), action (N,), tie (N,). Ties resolve by np.argmax (first max)."""
    letter = scores.argmax(1)
    action = order[np.arange(len(order)), letter]
    tie = (scores == scores.max(1, keepdims=True)).sum(1) > 1
    return letter, action, tie


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def summarize(rows, n_families: int = 24) -> dict:
    """Summarize the complete latent-scope grid. Raises ValueError on any invalid or incomplete input."""
    if not _is_int(n_families) or n_families < 1:
        raise ValueError(f"n_families must be a positive int, got {n_families!r}")
    parsed = [_parse(r, i) for i, r in enumerate(rows)]
    families = _validate_grid(parsed, n_families)
    parsed.sort(key=lambda r: (r["family"], r["binding"], r["scope"], r["order"]))
    n = len(parsed)

    fam = np.array([families.index(r["family"]) for r in parsed])
    binding = np.array([r["binding"] for r in parsed])
    scope = np.array([r["scope"] for r in parsed])
    order = np.array([r["order"] for r in parsed])
    gold = np.array([r["gold"] for r in parsed])
    inferred = np.array([r["inferred"] for r in parsed])
    logits = np.stack([r["logits"] for r in parsed], axis=1)  # (arms, N, 3)
    ai = {a: k for k, a in enumerate(ARMS)}
    gold_letter = (order == gold[:, None]).argmax(1)

    # Gates: replay identity and non-constant base letter. Hook firing is asserted by the runner, not here
    # (unchanged logits under an intervention are permissible).
    if not np.array_equal(logits[ai["self"]], logits[ai["base"]]):
        bad = np.flatnonzero((logits[ai["self"]] != logits[ai["base"]]).any(1))
        p = parsed[bad[0]]
        raise ValueError(
            f"self logits differ from base in {len(bad)} rows (replay identity broken), first: "
            f"{p['family']} {BINDINGS[p['binding']]} scope {p['scope']} order {p['order']}"
        )
    base_letter, _, _ = _choose(logits[ai["base"]], order)
    if n_families > 1 and len(set(base_letter.tolist())) <= 1:
        raise ValueError("base answers a constant letter across the whole grid")

    chosen, tie, correct = {}, {}, {}
    letter_of = {}
    for arm in ARMS:
        letter_of[arm], chosen[arm], tie[arm] = _choose(logits[ai[arm]], order)
        correct[arm] = chosen[arm] == gold
    probs = {arm: _softmax(logits[ai[arm]]) for arm in ARMS}
    gold_prob = {arm: probs[arm][np.arange(n), gold_letter] for arm in ARMS}

    # requests = family x binding x scope (6 permutations each); rows are sorted so request id is row // 6.
    rid = np.arange(n) // 6
    req_binding, req_scope = binding[::6], scope[::6]
    assert (rid == np.unique(fam * 4 + binding * 2 + scope, return_inverse=True)[1]).all()
    n_req = len(req_binding)

    def block(arm: str, b: int, s: int | None) -> dict:
        m = binding == b if s is None else (binding == b) & (scope == s)
        rm = (req_binding == b) if s is None else (req_binding == b) & (req_scope == s)
        c = correct[arm]
        all_ok = np.bincount(rid, weights=c.astype(float), minlength=n_req) == 6
        cb = correct["base"]
        ch, chb = chosen[arm], chosen["base"]
        g = gold[m]
        out = {
            "n_rows": int(m.sum()),
            "n_correct": int(c[m].sum()),
            "accuracy": float(c[m].mean()),
            "n_ties": int(tie[arm][m].sum()),
            "robust_all_orders": {"n_requests": int(rm.sum()), "n_correct": int(all_ok[rm].sum())},
            "softmax": {
                "mean_gold_prob": float(gold_prob[arm][m].mean()),
                "greedy_accuracy": float(c[m].mean()),
                "sampling_minus_greedy": float(gold_prob[arm][m].mean() - c[m].mean()),
                "mean_top_prob": float(probs[arm][m].max(1).mean()),
            },
            "letter_counts": {L: int((letter_of[arm][m] == k).sum()) for k, L in enumerate(LETTERS)},
            "chosen_action": {
                "gold": int((ch[m] == g).sum()),
                "counterpart": int((ch[m] == (g ^ 1)).sum()),
                "third": int((ch[m] == 2).sum()),
            },
            "vs_base": {
                "gains": int((c & ~cb)[m].sum()),
                "harms": int((~c & cb)[m].sum()),
                "both_correct": int((c & cb)[m].sum()),
                "both_wrong": int((~c & ~cb)[m].sum()),
                "flips": int((ch != chb)[m].sum()),
            },
        }
        out["vs_base"]["net"] = out["vs_base"]["gains"] - out["vs_base"]["harms"]
        if BINDINGS[b] == "reversed":
            ca = out["chosen_action"]
            out["rule_following"] = {
                "followed_reversal": ca["gold"],
                "stuck_to_old_action": ca["counterpart"],
                "third": ca["third"],
            }
        return out

    arms_out = {}
    for arm in ARMS:
        arms_out[arm] = {}
        for b, bname in enumerate(BINDINGS):
            d = block(arm, b, None)
            d["by_scope"] = {str(s): block(arm, b, s) for s in (0, 1)}
            arms_out[arm][bname] = d

    # Scope inference (the automatic arm's gate): inferred_scope vs the request's scope.
    inf_ok = inferred == scope
    req_inf_all_ok = np.bincount(rid, weights=inf_ok.astype(float), minlength=n_req) == 6
    req_inf_sum = np.bincount(rid, weights=inferred.astype(float), minlength=n_req)
    scope_inference = {}
    for b, bname in enumerate(BINDINGS):
        m = binding == b
        scope_inference[bname] = {
            "n_rows": int(m.sum()),
            "n_correct": int(inf_ok[m].sum()),
            "n_inferred_exception": int(inferred[m].sum()),
            "confusion_true_by_inferred": {
                str(s): {str(i): int(((scope == s) & (inferred == i) & m).sum()) for i in (0, 1)} for s in (0, 1)
            },
            "requests": int((req_binding == b).sum()),
            "requests_correct_on_all_orders": int(req_inf_all_ok[req_binding == b].sum()),
            "requests_with_inconsistent_inference_across_orders": int(
                ((req_inf_sum > 0) & (req_inf_sum < 6))[req_binding == b].sum()
            ),
        }

    # Per-family mean scores (fraction correct over both scopes x six orders = 12 rows), the paired unit.
    family_scores = {}
    for arm in ARMS:
        family_scores[arm] = {}
        for b, bname in enumerate(BINDINGS):
            m = binding == b
            tot = np.bincount(fam[m], weights=correct[arm][m].astype(float), minlength=n_families)
            cnt = np.bincount(fam[m], minlength=n_families)
            family_scores[arm][bname] = {f: float(tot[k] / cnt[k]) for k, f in enumerate(families)}

    contrasts = []
    for name, role, bname, a, b in CONTRASTS:
        sa = [family_scores[a][bname][f] for f in families]
        sb = [family_scores[b][bname][f] for f in families]
        contrasts.append(
            {
                "name": name,
                "role": role,
                "binding": bname,
                "minuend": a,
                "subtrahend": b,
                **paired_diff(sa, sb, n_boot=N_BOOT, seed=SEED, level=LEVEL),
            }
        )
    primary = next(c for c in contrasts if c["role"] == "primary")

    return {
        "protocol": {
            "primary_endpoint": "reversed binding: oracle projection minus base, per-family mean fraction correct "
            "(both scopes x six orders = 12 requests-orders per family)",
            "primary_test": f"percentile bootstrap over {n_families} paired family differences, {N_BOOT} draws, "
            f"seed {SEED}, {int(LEVEL * 100)}% interval (platokey.stats.paired_diff, no clusters)",
            "n_boot": N_BOOT,
            "seed": SEED,
            "level": LEVEL,
            "correct_means": "np.argmax over A/B/C raw scores (first max on exact ties) equals gold; ties are still counted",
            "arms": list(ARMS),
            "bindings": list(BINDINGS),
            "expected_rows_per_binding": 12 * n_families,
            "expected_requests_per_binding": 2 * n_families,
            "constant_base_letter_check": n_families > 1,
        },
        "n_rows": n,
        "n_families": n_families,
        "families": families,
        "primary": primary,
        "contrasts": contrasts,
        "arms": arms_out,
        "scope_inference": scope_inference,
        "family_scores": family_scores,
    }
