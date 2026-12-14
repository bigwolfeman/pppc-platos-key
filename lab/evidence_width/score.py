"""Independent paired scorer for the evidence-width study. Pure numpy, no model or data access.

Row schema, k/n, goals, group, family and twin patterns, keys and intervals follow lab/meaning/score.py
(its arm-independent helpers are reused). Only the arm set, the contrasts and the interval units differ.

Pseudocode (same control flow as the code):

    compare(rows, smoke=False):
        gates (any failure raises GateError, nothing is scored partially):
            every row has exactly FIELDS with the right types; scores has exactly the 16 ARMS, finite numbers
            ids unique; (family, group, project, variant) keys unique
            families are exactly 0..31 (audit) or 40..43 (smoke); every family has 5 groups x 4 cells = 20 rows
            per quartet and project: the two variants have opposite gold
            per quartet and variant: twins (project 0 vs 1) have opposite gold for novel0/novel1/familiar,
                equal gold for agree/other
            scores["repeat"] == scores["native"] on every row (a disabled or identical repeat is native)
        prediction of an arm on a row: East (1) iff margin > 0, a tie goes North (0)
        per arm and group (and pooled "novel" = novel0 + novel1): single / quartet (all four answers right) /
            variant units: k/n, fix (native wrong, arm right), brk (native right, arm wrong), prior
            (regressions vs native = brk of prior)
        directed hit of a twin (A = project 0, B = project 1): (2*gold_A - 1) * (shift_A - shift_B) > 0
            with shift = arm margin - native margin; exactly 0 is a tie and counts as a miss
        contrast(a, b) on novel, for two metrics (quartet = complete quartet, directed = correct directed twin):
            unit flags per family (2 quartets or 4 twins); fractions are sums over the 32 (or 4) families
            divided by the total number of units n, never counts per family
            d = ka/n - kb/n; 95% percentile interval of d from 10_000 bootstrap draws of families
            (seed 0, independent families); fixed = units a right and b not, broken = b right and a not
            (ka - kb = fixed - broken); wins/ties/losses = families with a > b, == b, < b
        primary:    full vs learned, views vs sham
        secondary:  full vs random, views vs full, views32 vs learned
        diagnostic: depth vs full, full vs lexical, views vs swapped, combined vs views, combined vs vote,
                    full vs gate, gate vs fixed
        unrelated prior losses (group "other"): gate vs fixed and gate vs full, rate of originally-correct
            native rows an arm breaks, ratio-of-sums bootstrap; draws with no such rows are dropped and counted
            in "drop"; with zero such rows in the data the rate and interval are None

Every value in the summary is a JSON type.
"""

from __future__ import annotations

import numpy as np

from lab.meaning.score import (
    AUDIT_FAMILIES,
    CELLS,
    CI_PERCENT,
    GROUPS,
    NOVEL,
    OPPOSITE,
    ROWS_PER_FAMILY,
    SMOKE_FAMILIES,
    GateError,
    _boot_idx,
    _directed_hit,
    _group_block,
    _is_int,
    _is_num,
    _rate_contrast,
    _right,
)

SCHEMA = "evidence_width_score/1"
ARMS = (
    "native",
    "repeat",
    "note",
    "lexical",
    "learned",
    "random",
    "full",
    "sham",
    "views",
    "views32",
    "depth",
    "swapped",
    "vote",
    "combined",
    "gate",
    "fixed",
)
FIELDS = ("id", "family", "project", "variant", "group", "gold", "scores")
PRIMARY = {
    "full_vs_learned": ("full", "learned"),
    "views_vs_sham": ("views", "sham"),
}
SECONDARY = {
    "full_vs_random": ("full", "random"),
    "views_vs_full": ("views", "full"),
    "views32_vs_learned": ("views32", "learned"),
}
DIAGNOSTIC = {
    "depth_vs_full": ("depth", "full"),
    "full_vs_lexical": ("full", "lexical"),
    "views_vs_swapped": ("views", "swapped"),
    "combined_vs_views": ("combined", "views"),
    "combined_vs_vote": ("combined", "vote"),
    "full_vs_gate": ("full", "gate"),
    "gate_vs_fixed": ("gate", "fixed"),
}
OTHER_BREAKS = {
    "gate_vs_fixed": ("gate", "fixed"),
    "gate_vs_full": ("gate", "full"),
}
METRICS = ("quartet", "directed")


def _structure(rows, smoke):
    """Run every gate. Return {(family, group): {(variant, project): row}}, the sorted families, a report."""
    if not isinstance(rows, (list, tuple)):
        raise GateError(["rows must be a list of dicts"])
    fail = []
    cells, ids, keys = {}, set(), set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            fail.append(f"row {i} is not a dict")
            continue
        if set(row) != set(FIELDS):
            fail.append(f"row {i} fields {sorted(set(row) ^ set(FIELDS))} missing or extra")
            continue
        if not (isinstance(row["id"], str) and row["id"]):
            fail.append(f"row {i} id is not a non-empty str")
        elif row["id"] in ids:
            fail.append(f"duplicate id {row['id']!r}")
        else:
            ids.add(row["id"])
        typed = (
            _is_int(row["family"])
            and _is_int(row["project"], (0, 1))
            and _is_int(row["variant"], (0, 1))
            and _is_int(row["gold"], (0, 1))
            and row["group"] in GROUPS
        )
        if not typed:
            fail.append(f"row {i} has a bad family/project/variant/group/gold value")
            continue
        scores = row["scores"]
        if not isinstance(scores, dict) or set(scores) != set(ARMS):
            got = sorted(set(scores) ^ set(ARMS)) if isinstance(scores, dict) else "not a dict"
            fail.append(f"row {i} scores arms mismatch: {got}")
            continue
        if not all(_is_num(v) for v in scores.values()):
            fail.append(f"row {i} has a score that is not a finite number")
            continue
        if scores["repeat"] != scores["native"]:
            fail.append(f"row {i} repeat margin {scores['repeat']!r} differs from native {scores['native']!r}")
        key = (row["family"], row["group"], row["variant"], row["project"])
        if key in keys:
            fail.append(f"duplicate key {key}")
            continue
        keys.add(key)
        cells.setdefault((row["family"], row["group"]), {})[(row["variant"], row["project"])] = row
    if fail:
        raise GateError(fail)

    want = SMOKE_FAMILIES if smoke else AUDIT_FAMILIES
    families = sorted({f for f, _ in cells})
    if tuple(families) != want:
        fail.append(
            f"families must be exactly {want[0]}..{want[-1]} (smoke={smoke}); got {families[:4]}... ({len(families)})"
        )
    for f in families:
        have = {g for ff, g in cells if ff == f}
        if have != set(GROUPS):
            fail.append(f"family {f} groups {sorted(have ^ set(GROUPS))} missing or extra")
        n = sum(len(q) for (ff, _), q in cells.items() if ff == f)
        if n != ROWS_PER_FAMILY:
            fail.append(f"family {f} has {n} rows; need {ROWS_PER_FAMILY}")
    for key, q in sorted(cells.items()):
        if set(q) != set(CELLS):
            fail.append(f"quartet {key} has cells {sorted(q)}; need {CELLS}")
    if fail:
        raise GateError(fail)

    for (f, g), q in sorted(cells.items()):
        gold = {c: q[c]["gold"] for c in CELLS}
        for p in (0, 1):
            if gold[(0, p)] == gold[(1, p)]:
                fail.append(f"quartet {(f, g)} project {p} gold does not reverse across variants")
        for v in (0, 1):
            differ = gold[(v, 0)] != gold[(v, 1)]
            if differ != (g in OPPOSITE):
                fail.append(f"quartet {(f, g)} variant {v} twin gold must {'differ' if g in OPPOSITE else 'match'}")
    if fail:
        raise GateError(fail)
    report = {
        "families": len(families),
        "rows": len(rows),
        "quartets": len(cells),
        "rows_per_family": ROWS_PER_FAMILY,
        "gold_ones": {g: sum(q[(0, 0)]["gold"] for (_, gg), q in cells.items() if gg == g) for g in GROUPS},
    }
    return cells, families, report


def _flags(cells, arm, metric, groups, families):
    """0/1 unit flags per family, shape (families, units per family), units in sorted (group, variant) order."""
    out = {f: [] for f in families}
    for (f, g), q in sorted(cells.items()):
        if g not in groups:
            continue
        if metric == "quartet":
            out[f].append(int(all(_right(q[c], arm) for c in CELLS)))
        else:
            for v in (0, 1):
                out[f].append(int(_directed_hit(q[(v, 0)], q[(v, 1)], arm) > 0))
    return np.array([out[f] for f in families], dtype=int)


def _ties(cells, arm, groups, families):
    out = {f: 0 for f in families}
    for (f, g), q in cells.items():
        if g in groups:
            out[f] += sum(_directed_hit(q[(v, 0)], q[(v, 1)], arm) == 0 for v in (0, 1))
    return int(sum(out.values()))


def _interval(per_family, n, idx):
    """Fractions of the total n: bootstrap of per-family unit sums over independent families."""
    lo, hi = np.percentile(per_family[idx].sum(axis=1) / n, CI_PERCENT)
    return [float(lo), float(hi)]


def _contrast(fa, fb):
    """Paired contrast of two (families, units) flag arrays, as fractions of the total number of units."""
    nf, per = fa.shape
    n = nf * per
    sa, sb = fa.sum(axis=1), fb.sum(axis=1)
    diff = sa - sb
    idx = _boot_idx(nf)
    ka, kb = int(sa.sum()), int(sb.sum())
    fixed = int(((fa == 1) & (fb == 0)).sum())
    broken = int(((fa == 0) & (fb == 1)).sum())
    return {
        "ka": ka,
        "kb": kb,
        "n": n,
        "fam": nf,
        "frac_a": ka / n,
        "frac_b": kb / n,
        "d": float(diff.sum() / n),
        "ci": _interval(diff, n, idx),
        "ci_a": _interval(sa, n, idx),
        "ci_b": _interval(sb, n, idx),
        "fixed": fixed,
        "broken": broken,
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
        "unit": "quartets" if per == 2 else "twins",
    }


def _novel_contrast(cells, a, b, families):
    return {m: _contrast(_flags(cells, a, m, NOVEL, families), _flags(cells, b, m, NOVEL, families)) for m in METRICS}


def compare(rows, smoke=False):
    """Gate then score binary rows. Raises GateError on any gate failure."""
    cells, families, gate = _structure(rows, smoke)
    blocks = {g: (g,) for g in GROUPS}
    blocks["novel"] = NOVEL
    arms = {a: {name: _group_block(cells, a, gs) for name, gs in blocks.items()} for a in ARMS}

    directed = {}
    for a in ARMS:
        directed[a] = {}
        for name, gs in (
            ("novel0", ("novel0",)),
            ("novel1", ("novel1",)),
            ("novel", NOVEL),
            ("familiar", ("familiar",)),
        ):
            fl = _flags(cells, a, "directed", gs, families)
            directed[a][name] = {"k": int(fl.sum()), "n": int(fl.size), "ties": _ties(cells, a, gs, families)}

    def tier(spec):
        return {k: _novel_contrast(cells, *v, families) for k, v in spec.items()}

    return {
        "schema": SCHEMA,
        "smoke": bool(smoke),
        "gate": gate,
        "arms": arms,
        "directed": directed,
        "primary": tier(PRIMARY),
        "secondary": tier(SECONDARY),
        "diagnostic": tier(DIAGNOSTIC),
        "other_breaks": {k: _rate_contrast(cells, *v[:2], "other", families) for k, v in OTHER_BREAKS.items()},
    }
