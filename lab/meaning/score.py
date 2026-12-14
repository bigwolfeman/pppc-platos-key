"""Scorer for the new-wording consolidation study. Pure numpy, no model or data access.

Planned experiment: lab/experiments/planned/2026-12-14-new-wording-consolidation.md

Pseudocode (same control flow as the code):

    compare(rows, smoke=False):
        gates (any failure raises GateError, nothing is scored partially):
            every row has exactly FIELDS with the right types; scores has exactly the 13 ARMS, finite numbers
            ids unique; (family, group, project, variant) keys unique
            families are exactly 0..31 (audit) or 40..43 (smoke); every family has 5 groups x 4 cells = 20 rows
            per quartet and project: the two variants have opposite gold
            per quartet and variant: twins (project 0 vs 1) have opposite gold for novel0/novel1/familiar,
                equal gold for agree/other
            scores["repeat"] == scores["native"] on every row
        prediction of an arm on a row: East (1) iff margin > 0, a tie goes North (0)
        per arm and group (and pooled "novel" = novel0 + novel1), three unit kinds:
            single  = a row;  quartet = all 4 rows right;  variant = both project rows of one variant right
            k/n, fix (native wrong, arm right), brk (native right, arm wrong), prior (native right: brk/prior
            is the share of prior successes lost)
        directed discrimination of a twin (A = project 0, B = project 1, same family, group, variant):
            hit iff (2*gold_A - 1) * ((s_A - native_A) - (s_B - native_B)) > 0; exactly 0 is a tie (not a hit)
        contrast(a, b): per-family d[f] = a[f] - b[f]; mean over families; 95% percentile interval of the
            bootstrap over families (seed 0, 10_000 draws); pos/tie/neg = families with d > 0, == 0, < 0
        primary 1: complete novel quartets, rewrite - sham (n = 2 per family)
        primary 2: directed hits on novel twins, meaning - literal (n = 4 per family)
        group "other": rate of originally-correct native rows an arm breaks, gate - four (negative favors gate);
            bootstrap ratio of sums; a draw with zero originally-correct rows is dropped and counted in "drop";
            with zero such rows in the data the rate and interval are None

Row fields: id, family, project, variant, group, gold, scores (``{arm: East-minus-North margin}``).
Every value in the summary is a JSON type.
"""

from __future__ import annotations

import math

import numpy as np

SCHEMA = "meaning_score/1"
ARMS = (
    "native",
    "repeat",
    "note",
    "wake",
    "sham",
    "rewrite",
    "oracle",
    "swapped",
    "lexical",
    "meaning",
    "literal",
    "four",
    "gate",
)
FIELDS = ("id", "family", "project", "variant", "group", "gold", "scores")
GROUPS = ("novel0", "novel1", "familiar", "agree", "other")
OPPOSITE = ("novel0", "novel1", "familiar")  # twins across projects have opposite gold; others equal
NOVEL = ("novel0", "novel1")
AUDIT_FAMILIES = tuple(range(32))
SMOKE_FAMILIES = tuple(range(40, 44))
ROWS_PER_FAMILY = 20
N_BOOT = 10_000
BOOT_SEED = 0
CI_PERCENT = (2.5, 97.5)
CELLS = tuple((v, p) for v in (0, 1) for p in (0, 1))  # (variant, project)
QUARTET_CONTRASTS = {
    "rewrite_vs_sham": ("rewrite", "sham"),  # first primary
    "rewrite_vs_lexical": ("rewrite", "lexical"),
    "rewrite_vs_wake": ("rewrite", "wake"),
    "oracle_vs_rewrite": ("oracle", "rewrite"),
    "gate_vs_four": ("gate", "four"),
    "meaning_vs_literal": ("meaning", "literal"),
    "meaning_vs_rewrite": ("meaning", "rewrite"),
    "rewrite_vs_swapped": ("rewrite", "swapped"),
}
DIRECTED_CONTRASTS = {
    "meaning_vs_literal": ("meaning", "literal"),  # second primary
    "rewrite_vs_sham": ("rewrite", "sham"),
    "meaning_vs_rewrite": ("meaning", "rewrite"),
}


class GateError(ValueError):
    """A scoring gate failed. The run is broken; fix it and run again."""

    def __init__(self, failures):
        self.failures = list(failures)
        super().__init__("; ".join(self.failures))


def _is_int(value, allowed=None):
    ok = isinstance(value, int) and not isinstance(value, bool)
    return ok and (allowed is None or value in allowed)


def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _structure(rows, smoke):
    """Run every gate. Return {(family, group): {(variant, project): row}} and a gate report."""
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


def _right(row, arm):
    return int(row["scores"][arm] > 0) == row["gold"]


def _units(q, arm):
    """Right-flags of one quartet per unit kind, ordered by cell (variant, project)."""
    ok = [_right(q[c], arm) for c in CELLS]
    return {
        "single": ok,
        "quartet": [all(ok)],
        "variant": [ok[0] and ok[1], ok[2] and ok[3]],
    }


def _group_block(cells, arm, groups):
    out = {}
    for kind in ("single", "quartet", "variant"):
        k = n = fix = brk = prior = 0
        for (_, g), q in cells.items():
            if g not in groups:
                continue
            for a, b in zip(_units(q, arm)[kind], _units(q, "native")[kind]):
                n += 1
                k += a
                prior += b
                fix += (not b) and a
                brk += b and (not a)
        out[kind] = {"k": int(k), "n": n, "fix": int(fix), "brk": int(brk), "prior": int(prior)}
    return out


def _twins(cells, groups):
    """Yield (family, q) pairs of same-evidence twins: (family, variant, row of project 0, row of project 1)."""
    for (f, g), q in sorted(cells.items()):
        if g in groups:
            for v in (0, 1):
                yield f, q[(v, 0)], q[(v, 1)]


def _directed_hit(a, b, arm):
    """+1 hit, 0 tie, -1 miss for one twin (A = project 0, B = project 1)."""
    shift = (a["scores"][arm] - a["scores"]["native"]) - (b["scores"][arm] - b["scores"]["native"])
    value = (2 * a["gold"] - 1) * shift
    return (value > 0) - (value < 0)


def _directed_vec(cells, arm, groups, families):
    hit = {f: 0 for f in families}
    tie = {f: 0 for f in families}
    n = 0
    for f, a, b in _twins(cells, groups):
        h = _directed_hit(a, b, arm)
        hit[f] += h > 0
        tie[f] += h == 0
        n += 1
    return np.array([hit[f] for f in families]), np.array([tie[f] for f in families]), n


def _quartet_vec(cells, arm, groups, families):
    vec = {f: 0 for f in families}
    for (f, g), q in cells.items():
        if g in groups:
            vec[f] += all(_right(q[c], arm) for c in CELLS)
    return np.array([vec[f] for f in families])


def _boot_idx(nf):
    return np.random.default_rng(BOOT_SEED).integers(0, nf, size=(N_BOOT, nf))


def _contrast(va, vb, n, unit_note):
    """Paired per-family contrast of two count vectors; n is the number of units behind each count."""
    d = (va - vb).astype(float)
    nf = len(d)
    lo, hi = np.percentile(d[_boot_idx(nf)].mean(axis=1), CI_PERCENT)
    return {
        "ka": int(va.sum()),
        "kb": int(vb.sum()),
        "n": int(n),
        "fam": nf,
        "d": float(d.mean()),
        "ci": [float(lo), float(hi)],
        "pos": int((d > 0).sum()),
        "tie": int((d == 0).sum()),
        "neg": int((d < 0).sum()),
        "unit": unit_note,
    }


def _break_vec(cells, arm, group, families):
    brk = {f: 0 for f in families}
    prior = {f: 0 for f in families}
    for (f, g), q in cells.items():
        if g == group:
            for c in CELLS:
                if _right(q[c], "native"):
                    prior[f] += 1
                    brk[f] += not _right(q[c], arm)
    return np.array([brk[f] for f in families]), np.array([prior[f] for f in families])


def _rate_contrast(cells, a, b, group, families):
    """Rate of originally-correct native rows broken by a minus by b (negative favors a)."""
    ba, prior = _break_vec(cells, a, group, families)
    bb, _ = _break_vec(cells, b, group, families)
    num = ba - bb
    nf = len(num)
    out = {
        "ka": int(ba.sum()),
        "kb": int(bb.sum()),
        "n": int(prior.sum()),
        "fam": nf,
        "d": None,
        "ci": None,
        "drop": 0,
        "pos": int((num > 0).sum()),
        "tie": int((num == 0).sum()),
        "neg": int((num < 0).sum()),
        "unit": "rate",
    }
    if prior.sum() == 0:
        return out
    out["d"] = float(num.sum() / prior.sum())
    idx = _boot_idx(nf)
    den = prior[idx].sum(axis=1)
    ok = den > 0
    out["drop"] = int((~ok).sum())
    if ok.any():
        rates = num[idx].sum(axis=1)[ok] / den[ok]
        out["ci"] = [float(x) for x in np.percentile(rates, CI_PERCENT)]
    return out


def compare(rows, smoke=False):
    """Gate then score synthetic or real binary rows. Raises GateError on any gate failure."""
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
            hit, tie, n = _directed_vec(cells, a, gs, families)
            directed[a][name] = {"k": int(hit.sum()), "n": n, "ties": int(tie.sum())}

    def quartet(a, b):
        va, vb = (_quartet_vec(cells, x, NOVEL, families) for x in (a, b))
        return _contrast(va, vb, 2 * len(families), "quartets_per_family")

    def dirc(a, b):
        va, vb = (_directed_vec(cells, x, NOVEL, families) for x in (a, b))
        out = _contrast(va[0], vb[0], va[2], "hits_per_family")
        out["ties_a"], out["ties_b"] = int(va[1].sum()), int(vb[1].sum())
        return out

    return {
        "schema": SCHEMA,
        "smoke": bool(smoke),
        "gate": gate,
        "arms": arms,
        "directed": directed,
        "primary": {
            "rewrite_vs_sham_quartets": quartet("rewrite", "sham"),
            "meaning_vs_literal_directed": dirc("meaning", "literal"),
        },
        "quartets": {k: quartet(*v) for k, v in QUARTET_CONTRASTS.items()},
        "directed_contrasts": {k: dirc(*v) for k, v in DIRECTED_CONTRASTS.items()},
        "other_breaks": _rate_contrast(cells, "gate", "four", "other", families),
    }
