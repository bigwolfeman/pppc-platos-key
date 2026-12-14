"""Scorer for the contrastive project-write transfer study.

Planned experiment: lab/experiments/planned/2026-12-14-contrastive-project-writes.md

Pseudocode (same control flow as the code):

    compare(rows):
        gates:  every row has exactly the sealed fields, correct types, unique id and unique cell
                32 families x 16 rows = 2 conflict groups + 1 agree group + 1 unrelated group
                every group is a quartet {variant 0/1} x {project 0/1} with the required gold pattern
                gold orientation is balanced over families for each (kind, group)
                every row has pred for exactly the 11 arms, each in {0, 1}
                repeat == native on every row
        a failed gate raises GateError; nothing is scored partially
        per arm, per kind: rows right, twins (same family/group/variant) both right, quartets all right
        per arm vs native: fixes (native wrong, arm right) and losses, by kind and unit
        per family: number of all-right conflict quartets (0..2); also split by group 0 / 1
        contrast(a, b): d[f] = a[f] - b[f]; bootstrap over the 32 families, 10_000 resamples,
                        numpy default_rng(0), percentile 95 interval of the mean difference
        interaction: d[f] = (warm_diff - warm_ce) - (cold_diff - cold_ce)

Row fields: id, family, project, kind, group, variant, gold, pred. A row holds no other field. The scorer
cannot see North/East order or which property a project follows, so those balance checks belong to the case
generator. The scorer checks what gold shows: twin reversal, variant reversal and orientation balance.

Summary schema (``SCHEMA``): see ``compare`` and tests/unit/test_binding_score.py. Every value is a JSON type.
"""

from __future__ import annotations

import numpy as np

SCHEMA = "binding_score/1"
ARMS = (
    "native",
    "note",
    "linear_ce",
    "linear_diff",
    "linear_swap",
    "cold_ce",
    "cold_diff",
    "warm_ce",
    "warm_diff",
    "warm_swap",
    "repeat",
)
FIELDS = ("id", "family", "project", "kind", "group", "variant", "gold", "pred")
KINDS = ("conflict", "agree", "unrelated")
GROUPS = {"conflict": (0, 1), "agree": (0,), "unrelated": (0,)}
N_FAMILIES = 32
ROWS_PER_FAMILY = 16
N_BOOT = 10_000
BOOT_SEED = 0
CI_PERCENT = (2.5, 97.5)
PRIMARY = {
    "linear_diff_vs_linear_ce": ("linear_diff", "linear_ce"),
    "warm_diff_vs_cold_diff": ("warm_diff", "cold_diff"),
}
SECONDARY = {
    "linear_diff_vs_linear_swap": ("linear_diff", "linear_swap"),
    "warm_diff_vs_warm_swap": ("warm_diff", "warm_swap"),
    "warm_ce_vs_cold_ce": ("warm_ce", "cold_ce"),
    "warm_diff_vs_warm_ce": ("warm_diff", "warm_ce"),
    "cold_diff_vs_cold_ce": ("cold_diff", "cold_ce"),
}
_CELLS = tuple((v, p) for v in (0, 1) for p in (0, 1))


class GateError(ValueError):
    """A scoring gate failed. The run is broken; fix it and run again."""

    def __init__(self, failures):
        self.failures = list(failures)
        super().__init__("; ".join(self.failures))


def _is_int(value, allowed=None):
    ok = isinstance(value, int) and not isinstance(value, bool)
    return ok and (allowed is None or value in allowed)


def _structure(rows):
    """Run the label-side gates. Return ({(family, kind, group): {(variant, project): row}}, gate report)."""
    fail = []
    if not isinstance(rows, (list, tuple)):
        raise GateError(["rows must be a list of dicts"])
    cells, ids = {}, set()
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
            and _is_int(row["group"])
            and _is_int(row["variant"], (0, 1))
            and _is_int(row["gold"], (0, 1))
            and row["kind"] in KINDS
        )
        if not typed:
            fail.append(f"row {i} has a bad family/project/kind/group/variant/gold value")
            continue
        if row["group"] not in GROUPS[row["kind"]]:
            fail.append(f"row {i} group {row['group']} not allowed for kind {row['kind']}")
            continue
        quartet = cells.setdefault((row["family"], row["kind"], row["group"]), {})
        key = (row["variant"], row["project"])
        if key in quartet:
            fail.append(f"duplicate cell family={row['family']} {row['kind']} group={row['group']} {key}")
        quartet[key] = row
    if fail:
        raise GateError(fail)

    families = sorted({f for f, _, _ in cells})
    if families != list(range(N_FAMILIES)):
        fail.append(f"families must be exactly 0..{N_FAMILIES - 1}; got {len(families)} (first bad: {families[:3]}...)")
    expected = {(k, g) for k in KINDS for g in GROUPS[k]}
    for f in families:
        have = {(k, g) for ff, k, g in cells if ff == f}
        if have != expected:
            fail.append(f"family {f} groups {sorted(have ^ expected)} missing or extra")
    for key, quartet in sorted(cells.items()):
        if set(quartet) != set(_CELLS):
            fail.append(f"quartet {key} has cells {sorted(quartet)}; need {_CELLS}")
    if fail:
        raise GateError(fail)

    orientation = {}
    for (f, kind, group), q in sorted(cells.items()):
        gold = {c: q[c]["gold"] for c in _CELLS}
        for v in (0, 1):
            twins_differ = gold[(v, 0)] != gold[(v, 1)]
            if twins_differ != (kind == "conflict"):
                want = "differ" if kind == "conflict" else "match"
                fail.append(f"quartet {(f, kind, group)} variant {v} twin gold must {want}")
        for p in (0, 1):
            if gold[(0, p)] == gold[(1, p)]:
                fail.append(f"quartet {(f, kind, group)} project {p} gold does not reverse across variants")
        orientation.setdefault((kind, group), []).append(gold[(0, 0)])
    for (kind, group), values in sorted(orientation.items()):
        if sum(values) * 2 != len(values):
            fail.append(
                f"orientation (gold of project 0, variant 0) unbalanced for {kind} group {group}: {sum(values)}/{len(values)}"
            )
    if fail:
        raise GateError(fail)
    report = {
        "families": len(families),
        "rows": len(rows),
        "quartets": len(cells),
        "rows_per_family": ROWS_PER_FAMILY,
        "gold_ones": sum(r["gold"] for r in rows),
        "orientation_balanced_groups": len(orientation),
    }
    return cells, report


def _check_preds(rows):
    fail = []
    for i, row in enumerate(rows):
        pred = row["pred"]
        if not isinstance(pred, dict) or set(pred) != set(ARMS):
            got = sorted(set(pred) ^ set(ARMS)) if isinstance(pred, dict) else "not a dict"
            fail.append(f"row {i} pred arms mismatch: {got}")
        elif not all(_is_int(v, (0, 1)) for v in pred.values()):
            fail.append(f"row {i} has a pred that is not int 0 or 1")
    if fail:
        raise GateError(fail)
    mismatched = sum(r["pred"]["repeat"] != r["pred"]["native"] for r in rows)
    if mismatched:
        raise GateError([f"repeat differs from native on {mismatched} of {len(rows)} rows"])


def _unit_stats(cells, arm):
    """Per (kind, group, family): list of 4 booleans (row right) ordered like _CELLS."""
    return {key: [q[c]["pred"][arm] == q[c]["gold"] for c in _CELLS] for key, q in cells.items()}


def _twin_right(ok):
    """ok is ordered (v0p0, v0p1, v1p0, v1p1). Return the two twin pairs' both-right flags."""
    return [ok[0] and ok[1], ok[2] and ok[3]]


def _kind_block(stats, kind):
    keys = [k for k in stats if k[1] == kind]
    groups = GROUPS[kind]
    out = {"rows": {}, "twins": {}, "quartets": {}}
    for name, per in (
        ("rows", lambda ok: sum(ok)),
        ("twins", lambda ok: sum(_twin_right(ok))),
        ("quartets", lambda ok: int(all(ok))),
    ):
        by_group = {str(g): sum(per(stats[k]) for k in keys if k[2] == g) for g in groups}
        total = {"rows": 4, "twins": 2, "quartets": 1}[name] * len(keys)
        out[name] = {"correct": sum(by_group.values()), "of": total, "by_group": by_group}
    hist = [0] * 5
    for k in keys:
        hist[sum(stats[k])] += 1
    out["quartet_correct_rows_hist"] = hist
    return out


def _regress(stats, base, kind):
    keys = [k for k in stats if k[1] == kind]
    units = {
        "rows": lambda ok: list(ok),
        "twins": _twin_right,
        "quartets": lambda ok: [all(ok)],
    }
    out = {}
    for name, fn in units.items():
        fixes = losses = 0
        for k in keys:
            for b, a in zip(fn(base[k]), fn(stats[k])):
                fixes += (not b) and a
                losses += b and (not a)
        out[name] = {"fixes": int(fixes), "losses": int(losses), "net": int(fixes - losses)}
    return out


def _family_vector(stats, kind, groups=None):
    """Per family count of all-right quartets of a kind (optionally only some groups)."""
    vec = np.zeros(N_FAMILIES, dtype=np.int64)
    for (f, k, g), ok in stats.items():
        if k == kind and (groups is None or g in groups):
            vec[f] += all(ok)
    return vec


def _bootstrap(diff):
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, N_FAMILIES, size=(N_BOOT, N_FAMILIES))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, CI_PERCENT)
    return float(lo), float(hi)


def _contrast(diff):
    """Summary of a per-family paired difference vector."""
    lo, hi = _bootstrap(diff)
    return {
        "mean_per_family": float(diff.mean()),
        "total": int(diff.sum()),
        "ci95": [lo, hi],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "family_wins": int((diff > 0).sum()),
        "family_losses": int((diff < 0).sum()),
        "family_ties": int((diff == 0).sum()),
    }


def _arm_contrast(vec, a, b, quartets):
    out = {
        "a": a,
        "b": b,
        "metric": "all_correct_conflict_quartets",
        "a_total": int(vec[a].sum()),
        "b_total": int(vec[b].sum()),
    }
    out.update(_contrast(vec[a] - vec[b]))
    out["quartets_a_only"] = quartets[(a, b)]
    out["quartets_b_only"] = quartets[(b, a)]
    return out


def compare(rows):
    """Score the 32-family test set. Return a JSON-ready summary; raise GateError if any gate fails.

    Schema (all keys always present):
      schema, n{families, rows, quartets, conflict_quartets, ...}, gates{...},
      arms[arm]{conflict|agree|unrelated: {rows, twins, quartets: {correct, of, by_group}, quartet_correct_rows_hist},
                vs_native: {kind: {rows|twins|quartets: {fixes, losses, net}}}  (all zero for native itself)},
      bootstrap{method, resamples, seed, ci_percent, unit, estimand},
      contrasts{primary{name: C}, secondary{name: C}, interaction{...}}
      C = {a, b, metric, a_total, b_total, mean_per_family, total, ci95, ci_excludes_zero, family_wins,
           family_losses, family_ties, quartets_a_only, quartets_b_only, by_group{"0": D, "1": D}}
      D = {a_total, b_total, mean_per_family, total, ci95, ci_excludes_zero, family_wins, family_losses, family_ties}
    """
    cells, structure = _structure(rows)
    _check_preds(rows)
    stats = {arm: _unit_stats(cells, arm) for arm in ARMS}
    arms = {}
    for arm in ARMS:
        entry = {kind: _kind_block(stats[arm], kind) for kind in KINDS}
        entry["vs_native"] = {kind: _regress(stats[arm], stats["native"], kind) for kind in KINDS}
        arms[arm] = entry

    vec = {arm: _family_vector(stats[arm], "conflict") for arm in ARMS}
    by_group = {g: {arm: _family_vector(stats[arm], "conflict", (g,)) for arm in ARMS} for g in (0, 1)}
    conflict_keys = [k for k in cells if k[1] == "conflict"]
    quartets = {
        (a, b): sum(all(stats[a][k]) and not all(stats[b][k]) for k in conflict_keys)
        for a in ARMS
        for b in ARMS
        if a != b
    }

    def build(a, b):
        out = _arm_contrast(vec, a, b, quartets)
        out["by_group"] = {}
        for g in (0, 1):
            ga, gb = by_group[g][a], by_group[g][b]
            entry = {"a_total": int(ga.sum()), "b_total": int(gb.sum())}
            entry.update(_contrast(ga - gb))
            out["by_group"][str(g)] = entry
        return out

    def interaction(v):
        return (v["warm_diff"] - v["warm_ce"]) - (v["cold_diff"] - v["cold_ce"])

    inter = {
        "formula": "(warm_diff - warm_ce) - (cold_diff - cold_ce)",
        "metric": "all_correct_conflict_quartets",
        "warm_diff_minus_warm_ce_total": int((vec["warm_diff"] - vec["warm_ce"]).sum()),
        "cold_diff_minus_cold_ce_total": int((vec["cold_diff"] - vec["cold_ce"]).sum()),
    }
    inter.update(_contrast(interaction(vec)))
    inter["by_group"] = {str(g): _contrast(interaction(by_group[g])) for g in (0, 1)}

    return {
        "schema": SCHEMA,
        "n": {
            "families": structure["families"],
            "rows": structure["rows"],
            "quartets": structure["quartets"],
            "conflict_quartets": 2 * N_FAMILIES,
            "conflict_twins": 4 * N_FAMILIES,
            "agree_quartets": N_FAMILIES,
            "unrelated_quartets": N_FAMILIES,
        },
        "gates": {
            "structure": "pass",
            "preds_complete": "pass",
            "repeat_equals_native": "pass",
            "gold_ones": structure["gold_ones"],
            "orientation_balanced_groups": structure["orientation_balanced_groups"],
        },
        "arms": arms,
        "bootstrap": {
            "method": "whole-family percentile bootstrap of the mean paired difference",
            "resamples": N_BOOT,
            "seed": BOOT_SEED,
            "ci_percent": list(CI_PERCENT),
            "unit": "family",
            "estimand": "all-correct conflict quartets per family (0..2), first arm minus second arm",
        },
        "contrasts": {
            "primary": {name: build(*pair) for name, pair in PRIMARY.items()},
            "secondary": {name: build(*pair) for name, pair in SECONDARY.items()},
            "interaction": inter,
        },
    }
