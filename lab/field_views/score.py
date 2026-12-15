"""Scorer for the two adapted field benchmarks: Banking (bank2, bank3) and Farm (d3, d5).

Pure Python and NumPy. It reads rows only; it never runs a model, a GPU or the network.

Pseudocode (same control flow as the code):

    compare(rows):
        gates:  every row has exactly the sealed fields for its stream, correct types, unique id
                reward finite (bank in [0,1]); baseline in {0,1}; pred has exactly the 13 arms, each in {0,1}
                distinct False => both candidates identical => equal rewards (Farm also equal success, profit)
                coverage: bank2 387 rows over windows 0..4, bank3 551 over 0..5, farm d3 20, farm d5 20
                every bank tier has Hidden and Fully Specified rows; every window label appears; no per-window balance
                a failed gate raises GateError; nothing is scored partially
        picks:  the 13 arms, plus three added by the scorer
                baseline = row["baseline"]; rival = 1 - baseline (the other fixed strategy); oracle = argmax reward
                value of an arm on a row = reward[pick]
        reports: per partition cell, per arm (see ``PARTITIONS``): no bootstrap
        primary: Banking: Hidden success rate per tier = sum of value / rows (ratio of sums over windows),
                 estimand = mean of the bank2 and bank3 tier rates.
                 Farm: mean raw relative score on d5 (d3 secondary).
        contrasts: a minus b, on the same draws for every arm and contrast (paired)
                 Banking: per tier resample whole windows with replacement, ratio of sums, mean of tiers.
                          Hidden is primary; Fully Specified is a separate delta.
                 Farm:    resample tasks with replacement, mean of the per-task difference.
                 10_000 draws, numpy default_rng(0), percentile 95 interval.

Draw order (so a reader can reproduce): Banking: rng = default_rng(0); bank2 window indices
integers(0, 5, (B, 5)) first, then bank3 integers(0, 6, (B, 6)). Farm: a fresh default_rng(0) for each of
d5 and d3, integers(0, 20, (B, 20)). Windows are sorted by label, tasks by id.

Row fields (and no others; extra fields, such as a gold label or an oracle score, are refused because they
would let a prediction use privileged input):
    both:  id, stream, t, reward, baseline, group, category, form, pred, distinct
    farm also: success [bool, bool], profit [number, number]
Success of an arm on a Banking row is reward[pick]; it is binary when the reward pair is binary. ``k`` counts
rows with reward[pick] == 1. On Farm ``k`` is the official success count, success[pick].

Per cell and arm: n, k, mean_reward, mean_profit (Farm, else null), selected_higher (of n_unequal rows with
unequal rewards), flips (distinct rows where the arm's pick differs from native's), fixes (flip, native's reward
below the arm's), breaks (flip, native's above), neutral (flip, equal rewards). Cell: n_distinct, n_unequal.

Summary schema (``SCHEMA``): see ``compare`` and tests/unit/test_field_score.py. Every value is a JSON type.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

SCHEMA = "field_views_score/1"
ARMS = (
    "native",
    "one_one",
    "four_one",
    "one_four",
    "four_four",
    "exchange",
    "relist",
    "swap",
    "vote",
    "combined",
    "double_gain",
    "rank2",
    "lexical",
)
EXTRA_ARMS = ("baseline", "rival", "oracle")
REPORT_ARMS = ARMS + EXTRA_ARMS
STREAMS = ("bank2", "bank3", "farm")
BANK_STREAMS = ("bank2", "bank3")
WINDOWS = {
    "bank2": tuple(str(i) for i in range(5)),
    "bank3": tuple(str(i) for i in range(6)),
    "farm": ("d3", "d5"),
}
COVERAGE = {"bank2": 387, "bank3": 551, ("farm", "d3"): 20, ("farm", "d5"): 20}
CATEGORIES = {"bank": ("hidden", "fully_specified"), "farm": ("farm",)}
FORMS = {"bank": ("single", "legs", "lines"), "farm": ("plan",)}
COMMON_FIELDS = frozenset(("id", "stream", "t", "reward", "baseline", "group", "category", "form", "pred", "distinct"))
FARM_FIELDS = COMMON_FIELDS | {"success", "profit"}
N_BOOT = 10_000
BOOT_SEED = 0
CI_PERCENT = (2.5, 97.5)
PARTITIONS = ("stream", "category", "form", "window", "category_form", "category_window")
# (a, b) means a minus b.
PRIMARY = {"four_one_minus_one_one": ("four_one", "one_one")}
SECONDARY = {
    "one_four_minus_one_one": ("one_four", "one_one"),
    "four_four_minus_one_one": ("four_four", "one_one"),
    "four_four_minus_four_one": ("four_four", "four_one"),
    "exchange_minus_relist": ("exchange", "relist"),
    "combined_minus_double_gain": ("combined", "double_gain"),
    "combined_minus_four_four": ("combined", "four_four"),
    "combined_minus_vote": ("combined", "vote"),
    "four_one_minus_native": ("four_one", "native"),
    "four_one_minus_swap": ("four_one", "swap"),
    "four_one_minus_baseline": ("four_one", "baseline"),
    "four_one_minus_lexical": ("four_one", "lexical"),
    "rank2_minus_four_one": ("rank2", "four_one"),
}


class GateError(ValueError):
    """A scoring gate failed. The run is broken; fix it and run again."""

    def __init__(self, failures):
        self.failures = list(failures)
        super().__init__("; ".join(self.failures))


def _is_int(value, allowed=None):
    ok = isinstance(value, numbers.Integral) and not isinstance(value, bool)
    return ok and (allowed is None or value in allowed)


def _is_num(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _pair(value, check):
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(check(v) for v in value)


def _unit(v):
    return _is_num(v) and 0 <= v <= 1


def _is_bool(v):
    return isinstance(v, (bool, np.bool_))


def _validate(rows):
    """Return a list of failure strings; empty when the rows pass every gate."""
    if not isinstance(rows, (list, tuple)):
        return ["rows must be a list"]
    fails = []
    seen = set()
    counts = {}
    cover = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            fails.append(f"row {i}: not a dict")
            continue
        rid = row.get("id")
        tag = f"row {i} ({rid!r})"
        if not isinstance(rid, str) or not rid:
            fails.append(f"{tag}: id must be a non-empty string")
        elif rid in seen:
            fails.append(f"{tag}: duplicate id")
        else:
            seen.add(rid)
        stream = row.get("stream")
        if stream not in STREAMS:
            fails.append(f"{tag}: bad stream {stream!r}")
            continue
        is_farm = stream == "farm"
        want = FARM_FIELDS if is_farm else COMMON_FIELDS
        if set(row) != want:
            fails.append(f"{tag}: fields differ; missing {sorted(want - set(row))} extra {sorted(set(row) - want)}")
            continue
        kind = "farm" if is_farm else "bank"
        if not _is_int(row["t"]) or row["t"] < 0:
            fails.append(f"{tag}: t must be a non-negative int")
        reward_ok = _pair(row["reward"], _is_num if is_farm else _unit)
        if not reward_ok:
            fails.append(f"{tag}: reward must be two finite numbers" + ("" if is_farm else " in [0, 1]"))
        if not _is_int(row["baseline"], (0, 1)):
            fails.append(f"{tag}: baseline must be 0 or 1")
        group = row["group"]
        if group not in WINDOWS[stream]:
            fails.append(f"{tag}: bad group {group!r} for {stream}")
        if row["category"] not in CATEGORIES[kind]:
            fails.append(f"{tag}: bad category {row['category']!r}")
        if row["form"] not in FORMS[kind]:
            fails.append(f"{tag}: bad form {row['form']!r}")
        pred = row["pred"]
        if not isinstance(pred, dict) or set(pred) != set(ARMS):
            got = sorted(set(pred)) if isinstance(pred, dict) else pred
            fails.append(f"{tag}: pred must have exactly the arms; got {got}")
        elif not all(_is_int(v, (0, 1)) for v in pred.values()):
            fails.append(f"{tag}: pred values must be 0 or 1")
        if not _is_bool(row["distinct"]):
            fails.append(f"{tag}: distinct must be a bool")
        extras_ok = True
        if is_farm:
            if not _pair(row["success"], _is_bool):
                fails.append(f"{tag}: success must be two bools")
                extras_ok = False
            if not _pair(row["profit"], _is_num):
                fails.append(f"{tag}: profit must be two finite numbers")
                extras_ok = False
        if _is_bool(row["distinct"]) and not row["distinct"] and reward_ok and extras_ok:
            same = row["reward"][0] == row["reward"][1]
            if is_farm:
                same = same and row["success"][0] == row["success"][1]
                same = same and row["profit"][0] == row["profit"][1]
            if not same:
                fails.append(f"{tag}: identical actions (distinct false) need equal outcomes")
        if group in WINDOWS[stream]:
            ckey = (stream, group) if is_farm else stream
            counts[ckey] = counts.get(ckey, 0) + 1
            if not is_farm:
                cover[(stream, group, row["category"])] = cover.get((stream, group, row["category"]), 0) + 1
    for key, want_n in COVERAGE.items():
        if counts.get(key, 0) != want_n:
            fails.append(f"coverage {key}: {counts.get(key, 0)} rows, want {want_n}")
    for stream in BANK_STREAMS:
        for window in WINDOWS[stream]:
            if not any(cover.get((stream, window, c), 0) for c in CATEGORIES["bank"]):
                fails.append(f"coverage: {stream} window {window} has no rows")
        for category in CATEGORIES["bank"]:
            if not any(cover.get((stream, w, category), 0) for w in WINDOWS[stream]):
                fails.append(f"coverage: {stream} has no {category} rows")
    return fails


class _Table:
    """Rows as arrays, in a fixed order (stream, group, id), so results do not depend on input order."""

    def __init__(self, rows):
        rows = sorted(rows, key=lambda r: (r["stream"], r["group"], r["id"]))
        self.rows = rows
        self.n = len(rows)
        self.stream = np.array([r["stream"] for r in rows])
        self.group = np.array([r["group"] for r in rows])
        self.category = np.array([r["category"] for r in rows])
        self.form = np.array([r["form"] for r in rows])
        self.reward = np.array([[float(x) for x in r["reward"]] for r in rows])
        self.distinct = np.array([bool(r["distinct"]) for r in rows])
        farm = self.stream == "farm"
        self.success = np.array(
            [[bool(x) for x in r["success"]] if r["stream"] == "farm" else [False, False] for r in rows]
        )
        self.profit = np.array([[float(x) for x in r["profit"]] if r["stream"] == "farm" else [0.0, 0.0] for r in rows])
        self.farm = farm
        ar = np.arange(self.n)
        self.pick = {arm: np.array([int(r["pred"][arm]) for r in rows]) for arm in ARMS}
        self.pick["baseline"] = np.array([int(r["baseline"]) for r in rows])
        self.pick["rival"] = 1 - self.pick["baseline"]
        self.pick["oracle"] = np.argmax(self.reward, axis=1)
        self.value = {a: self.reward[ar, p] for a, p in self.pick.items()}
        self.unequal = self.reward[:, 0] != self.reward[:, 1]


def _stats(t, mask):
    """Counts and means for every report arm on the rows selected by ``mask``. No bootstrap."""
    idx = np.flatnonzero(mask)
    n = int(idx.size)
    farm = bool(n) and bool(t.farm[idx].all())
    unequal = t.unequal[idx]
    out = {
        "n": n,
        "n_distinct": int(t.distinct[idx].sum()),
        "n_unequal": int(unequal.sum()),
        "k_kind": "official_success" if farm else "binary_reward",
        "arms": {},
    }
    native = t.pick["native"][idx]
    nat_val = t.value["native"][idx]
    for arm in REPORT_ARMS:
        pick = t.pick[arm][idx]
        val = t.value[arm][idx]
        other = t.reward[idx, 1 - pick]
        flip = t.distinct[idx] & (pick != native)
        k = t.success[idx, pick].sum() if farm else (val == 1.0).sum()
        out["arms"][arm] = {
            "k": int(k),
            "mean_reward": float(val.mean()) if n else None,
            "mean_profit": float(t.profit[idx, pick].mean()) if farm and n else None,
            "selected_higher": int((unequal & (val > other)).sum()),
            "flips": int(flip.sum()),
            "fixes": int((flip & (val > nat_val)).sum()),
            "breaks": int((flip & (val < nat_val)).sum()),
            "neutral": int((flip & (val == nat_val)).sum()),
        }
    return out


def _partitions(t):
    keys = {
        "stream": lambda s, g, c, f: s,
        "category": lambda s, g, c, f: f"{s}|{c}",
        "form": lambda s, g, c, f: f"{s}|{f}",
        "window": lambda s, g, c, f: f"{s}|{g}",
        "category_form": lambda s, g, c, f: f"{s}|{c}|{f}",
        "category_window": lambda s, g, c, f: f"{s}|{c}|{g}",
    }
    out = {}
    for name in PARTITIONS:
        labels = np.array([keys[name](s, g, c, f) for s, g, c, f in zip(t.stream, t.group, t.category, t.form)])
        out[name] = {str(lab): _stats(t, labels == lab) for lab in sorted(set(labels))}
    return out


def _interval(draws):
    lo, hi = np.percentile(draws, CI_PERCENT)
    return [float(lo), float(hi)]


def _bank_setup(t, category):
    """Per tier: window sums of every arm's value and of n, for rows of one category."""
    tiers = {}
    for stream in BANK_STREAMS:
        wins = WINDOWS[stream]
        n = np.zeros(len(wins))
        sums = {a: np.zeros(len(wins)) for a in REPORT_ARMS}
        for j, w in enumerate(wins):
            m = (t.stream == stream) & (t.group == w) & (t.category == category)
            n[j] = m.sum()
            for a in REPORT_ARMS:
                sums[a][j] = t.value[a][m].sum()
        tiers[stream] = (n, sums)
    return tiers


def _bank_draws():
    rng = np.random.default_rng(BOOT_SEED)
    return {s: rng.integers(0, len(WINDOWS[s]), size=(N_BOOT, len(WINDOWS[s]))) for s in BANK_STREAMS}


def _tier_rate(num, n, idx=None):
    """Ratio of sums, whole-window units; ``idx`` (draws x windows) resamples windows."""
    if idx is None:
        return float(num.sum() / n.sum()) if n.sum() else None
    with np.errstate(invalid="ignore", divide="ignore"):
        return num[idx].sum(axis=1) / n[idx].sum(axis=1)


def _bank_estimand(tiers, draws, num_of):
    """Equal-tier mean of ratios of sums: point value, tier values, and interval of the draws."""
    rates = {s: _tier_rate(num_of(sums), n) for s, (n, sums) in tiers.items()}
    boot = [_tier_rate(num_of(sums), n, draws[s]) for s, (n, sums) in tiers.items()]
    est = None if any(v is None for v in rates.values()) else float(np.mean(list(rates.values())))
    mean = np.mean(boot, axis=0)
    ok = np.isfinite(mean)  # a resample with a tier of zero rows has no defined estimand
    return {
        "estimate": est,
        "tiers": rates,
        "ci95": _interval(mean[ok]) if ok.any() else None,
        "draws_used": int(ok.sum()),
    }


def _counts(a, b):
    return {
        "n": int(a.size),
        "better": int((a > b).sum()),
        "worse": int((a < b).sum()),
        "tie": int((a == b).sum()),
    }


def _bank_report(t, draws):
    out = {}
    for category in CATEGORIES["bank"]:
        tiers = _bank_setup(t, category)
        mask = {s: (t.stream == s) & (t.category == category) for s in BANK_STREAMS}
        block = {"arms": {}, "contrasts": {}}
        for arm in REPORT_ARMS:
            block["arms"][arm] = _bank_estimand(tiers, draws, lambda sums, arm=arm: sums[arm])
        for name, (a, b) in {**PRIMARY, **SECONDARY}.items():
            res = _bank_estimand(tiers, draws, lambda sums, a=a, b=b: sums[a] - sums[b])
            res["primary"] = name in PRIMARY and category == "hidden"
            res["a"], res["b"] = a, b
            res["tasks"] = {s: _counts(t.value[a][mask[s]], t.value[b][mask[s]]) for s in BANK_STREAMS}
            both_a = np.concatenate([t.value[a][mask[s]] for s in BANK_STREAMS])
            both_b = np.concatenate([t.value[b][mask[s]] for s in BANK_STREAMS])
            res["tasks"]["all"] = _counts(both_a, both_b)
            block["contrasts"][name] = res
        out[category] = block
    return out


def _farm_report(t):
    out = {}
    for group in ("d5", "d3"):
        mask = (t.stream == "farm") & (t.group == group)
        idx = np.flatnonzero(mask)
        rng = np.random.default_rng(BOOT_SEED)
        draws = rng.integers(0, idx.size, size=(N_BOOT, idx.size))
        block = {"n": int(idx.size), "arms": {}, "contrasts": {}}
        for arm in REPORT_ARMS:
            v = t.value[arm][idx]
            block["arms"][arm] = {"mean_reward": float(v.mean()), "ci95": _interval(v[draws].mean(axis=1))}
        for name, (a, b) in {**PRIMARY, **SECONDARY}.items():
            va, vb = t.value[a][idx], t.value[b][idx]
            d = va - vb
            pa, pb = t.pick[a][idx], t.pick[b][idx]
            ar = np.arange(idx.size)
            res = {
                "primary": name in PRIMARY and group == "d5",
                "a": a,
                "b": b,
                "estimate": float(d.mean()),
                "ci95": _interval(d[draws].mean(axis=1)),
                "tasks": _counts(va, vb),
                "profit_delta": float((t.profit[idx][ar, pa] - t.profit[idx][ar, pb]).mean()),
                "success_k": {
                    "a": int(t.success[idx][ar, pa].sum()),
                    "b": int(t.success[idx][ar, pb].sum()),
                },
            }
            block["contrasts"][name] = res
        out[group] = block
    return out


def compare(rows):
    """Gate the rows, then score them. Returns a JSON-serializable dict; raises GateError on a failed gate."""
    fails = _validate(rows)
    if fails:
        raise GateError(fails)
    t = _Table(rows)
    return {
        "schema": SCHEMA,
        "coverage": {
            "bank2": int((t.stream == "bank2").sum()),
            "bank3": int((t.stream == "bank3").sum()),
            "farm_d3": int(((t.stream == "farm") & (t.group == "d3")).sum()),
            "farm_d5": int(((t.stream == "farm") & (t.group == "d5")).sum()),
        },
        "arms": list(REPORT_ARMS),
        "added_arms": {
            "baseline": "the row's baseline index (cumulative rules or plot-day planner)",
            "rival": "1 - baseline: the other fixed strategy",
            "oracle": "the candidate with the higher reward (index 0 on a tie)",
        },
        "bootstrap": {
            "method": "paired percentile; Banking: whole windows per tier, ratio of sums, equal tiers; Farm: tasks",
            "resamples": N_BOOT,
            "seed": BOOT_SEED,
            "ci_percent": list(CI_PERCENT),
        },
        "primary_contrasts": list(PRIMARY),
        "partitions": _partitions(t),
        "banking": _bank_report(t, _bank_draws()),
        "farm": _farm_report(t),
    }
