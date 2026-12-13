"""Pure CPU analysis of the one-slot revision experiments (see PROTOCOL.md).

``summarize(rows)`` takes rows already joined to the held plan-profit tables after the selections were frozen and
returns a JSON-safe dict (finite numbers only). Nothing here reads a model, a simulator or a sibling module.

Row (all keys required, no others)::

    {"seed": int, "picks": {selector: 0|1|2, ...}  # at least js, margin, review, placebo
     "choices": [3 bits], "revised": [3 bits],      # 0 plant, 1 skip; first-pass and evidence-revised choices
     "current": [8 ints], "future": [8 ints],       # plan profit indexed 4*b0+2*b1+b2 (binary string 000..111)
     "next_raw": [3 bits], "next_corrected": [3 bits]}  # future-season choices from raw / corrected inputs

Rows must be strictly ascending in seed (the bootstrap resamples in that order). Every row has the same selector names.

Meaning, per selector slot ``s``:

* localization: flip ``choices[s]`` alone in the original episode; ``gain = current[flipped] - current[choices]``.
  Positive = gain > 0. Best positive = gain > 0 and gain equals the maximum over the three slots (ties count).
  Harm = gain < 0. Neutral = gain == 0.
* immediate: replace only ``choices[s]`` by ``revised[s]`` (the evidence-revised choice). If equal it is unchanged.
* future: replace only ``next_raw[s]`` by ``next_corrected[s]``; profit is ``future[...]`` and the delta is against the
  no-write policy ``future[next_raw]``. The future table is only ever indexed by the two next-choice vectors, so
  nothing from the current season can influence it.

Diagnostics (names reserved, cannot be selectors): ``best_flip`` (oracle on the current table, first maximum gain slot,
used for both seasons), ``first`` (slot 0), ``last`` (slot 2), ``uniform`` (exact expectation over the three slots,
counts are floats), ``all_write`` (every slot), ``future_best`` (oracle on the future table, first maximum; uses test
reward, not a policy; no localization), ``no_write``.
"""

from __future__ import annotations

import json
from fractions import Fraction
from typing import Any

from platokey.stats import paired_diff

N_SLOTS = 3
N_PLANS = 8
N_BOOT = 10_000
BOOT_SEED = 0
REQUIRED_SELECTORS = ("js", "margin", "review", "placebo")
DIAGNOSTICS = ("best_flip", "first", "last", "uniform", "all_write", "future_best", "no_write")
ROW_KEYS = {"seed", "picks", "choices", "revised", "current", "future", "next_raw", "next_corrected"}
ONE = Fraction(1)
THIRD = Fraction(1, 3)


def plan_index(bits: list[int] | tuple[int, ...]) -> int:
    """Binary string b0 b1 b2 -> 4*b0 + 2*b1 + b2 (000 first, 111 last)."""
    return 4 * bits[0] + 2 * bits[1] + bits[2]


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _bits(row_name: str, key: str, v: Any) -> tuple[int, ...]:
    if not isinstance(v, (list, tuple)) or len(v) != N_SLOTS or any(not _is_int(b) or b not in (0, 1) for b in v):
        raise ValueError(f"{row_name}: {key} must be {N_SLOTS} ints in {{0, 1}}, got {v!r}")
    return tuple(v)


def _table(row_name: str, key: str, v: Any) -> tuple[int, ...]:
    if not isinstance(v, (list, tuple)) or len(v) != N_PLANS or any(not _is_int(x) for x in v):
        raise ValueError(f"{row_name}: {key} must be {N_PLANS} ints, got {v!r}")
    return tuple(v)


def _validate(rows: Any) -> tuple[list[dict[str, Any]], list[str]]:
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rows must be a non-empty list")
    clean: list[dict[str, Any]] = []
    names: list[str] | None = None
    last_seed: int | None = None
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"row {i}: not a dict")  # noqa: TRY004
        if set(r) != ROW_KEYS:
            raise ValueError(
                f"row {i}: keys differ, missing {sorted(ROW_KEYS - set(r))} extra {sorted(set(r) - ROW_KEYS)}"
            )
        name = f"row {i}"
        if not _is_int(r["seed"]):
            raise ValueError(f"{name}: seed must be int")
        if last_seed is not None and r["seed"] <= last_seed:
            raise ValueError(f"{name}: seeds must be strictly ascending, got {r['seed']} after {last_seed}")
        last_seed = r["seed"]
        picks = r["picks"]
        if not isinstance(picks, dict):
            raise ValueError(f"{name}: picks must be a dict")  # noqa: TRY004
        for k, v in picks.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"{name}: selector names must be non-empty strings")
            if not _is_int(v) or not 0 <= v < N_SLOTS:
                raise ValueError(f"{name}: pick {k!r} must be an int in 0..{N_SLOTS - 1}, got {v!r}")
            if k in DIAGNOSTICS:
                raise ValueError(f"{name}: selector name {k!r} is reserved for a diagnostic")
        missing = [k for k in REQUIRED_SELECTORS if k not in picks]
        if missing:
            raise ValueError(f"{name}: picks missing {missing}")
        keys = sorted(picks)
        if names is None:
            names = keys
        elif keys != names:
            raise ValueError(f"{name}: selector names {keys} differ from first row {names}")
        clean.append(
            {
                "seed": r["seed"],
                "picks": dict(picks),
                "choices": _bits(name, "choices", r["choices"]),
                "revised": _bits(name, "revised", r["revised"]),
                "current": _table(name, "current", r["current"]),
                "future": _table(name, "future", r["future"]),
                "next_raw": _bits(name, "next_raw", r["next_raw"]),
                "next_corrected": _bits(name, "next_corrected", r["next_corrected"]),
            }
        )
    assert names is not None
    return clean, names


def _with(bits: tuple[int, ...], slot: int, value: int) -> tuple[int, ...]:
    return bits[:slot] + (value,) + bits[slot + 1 :]


def _row_facts(r: dict[str, Any]) -> dict[str, Any]:
    """Per-slot facts for one row. Future facts use only future/next_raw/next_corrected."""
    cur, ch, rev = r["current"], r["choices"], r["revised"]
    base = cur[plan_index(ch)]
    flip_gain = [cur[plan_index(_with(ch, s, 1 - ch[s]))] - base for s in range(N_SLOTS)]
    top = max(flip_gain)
    imm_profit = [cur[plan_index(_with(ch, s, rev[s]))] for s in range(N_SLOTS)]
    fut, nr, nc = r["future"], r["next_raw"], r["next_corrected"]
    fut_base = fut[plan_index(nr)]
    fut_profit = [fut[plan_index(_with(nr, s, nc[s]))] for s in range(N_SLOTS)]
    return {
        "positive": [g > 0 for g in flip_gain],
        "best": [g > 0 and g == top for g in flip_gain],
        "harm": [g < 0 for g in flip_gain],
        "neutral": [g == 0 for g in flip_gain],
        "flip_gain": flip_gain,
        "any_positive": top > 0,
        "imm_base": base,
        "imm_profit": imm_profit,
        "imm_changed": [rev[s] != ch[s] for s in range(N_SLOTS)],
        "imm_all": (cur[plan_index(rev)], rev != ch),
        "fut_base": fut_base,
        "fut_profit": fut_profit,
        "fut_changed": [nc[s] != nr[s] for s in range(N_SLOTS)],
        "fut_all": (fut[plan_index(nc)], nc != nr),
    }


def _first_max(xs: list[int]) -> int:
    return xs.index(max(xs))


def _weights(slot: int | None) -> list[Fraction]:
    if slot is None:
        return [THIRD] * N_SLOTS
    return [ONE if s == slot else Fraction(0) for s in range(N_SLOTS)]


def _num(x: Fraction, exact: bool) -> int | float:
    """Counts of deterministic selectors stay ints; expectations (uniform) are floats."""
    return int(x) if exact else float(x)


def _loc_block(facts: list[dict[str, Any]], w: list[list[Fraction]], exact: bool) -> dict[str, Any]:
    n = len(facts)

    def total(key: str) -> Fraction:
        return sum((wi[s] for f, wi in zip(facts, w, strict=True) for s in range(N_SLOTS) if f[key][s]), Fraction(0))

    k, best, harm, neutral = total("positive"), total("best"), total("harm"), total("neutral")
    return {
        "n": n,
        "positive_k": _num(k, exact),
        "best_positive_k": _num(best, exact),
        "harm_k": _num(harm, exact),
        "neutral_k": _num(neutral, exact),
        "positive_rate": float(k / n),
        "best_positive_rate": float(best / n),
    }


def _outcome_block(rows: list[tuple[list[tuple[int, bool]], list[Fraction], int]], exact: bool) -> dict[str, Any]:
    """rows: per farm ([(profit, changed)] by option, weight per option, no-write profit)."""
    n = len(rows)
    changed = gains = harms = zero = unchanged = Fraction(0)
    profit = delta = Fraction(0)
    for opts, wt, base in rows:
        for (p, ch), wi in zip(opts, wt, strict=True):
            if not wi:
                continue
            profit += wi * p
            delta += wi * (p - base)
            if not ch:
                unchanged += wi
            else:
                changed += wi
                if p > base:
                    gains += wi
                elif p < base:
                    harms += wi
                else:
                    zero += wi
    return {
        "n": n,
        "changed": _num(changed, exact),
        "gains": _num(gains, exact),
        "harms": _num(harms, exact),
        "zero_changed": _num(zero, exact),
        "unchanged": _num(unchanged, exact),
        "mean_profit": float(profit / n),
        "mean_delta": float(delta / n),
        "total_delta": _num(delta, exact),
    }


def _slot_options(f: dict[str, Any], kind: str) -> list[tuple[int, bool]]:
    return list(zip(f[f"{kind}_profit"], f[f"{kind}_changed"], strict=True))


def _slot_block(facts: list[dict[str, Any]], slots: list[int | None], kind: str, exact: bool) -> dict[str, Any]:
    packed = [(_slot_options(f, kind), _weights(s), f[f"{kind}_base"]) for f, s in zip(facts, slots, strict=True)]
    return _outcome_block(packed, exact)


def _selector(facts: list[dict[str, Any]], slots: list[int | None], exact: bool) -> dict[str, Any]:
    w = [_weights(s) for s in slots]
    return {
        "localization": _loc_block(facts, w, exact),
        "immediate": _slot_block(facts, slots, "imm", exact),
        "future": _slot_block(facts, slots, "fut", exact),
    }


def _all_write(facts: list[dict[str, Any]]) -> dict[str, Any]:
    one = [ONE]
    return {
        "localization": None,
        "immediate": _outcome_block([([f["imm_all"]], one, f["imm_base"]) for f in facts], True),
        "future": _outcome_block([([f["fut_all"]], one, f["fut_base"]) for f in facts], True),
    }


def _no_write(facts: list[dict[str, Any]]) -> dict[str, Any]:
    one = [ONE]
    return {
        "localization": None,
        "immediate": _outcome_block([([(f["imm_base"], False)], one, f["imm_base"]) for f in facts], True),
        "future": _outcome_block([([(f["fut_base"], False)], one, f["fut_base"]) for f in facts], True),
    }


def _future_best(facts: list[dict[str, Any]]) -> dict[str, Any]:
    slots = [_first_max(f["fut_profit"]) for f in facts]
    return {
        "localization": None,
        "immediate": None,
        "future": _slot_block(facts, list(slots), "fut", True),
    }


def _per_farm_flag(facts: list[dict[str, Any]], slots: list[int]) -> list[float]:
    return [1.0 if f["positive"][s] else 0.0 for f, s in zip(facts, slots, strict=True)]


def _per_farm_future(facts: list[dict[str, Any]], slots: list[int]) -> list[float]:
    return [float(f["fut_profit"][s]) for f, s in zip(facts, slots, strict=True)]


def _compare(a: list[float], b: list[float], family: str, role: str, a_name: str, b_name: str) -> dict[str, Any]:
    res = paired_diff(a, b, n_boot=N_BOOT, seed=BOOT_SEED)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    if res["above_zero"]:
        verdict = "supports"
    elif res["below_zero"]:
        verdict = "contradicts"
    else:
        verdict = "cannot_tell"
    return {
        "family": family,
        "role": role,
        "a": a_name,
        "b": b_name,
        "mean_diff": res["mean"],
        "lo": res["lo"],
        "hi": res["hi"],
        "n": res["n"],
        "n_a_greater": sum(d > 0 for d in diffs),
        "n_b_greater": sum(d < 0 for d in diffs),
        "n_equal": sum(d == 0 for d in diffs),
        "verdict": verdict,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize joined rows. Raises ValueError on malformed input. Output is strict JSON (finite numbers only)."""
    clean, names = _validate(rows)
    facts = [_row_facts(r) for r in clean]
    n = len(clean)

    selectors = {nm: _selector(facts, [r["picks"][nm] for r in clean], True) for nm in names}
    best_slots = [_first_max(f["flip_gain"]) for f in facts]
    diagnostics = {
        "best_flip": _selector(facts, list(best_slots), True),
        "first": _selector(facts, [0] * n, True),
        "last": _selector(facts, [N_SLOTS - 1] * n, True),
        "uniform": _selector(facts, [None] * n, False),
        "all_write": _all_write(facts),
        "future_best": _future_best(facts),
        "no_write": _no_write(facts),
    }
    diagnostics["best_flip"]["localization"]["any_positive_k"] = sum(f["any_positive"] for f in facts)
    diagnostics["best_flip"]["localization"]["tie_k"] = sum(sum(f["best"]) > 1 for f in facts)

    flag = {nm: _per_farm_flag(facts, [r["picks"][nm] for r in clean]) for nm in names}
    cash = {nm: _per_farm_future(facts, [r["picks"][nm] for r in clean]) for nm in names}
    no_write_cash = [float(f["fut_base"]) for f in facts]
    loc, tr = "localization_positive_flip", "transfer_cash"
    comparisons = {
        "localization_js_vs_margin": _compare(flag["js"], flag["margin"], loc, "primary", "js", "margin"),
        "localization_js_vs_review": _compare(flag["js"], flag["review"], loc, "secondary", "js", "review"),
        "localization_js_vs_placebo": _compare(flag["js"], flag["placebo"], loc, "secondary", "js", "placebo"),
        "transfer_js_vs_margin": _compare(cash["js"], cash["margin"], tr, "primary", "js", "margin"),
        "transfer_js_vs_no_write": _compare(cash["js"], no_write_cash, tr, "secondary", "js", "no_write"),
    }
    out = {
        "n_farms": n,
        "seeds": [r["seed"] for r in clean],
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "selector_names": names,
        "selectors": selectors,
        "diagnostics": diagnostics,
        "comparisons": comparisons,
    }
    json.dumps(out, allow_nan=False)  # fail closed on NaN / inf
    return out
