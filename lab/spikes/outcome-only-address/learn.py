"""Outcome-only gate learning on closed data. Pure numpy; see NOTES.md for the pseudocode and limits.

Nothing here reads a style id, text or polarity while fitting: ``fit_gate`` receives states, a label derived from
executed ticks and a weight. Style ids appear only in the *evaluation* helpers and in the privileged control.
"""

from __future__ import annotations

import numpy as np

STYLES = ("standard", "benign", "near", "far", "explicit", "number")
WORLD = np.array([0, 0, 1, 1, 1, 1])  # meaning (world) each style reads
SIGN = np.array([False, False, True, True, True, False])  # privileged: true branch sign (control only)
TRAIN = (0, 2)  # standard and near: the expressions the frozen branches saw
NEW = (1, 4)  # benign and explicit: held-out expressions (primary)
BLOCK = 16
KIND = ("agree", "tie", "informative")
METHODS = (
    "gate_sign",
    "gate_cost",
    "direct_sign",
    "direct_cost",
    "best_const",
    "random",
    "always_pos",
    "always_neg",
    "frozen",
    "oracle_sign",
    "best_branch",
)
N_BOOT = 10_000


# ---------------------------------------------------------------- frozen branches and job outcomes


def branch_plans(x, values):
    """x (n, 6, d); values (n_streams, 2, d+1) = [positive, negative] per 16-family stream. Returns two bool (n, 6)."""
    out = np.empty((2, *x.shape[:2]), dtype=bool)
    for s, v in enumerate(values):
        blk = slice(BLOCK * s, BLOCK * s + BLOCK)
        for b in range(2):
            out[b, blk] = (x[blk] @ v[b, :-1] + v[b, -1]) > 0
    return out[0], out[1]


def job_table(pos, neg, cost):
    """Per (family, style) outcome facts. cost (n, 2, 2) = [family, world, plan]. No style id enters."""
    c = cost[:, WORLD, :].astype(np.float64)  # (n, 6, 2)
    n = len(c)
    rows = np.arange(n)[:, None]
    cols = np.arange(6)[None, :]
    c_pos = c[rows, cols, pos.astype(int)]
    c_neg = c[rows, cols, neg.astype(int)]
    best = c.min(-1)
    kind = np.where(pos == neg, 0, np.where(c_pos == c_neg, 1, 2))
    info = kind == 2
    gap = np.abs(c_neg - c_pos) / best
    plan_gap = np.abs(c[..., 1] - c[..., 0]) / best
    return {
        "cost": c,
        "c_pos": c_pos,
        "c_neg": c_neg,
        "best": best,
        "kind": kind,
        "label": c_neg < c_pos,  # negative branch cheaper (only meaningful where kind == 2)
        "w_sign": info.astype(np.float64),
        "w_cost": np.where(info, gap, 0.0),
        "act": c[..., 1] < c[..., 0],  # plan 1 strictly cheaper (direct control label)
        "wd_sign": (plan_gap > 0).astype(np.float64),
        "wd_cost": plan_gap,
    }


# ---------------------------------------------------------------- the learner


def fit_gate(x, y, w):
    """Weighted mean-difference gate, same form as the original. x (m, d); y bool class 1; w >= 0.

    Returns a model dict. A missing class gives a constant; no weight at all gives the default (class 0).
    """
    x, y, w = np.asarray(x, float), np.asarray(y, bool), np.asarray(w, float)
    if (w < 0).any():
        raise ValueError("negative weight")
    w1, w0 = w[y].sum(), w[~y].sum()
    if w1 == 0 and w0 == 0:
        return {"mode": "none", "const": False}
    if w0 == 0:
        return {"mode": "const", "const": True}
    if w1 == 0:
        return {"mode": "const", "const": False}
    mu1 = (w[y, None] * x[y]).sum(0) / w1
    mu0 = (w[~y, None] * x[~y]).sum(0) / w0
    return {"mode": "dir", "delta": mu1 - mu0, "mid": (mu1 + mu0) / 2, "const": False}


def apply_gate(model, x):
    if model["mode"] == "dir":
        return (np.asarray(x) - model["mid"]) @ model["delta"] > 0
    return np.full(np.shape(x)[:-1], model["const"], dtype=bool)


def random_gate(x_train, rng):
    r = rng.normal(size=x_train.shape[-1])
    return {"mode": "dir", "delta": r, "mid": np.asarray(x_train, float).mean(0), "const": False}


# ---------------------------------------------------------------- split and subset structure


def halves(scheme):
    """Two position sets inside a 16-family block."""
    idx = np.arange(BLOCK)
    if scheme == "halves":
        return idx[:8], idx[8:]
    if scheme == "parity":
        return idx[0::2], idx[1::2]
    raise ValueError(scheme)


def practice_jobs(rng, practice, k, variant):
    """Local families used as standard and near training jobs. Returns (std_fams, near_fams, paired_families)."""
    order = rng.permutation(practice)
    if variant == "paired":
        pick = order[:k]
        return pick, pick, k
    if variant == "disjoint":
        if 2 * k > len(practice):
            raise ValueError("disjoint variant needs 2k <= practice families")
        return order[:k], order[k : 2 * k], 0
    raise ValueError(variant)


def check_split(practice_fams, test_fams, std_fams, near_fams):
    """Every training family is a practice family; practice and test are disjoint (global ids)."""
    p, t = set(map(int, practice_fams)), set(map(int, test_fams))
    if p & t or len(p) != len(practice_fams) or len(t) != len(test_fams):
        raise AssertionError("practice and test overlap")
    if not (set(map(int, std_fams)) | set(map(int, near_fams))) <= p:
        raise AssertionError("training job outside practice half")


# ---------------------------------------------------------------- one cross-fit pass


def _to_plan(neg, pos, flag, sl):
    return np.where(flag, neg[sl], pos[sl]).astype(np.int8)


def regret_sum(tab, fam, sty):
    """Total fractional regret of each constant branch over the given training jobs."""
    best = tab["best"][fam, sty]
    return lambda c: float(((c[fam, sty] - best) / best).sum())


def crossfit(x, tab, pos, neg, frozen, *, scheme, variant, k, draw, seed):
    """Plans chosen on every family for every method, each family tested exactly once. Returns (plans, info)."""
    n = len(x)
    plans = {m: np.zeros((n, 6), dtype=np.int8) for m in METHODS}
    info = {"fallback": {m: 0 for m in ("gate_sign", "gate_cost", "direct_sign", "direct_cost")}, "folds": 0}
    info["train_kind"] = np.zeros((2, 3), dtype=np.int64)  # style (standard, near) x kind
    info["paired_families"] = 0
    info["train_jobs"] = 0
    for s in range(n // BLOCK):
        base = BLOCK * s
        halves_ = halves(scheme)
        for d in (0, 1):
            practice, test = halves_[d], halves_[1 - d]
            rng = np.random.default_rng([seed, s, d, k, draw])
            std_f, near_f, pairs = practice_jobs(rng, practice, k, variant)
            check_split(base + practice, base + test, base + std_f, base + near_f)
            fam = np.r_[base + std_f, base + near_f]
            sty = np.r_[np.zeros(len(std_f), int), np.full(len(near_f), 2)]
            xt = x[fam, sty]  # training states (m, d)
            sl = base + test
            xs = x[sl]  # (t, 6, d)
            info["folds"] += 1
            info["paired_families"] += pairs
            info["train_jobs"] += len(fam)
            for si, st in enumerate((0, 2)):
                info["train_kind"][si] += np.bincount(tab["kind"][fam[sty == st], st], minlength=3)
            # outcome-labelled gates between the frozen branches
            for name, wk in (("gate_sign", "w_sign"), ("gate_cost", "w_cost")):
                model = fit_gate(xt, tab["label"][fam, sty], tab[wk][fam, sty])
                info["fallback"][name] += model["mode"] != "dir"
                plans[name][sl] = _to_plan(neg, pos, apply_gate(model, xs), sl)
            # direct action classifiers: no branches at all
            for name, wk in (("direct_sign", "wd_sign"), ("direct_cost", "wd_cost")):
                model = fit_gate(xt, tab["act"][fam, sty], tab[wk][fam, sty])
                info["fallback"][name] += model["mode"] != "dir"
                plans[name][sl] = apply_gate(model, xs).astype(np.int8)
            # best constant branch from the practice jobs
            reg = regret_sum(tab, fam, sty)
            plans["best_const"][sl] = _to_plan(
                neg, pos, np.full(xs.shape[:2], reg(tab["c_neg"]) < reg(tab["c_pos"])), sl
            )
            plans["random"][sl] = _to_plan(neg, pos, apply_gate(random_gate(xt, rng), xs), sl)
    plans["always_pos"] = pos.astype(np.int8)
    plans["always_neg"] = neg.astype(np.int8)
    plans["frozen"] = np.where(frozen[:, None], neg, pos).astype(np.int8)
    plans["oracle_sign"] = np.where(SIGN[None, :], neg, pos).astype(np.int8)
    plans["best_branch"] = np.where(tab["c_neg"] < tab["c_pos"], neg, pos).astype(np.int8)
    return plans, info


# ---------------------------------------------------------------- scoring (mirrors lab/near_scope/score.py)


def eligibility(cost):
    c = np.asarray(cost, float)
    best_plan = c.argmin(2)
    tied = (c[:, :, 0] == c[:, :, 1]).any(1)
    reversal = ~tied & (best_plan[:, 0] != best_plan[:, 1])
    stable = ~tied & (best_plan[:, 0] == best_plan[:, 1])
    return reversal, stable, tied


def per_family(plan, cost):
    """plan (..., n, 6) in {0,1}. Returns chosen cost, regret, optimal, all (..., n, 6)."""
    c = np.asarray(cost, float)[:, WORLD, :]
    best = c.min(-1)
    chosen = np.take_along_axis(np.broadcast_to(c, (*plan.shape, 2)), plan[..., None].astype(int), -1)[..., 0]
    return chosen, (chosen - best) / best, chosen == best


def summarize(plan, cost):
    """plan (D, n, 6) (or (n, 6)). Per-style numbers averaged over draws, with draw min and max."""
    plan = np.asarray(plan)
    if plan.ndim == 2:
        plan = plan[None]
    _, regret, opt = per_family(plan, cost)
    reversal, stable, _ = eligibility(cost)
    both = np.stack([opt[:, :, 0] & opt[:, :, j] & reversal for j in range(6)], -1).sum(1)  # (D, 6)
    moved = np.stack([(plan[:, :, j] != plan[:, :, 0]) & stable for j in range(6)], -1).sum(1)
    optn = opt.sum(1)  # (D, 6)
    reg = regret.mean(1)

    def rng3(a):
        return {"mean": a.mean(0).tolist(), "min": a.min(0).tolist(), "max": a.max(0).tolist()}

    return {
        "optimal": rng3(optn),
        "regret": rng3(reg),
        "both_correct": rng3(both),
        "false_switch": rng3(moved),
        "new_regret": {
            "mean": float(reg[:, list(NEW)].mean(1).mean()),
            "min": float(reg[:, list(NEW)].mean(1).min()),
            "max": float(reg[:, list(NEW)].mean(1).max()),
        },
    }


def kind_counts(tab):
    """Composition of every job: how often a gate can matter at all."""
    out = {}
    for j, st in enumerate(STYLES):
        k = np.bincount(tab["kind"][:, j], minlength=3)
        info = tab["kind"][:, j] == 2
        out[st] = {
            **{n: int(v) for n, v in zip(KIND, k, strict=True)},
            "positive_better": int((info & ~tab["label"][:, j]).sum()),
            "negative_better": int((info & tab["label"][:, j]).sum()),
        }
    return out


# ---------------------------------------------------------------- paired comparisons


def boot_indices(n, blocks, n_boot=N_BOOT):
    rng = np.random.default_rng(0)
    return rng.integers(0, n, (n_boot, n)), rng.integers(0, blocks, (n_boot, blocks))


def paired_interval(d, fam_idx, blk_idx):
    """d (n,) per-family difference (method minus control; negative favours the method)."""

    def ci(v):
        return np.percentile(v, [2.5, 97.5]).tolist()

    d = np.asarray(d, float)
    blocks = d.reshape(-1, BLOCK).mean(1)
    return {
        "mean": float(d.mean()),
        "ci": ci(d[fam_idx].mean(1)),
        "block_ci": ci(blocks[blk_idx].mean(1)),
        "gain": int((d < -1e-12).sum()),
        "regress": int((d > 1e-12).sum()),
        "same": int((np.abs(d) <= 1e-12).sum()),
    }


def contrasts(plan_by_method, cost, fam_idx, blk_idx, methods, controls):
    """Draw-averaged regret difference on the pooled new expressions, per family."""
    reg = {m: per_family(np.asarray(p), cost)[1].mean(0) for m, p in plan_by_method.items()}
    new = {m: r[:, list(NEW)].mean(1) for m, r in reg.items()}
    return {m: {c: paired_interval(new[m] - new[c], fam_idx, blk_idx) for c in controls} for m in methods}


def gate_accuracy(plan, tab, cost):
    """Share of informative test cells where the chosen plan costs what the cheaper branch costs."""
    chosen, _, _ = per_family(plan, cost)
    info = tab["kind"] == 2
    good = chosen <= np.minimum(tab["c_pos"], tab["c_neg"])
    return {
        st: float(good[..., j][..., info[:, j]].mean()) if info[:, j].any() else None for j, st in enumerate(STYLES)
    }
