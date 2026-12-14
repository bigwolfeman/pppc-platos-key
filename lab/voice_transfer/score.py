"""Local scorer for the persistent-activation-corrections pilot.

``compare(rows)`` joins nothing: each row already holds the sealed truth fields and one ``pred`` dict. It runs the
registered gates first, then returns a JSON-ready report. A failed gate raises :class:`ScoreGateError`; there is no
partial scoring.

Row schema (exactly these keys)::

    id: str                      unique, opaque
    family: int                  0..31 (smoke: 32..35)
    project: int                 0 (A), 1 (B), -1 unrelated
    pair: int                    0 or 1 within a project, -1 unrelated
    kind: str                    'switch' | 'stay' | 'unrelated'
    gold: int                    0 (North) or 1 (East)
    pred: dict[str, int]         exactly ARMS, each 0 or 1

Pseudocode::

    gates(rows)                          -> problems; any problem raises
    pair_ok[arm][f]  = #pairs in family f with switch and stay both correct
    primary          = (protected - native) pair accuracy, bootstrap whole families
    secondary 1      = (protected - shuffled) pair accuracy
    secondary 2      = over A singles with after_a correct: loss(protected) - loss(plain)
    diagnostic       = protected vs swap (swap is scored against the ORIGINAL gold)
    bootstrap        = 10_000 family resamples, rng seed 0, percentile 2.5 / 97.5
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np

ARMS = ("native", "protected", "plain", "shuffled", "note", "history", "after_a", "swap", "disabled")
TRUTH_KEYS = ("id", "family", "project", "pair", "kind", "gold")
KINDS = ("switch", "stay", "unrelated")
PRIMARY_FAMILIES = tuple(range(32))
SMOKE_FAMILIES = tuple(range(32, 36))
N_BOOT = 10_000
SEED = 0
ALPHA = 0.05
MAX_PROBLEMS = 25


class ScoreGateError(ValueError):
    """Raised when rows fail a registered gate. ``problems`` lists every failure found (capped)."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems[:MAX_PROBLEMS]))


def _is_int(x: Any) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def _schema_problems(rows: Any) -> list[str]:
    if not isinstance(rows, (list, tuple)) or not rows:
        return ["rows must be a non-empty list"]
    out: list[str] = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            out.append(f"row {i}: not a dict")
            continue
        keys = set(r)
        want = set(TRUTH_KEYS) | {"pred"}
        if keys != want:
            out.append(f"row {i}: keys differ (missing {sorted(want - keys)}, extra {sorted(keys - want)})")
            continue
        if not isinstance(r["id"], str) or not r["id"]:
            out.append(f"row {i}: id must be a non-empty str")
        for k in ("family", "project", "pair", "gold"):
            if not _is_int(r[k]):
                out.append(f"row {i}: {k} must be an int")
        if r["kind"] not in KINDS:
            out.append(f"row {i}: bad kind {r['kind']!r}")
        if _is_int(r["gold"]) and r["gold"] not in (0, 1):
            out.append(f"row {i}: gold must be 0 or 1")
        if _is_int(r["project"]) and r["project"] not in (-1, 0, 1):
            out.append(f"row {i}: project must be -1, 0 or 1")
        if _is_int(r["pair"]) and r["pair"] not in (-1, 0, 1):
            out.append(f"row {i}: pair must be -1, 0 or 1")
        pred = r["pred"]
        if not isinstance(pred, dict) or set(pred) != set(ARMS):
            got = sorted(pred) if isinstance(pred, dict) else type(pred).__name__
            out.append(f"row {i}: pred keys must be exactly {list(ARMS)}, got {got}")
        else:
            for a in ARMS:
                if not _is_int(pred[a]) or pred[a] not in (0, 1):
                    out.append(f"row {i}: pred[{a!r}] must be 0 or 1")
        if len(out) >= MAX_PROBLEMS:
            break
    return out


def check_gates(rows: Any, smoke: bool = False) -> list[str]:
    """Return every gate failure (empty list = all gates pass). Stops early on schema errors."""
    problems = _schema_problems(rows)
    if problems:
        return problems[:MAX_PROBLEMS]
    fams = SMOKE_FAMILIES if smoke else PRIMARY_FAMILIES
    nf = len(fams)

    ids = [r["id"] for r in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1}) if len(set(ids)) != len(ids) else []
    if dup:
        problems.append(f"duplicate ids: {dup[:5]}")

    for i, r in enumerate(rows):
        unrel = r["kind"] == "unrelated"
        if unrel != (r["project"] == -1) or unrel != (r["pair"] == -1):
            problems.append(f"row {r['id']}: kind/project/pair inconsistent for unrelated")
        if r["pred"]["disabled"] != r["pred"]["native"]:
            problems.append(f"row {r['id']}: disabled differs from native")
        if r["family"] not in fams:
            problems.append(f"row {r['id']}: family {r['family']} outside {fams[0]}..{fams[-1]}")
    if problems:
        return problems[:MAX_PROBLEMS]

    keyed: dict[tuple[int, int, int, str], list[dict]] = {}
    unrel_count: dict[int, int] = {}
    for r in rows:
        if r["kind"] == "unrelated":
            unrel_count[r["family"]] = unrel_count.get(r["family"], 0) + 1
        else:
            keyed.setdefault((r["family"], r["project"], r["pair"], r["kind"]), []).append(r)
    for k, v in keyed.items():
        if len(v) > 1:
            problems.append(f"duplicate test {k}: {[x['id'] for x in v]}")
    for f in fams:
        if unrel_count.get(f, 0) != 2:
            problems.append(f"family {f}: {unrel_count.get(f, 0)} unrelated rows, expected 2")
        for p in (0, 1):
            for q in (0, 1):
                sw, st = keyed.get((f, p, q, "switch")), keyed.get((f, p, q, "stay"))
                if not sw or not st:
                    problems.append(f"family {f} project {p} pair {q}: needs one switch and one stay")
                elif sw[0]["gold"] == st[0]["gold"]:
                    problems.append(f"family {f} project {p} pair {q}: switch and stay gold must differ")
    if len(rows) != nf * 10:
        problems.append(f"expected {nf * 10} rows ({nf * 8} singles, {nf * 2} unrelated), got {len(rows)}")
    return problems[:MAX_PROBLEMS]


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else None}


def _interval(num: np.ndarray, den: np.ndarray | None, rng_idx: np.ndarray, point: float | None) -> dict[str, Any]:
    """Percentile interval of sum(num[idx]) / sum(den[idx]) over family resamples; zero-denominator draws drop."""
    n_draw = int(rng_idx.shape[0])
    s = num[rng_idx].sum(axis=1).astype(float)
    if den is None:
        vals = s
        used = n_draw
    else:
        d = den[rng_idx].sum(axis=1).astype(float)
        ok = d > 0
        vals = s[ok] / d[ok]
        used = int(ok.sum())
    if point is None or used == 0:
        return {"estimate": point, "lo": None, "hi": None, "draws_used": used, "draws": n_draw, "verdict": "undefined"}
    lo, hi = np.percentile(vals, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return {
        "estimate": float(point),
        "lo": float(lo),
        "hi": float(hi),
        "draws_used": used,
        "draws": n_draw,
        "verdict": "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive",
    }


def compare(rows: list[dict], smoke: bool = False, seed: int = SEED, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Gate, then score. Raises :class:`ScoreGateError` if any gate fails. Returns a JSON-ready dict."""
    problems = check_gates(rows, smoke=smoke)
    if problems:
        raise ScoreGateError(problems)
    fams = list(SMOKE_FAMILIES if smoke else PRIMARY_FAMILIES)
    fidx = {f: i for i, f in enumerate(fams)}
    nf = len(fams)

    rows = sorted(rows, key=lambda r: (r["family"], r["project"], r["pair"], r["kind"], r["id"]))
    fam = np.array([fidx[r["family"]] for r in rows])
    proj = np.array([r["project"] for r in rows])
    pair = np.array([r["pair"] for r in rows])
    kind = np.array([r["kind"] for r in rows])
    gold = np.array([r["gold"] for r in rows])
    pred = {a: np.array([r["pred"][a] for r in rows]) for a in ARMS}
    ok = {a: (pred[a] == gold) for a in ARMS}
    single = kind != "unrelated"
    unrel = ~single

    # pair table: indices of switch and stay rows for each (family, project, pair)
    sw_i, st_i, pf = [], [], []
    for i in np.flatnonzero(kind == "switch"):
        j = np.flatnonzero((fam == fam[i]) & (proj == proj[i]) & (pair == pair[i]) & (kind == "stay"))[0]
        sw_i.append(i)
        st_i.append(j)
        pf.append(fam[i])
    sw_i, st_i, pf = np.array(sw_i), np.array(st_i), np.array(pf)
    pair_proj = proj[sw_i]
    pok = {a: ok[a][sw_i] & ok[a][st_i] for a in ARMS}
    n_pairs_fam = np.bincount(pf, minlength=nf)

    def per_fam_pairs(v: np.ndarray) -> np.ndarray:
        return np.bincount(pf, weights=v.astype(float), minlength=nf)

    def per_fam_rows(v: np.ndarray) -> np.ndarray:
        return np.bincount(fam, weights=v.astype(float), minlength=nf)

    boot = np.random.default_rng(seed).integers(0, nf, size=(n_boot, nf))

    # ---- per-arm table
    arms: dict[str, Any] = {}
    for a in ARMS:
        nat = "native"
        p_gain = int((~pok[nat] & pok[a]).sum())
        p_harm = int((pok[nat] & ~pok[a]).sum())
        s_gain = int((single & ~ok[nat] & ok[a]).sum())
        s_harm = int((single & ok[nat] & ~ok[a]).sum())
        u_nat_ok = unrel & ok[nat]
        arms[a] = {
            "pairs": _rate(pok[a].sum(), len(pok[a])),
            "singles": _rate((single & ok[a]).sum(), single.sum()),
            "switch": _rate(((kind == "switch") & ok[a]).sum(), (kind == "switch").sum()),
            "stay": _rate(((kind == "stay") & ok[a]).sum(), (kind == "stay").sum()),
            "project_A": _rate(((proj == 0) & single & ok[a]).sum(), ((proj == 0) & single).sum()),
            "project_B": _rate(((proj == 1) & single & ok[a]).sum(), ((proj == 1) & single).sum()),
            "pairs_A": _rate(pok[a][pair_proj == 0].sum(), (pair_proj == 0).sum()),
            "pairs_B": _rate(pok[a][pair_proj == 1].sum(), (pair_proj == 1).sum()),
            "unrelated": _rate((unrel & ok[a]).sum(), unrel.sum()),
            "unrelated_changed_vs_native": _rate((unrel & (pred[a] != pred[nat])).sum(), unrel.sum()),
            "unrelated_regressions": _rate((u_nat_ok & ~ok[a]).sum(), u_nat_ok.sum()),
            "gains_vs_native": {"pairs": p_gain, "singles": s_gain, "unrelated": int((unrel & ~ok[nat] & ok[a]).sum())},
            "harms_vs_native": {"pairs": p_harm, "singles": s_harm, "unrelated": int((unrel & ok[nat] & ~ok[a]).sum())},
        }

    # ---- paired pair-accuracy contrasts (whole-family bootstrap)
    def contrast(a: str, b: str) -> dict[str, Any]:
        diff = pok[a].astype(int) - pok[b].astype(int)
        est = float(diff.sum() / len(diff))
        out = _interval(per_fam_pairs(diff), n_pairs_fam, boot, est)
        out.update(
            {
                "arm": a,
                "baseline": b,
                "fixed": int((pok[a] & ~pok[b]).sum()),
                "broken": int((~pok[a] & pok[b]).sum()),
                "n_pairs": len(diff),
            }
        )
        return out

    primary = contrast("protected", "native")
    shuffled = contrast("protected", "shuffled")

    # ---- secondary 2: A loss after B among initially correct (after_a) singles
    a_rows = (proj == 0) & single & ok["after_a"]
    lost_prot = (a_rows & ~ok["protected"]).astype(int)
    lost_plain = (a_rows & ~ok["plain"]).astype(int)
    den = per_fam_rows(a_rows)
    n_den = int(a_rows.sum())
    est_ret = float((lost_prot.sum() - lost_plain.sum()) / n_den) if n_den else None
    retention = _interval(per_fam_rows(lost_prot - lost_plain), den, boot, est_ret)
    retention.update(
        {
            "arm": "protected",
            "baseline": "plain",
            "metric": "A-single loss rate after B among after_a-correct (protected minus plain; negative favors protected)",
            "denominator_initially_correct": n_den,
            "lost_protected": _rate(lost_prot.sum(), n_den),
            "lost_plain": _rate(lost_plain.sum(), n_den),
        }
    )
    if retention["verdict"] == "positive":
        retention["verdict"] = "favors_plain"
    elif retention["verdict"] == "negative":
        retention["verdict"] = "favors_protected"

    # ---- diagnostic: swapped project name only, scored against ORIGINAL gold
    sw_pair = contrast("protected", "swap")
    flip = single & (pred["swap"] != pred["protected"])
    swap = {
        "pairs_protected_minus_swap": sw_pair,
        "singles_flipped_by_swap": _rate(flip.sum(), single.sum()),
        "singles_flipped_to_wrong": _rate((flip & ok["protected"]).sum(), (single & ok["protected"]).sum()),
        "singles_flipped_to_right": _rate((flip & ~ok["protected"]).sum(), (single & ~ok["protected"]).sum()),
        "unrelated_flipped": _rate((unrel & (pred["swap"] != pred["protected"])).sum(), unrel.sum()),
    }

    exploratory = {f"protected_vs_{b}": contrast("protected", b) for b in ("plain", "note", "history", "after_a")}

    p_verdict = {"positive": "supported", "negative": "contrary", "inconclusive": "inconclusive"}[primary["verdict"]]
    learned = p_verdict == "supported" and shuffled["verdict"] == "positive"
    return {
        "protocol": {
            "seed": int(seed),
            "n_boot": int(n_boot),
            "interval": "95% nonparametric percentile, whole-family bootstrap",
            "smoke": bool(smoke),
            "families": nf,
            "rows": len(rows),
            "pairs": len(sw_i),
            "singles": int(single.sum()),
            "unrelated": int(unrel.sum()),
            "gates": "passed",
        },
        "arms": arms,
        "primary": {**primary, "verdict": p_verdict, "claim": "protected beats native on both-correct pairs"},
        "secondary": {
            "protected_vs_shuffled": shuffled,
            "retention_loss_protected_vs_plain": retention,
        },
        "association_claim_allowed": bool(learned),
        "diagnostic_swap": swap,
        "exploratory": exploratory,
    }
