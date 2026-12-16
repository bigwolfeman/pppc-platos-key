"""Offline statistics for the codec-choice experiment: compare(rows) -> dict.

Pseudocode:
    validate every row (exact fields, positive ints, one id once)
    choice[arm] = picks[arm]; always_<m> = index of m; oracle = argmin(sizes), ties to the first method
    size[col]   = sizes[choice[col]]
    for each domain in (docs, python):
        arm table : total bytes, mean(size/n), files at the minimum size (ties count), n, files per codec
        contrast (A, B): saving = (size[B] - size[A]) / n          # positive: A is smaller, A is better
            mean saving, total bytes saved, wins/losses/ties, n_changed (different codec chosen)
            interval = percentile 2.5/97.5 of the file-level mean over 10000 whole-group resamples
        resample: groups = sorted(group names); default_rng(0).integers(0, G, size=(10000, G))
    diagnostic: opposite-winner pairs on identical available actions (see `diagnose`)

Interval and diagnostic are descriptive. The matched pairs share groups, so they are dependent:
no test or interval is computed on them; the denominator is always reported.
Verdict rule and predictions live in the experiment file, not here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np

METHODS = ("zlib", "bz2", "xz")
DOMAINS = ("docs", "python")
ARMS = ("fixed", "binned", "action", "size", "content", "runner", "inverted")
COLUMNS = ARMS + tuple(f"always_{m}" for m in METHODS) + ("oracle",)
ROW_FIELDS = frozenset({"id", "group", "domain", "n", "sizes", "picks"})
# (A, B): saving = (size_B - size_A) / n. Positive means A is smaller. First entry is the primary contrast.
CONTRASTS = (
    ("content", "size"),
    ("content", "action"),
    ("content", "fixed"),
    ("content", "binned"),
    ("content", "runner"),
    ("content", "inverted"),
    ("content", "always_zlib"),
    ("content", "oracle"),
    ("size", "fixed"),
    ("size", "binned"),
)
PRIMARY = ("docs", "content", "size")
DRAWS = 10000
SEED = 0
PERCENTILES = (2.5, 97.5)
_MAX_INT = 2**53  # sizes and n stay exact in float64
_CHUNK = 500  # bootstrap rows per rng call; the numpy stream is identical to one call (tested)


def _int(value: object, what: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{what} must be an int, got {value!r}")
    if not low <= int(value) <= high:
        raise ValueError(f"{what} must be in [{low}, {high}], got {value!r}")
    return int(value)


def _text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty str, got {value!r}")
    return value


def validate(rows: Sequence[Mapping]) -> list[dict]:
    """Return clean copies of the rows. Raise TypeError or ValueError on the first problem; never repair."""
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a list of dicts")
    if not rows:
        raise ValueError("rows is empty")
    clean, seen = [], set()
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {i} must be a dict, got {type(row).__name__}")
        if set(row) != ROW_FIELDS:
            raise ValueError(f"row {i} fields {sorted(map(str, row))} != {sorted(ROW_FIELDS)}")
        rid = _text(row["id"], f"row {i} id")
        if rid in seen:
            raise ValueError(f"duplicate id {rid!r}")
        seen.add(rid)
        group = _text(row["group"], f"row {rid} group")
        domain = row["domain"]
        if domain not in DOMAINS:
            raise ValueError(f"row {rid} domain must be one of {DOMAINS}, got {domain!r}")
        n = _int(row["n"], f"row {rid} n", 1, _MAX_INT)
        sizes = row["sizes"]
        if not isinstance(sizes, list) or len(sizes) != len(METHODS):
            raise ValueError(f"row {rid} sizes must be a list of {len(METHODS)} ints, got {sizes!r}")
        sizes = [_int(s, f"row {rid} sizes[{k}]", 1, _MAX_INT) for k, s in enumerate(sizes)]
        picks = row["picks"]
        if not isinstance(picks, Mapping):
            raise TypeError(f"row {rid} picks must be a dict, got {picks!r}")
        if set(picks) != set(ARMS):
            raise ValueError(f"row {rid} picks keys must be exactly {ARMS}, got {sorted(map(str, picks))}")
        picks = {a: _int(picks[a], f"row {rid} picks[{a}]", 0, len(METHODS) - 1) for a in ARMS}
        clean.append({"id": rid, "group": group, "domain": domain, "n": n, "sizes": sizes, "picks": picks})
    return clean


def choices(row: dict) -> dict[str, int]:
    """Codec index chosen by every column. Oracle takes the smallest size, ties to the first method."""
    out = dict(row["picks"])
    out.update({f"always_{m}": k for k, m in enumerate(METHODS)})
    out["oracle"] = int(np.argmin(row["sizes"]))  # argmin returns the first minimum
    return out


def _table(rows: list[dict]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    ch = [choices(r) for r in rows]
    choice = {c: np.array([x[c] for x in ch], dtype=np.int64) for c in COLUMNS}
    size = {c: np.array([r["sizes"][x[c]] for r, x in zip(rows, ch)], dtype=np.int64) for c in COLUMNS}
    n = np.array([r["n"] for r in rows], dtype=np.int64)
    return choice, size, n


def _interval(per_group: np.ndarray, counts: np.ndarray, idx: np.ndarray) -> list[float]:
    """Percentile interval of the file-level mean over resampled groups. per_group: (G,K) saving sums."""
    den = counts[idx].sum(axis=1).astype(np.float64)
    out = []
    for k in range(per_group.shape[1]):
        means = per_group[:, k][idx].sum(axis=1) / den
        out.append([float(v) for v in np.percentile(means, PERCENTILES)])
    return out


def _draws(n_groups: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    parts = [rng.integers(0, n_groups, size=(min(_CHUNK, DRAWS - s), n_groups)) for s in range(0, DRAWS, _CHUNK)]
    return np.concatenate(parts)


def _domain(rows: list[dict]) -> dict:
    choice, size, n = _table(rows)
    count = len(rows)
    smallest = np.array([min(r["sizes"]) for r in rows], dtype=np.int64)
    columns = {}
    for c in COLUMNS:
        columns[c] = {
            "n": count,
            "total_bytes": int(size[c].sum()),
            "mean_encoded_fraction": float((size[c] / n).mean()),
            "best_choice_k": int((size[c] == smallest).sum()),
            "choices": {m: int((choice[c] == k).sum()) for k, m in enumerate(METHODS)},
        }
    groups = sorted({r["group"] for r in rows})
    gindex = {g: i for i, g in enumerate(groups)}
    member = np.array([gindex[r["group"]] for r in rows], dtype=np.int64)
    counts = np.bincount(member, minlength=len(groups)).astype(np.int64)
    saving = {}
    for a, b in CONTRASTS:
        saving[(a, b)] = (size[b] - size[a]) / n  # int64 difference, then exact-enough float
    per_group = np.stack([np.bincount(member, weights=saving[k], minlength=len(groups)) for k in CONTRASTS], axis=1)
    bounds = _interval(per_group, counts, _draws(len(groups)))
    contrasts = {}
    for k, (a, b) in enumerate(CONTRASTS):
        diff = size[b] - size[a]
        contrasts[f"{a}_minus_{b}"] = {
            "a": a,
            "b": b,
            "n": count,
            "mean_saving_fraction": float(saving[(a, b)].mean()),
            "total_bytes_saved": int(diff.sum()),
            "interval95_mean_fraction": bounds[k],
            "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
            "n_changed": int((choice[a] != choice[b]).sum()),
        }
    return {"n_files": count, "n_groups": len(groups), "columns": columns, "contrasts": contrasts}


def diagnose(rows: list[dict]) -> dict:
    """Opposite global winners on the same two available codecs, matched per method pair.

    For a pair (p, q): list files whose unique global minimum is p, and files whose unique global minimum is q.
    Sort each list by id and match the i-th with the i-th, without replacement; the longer list drops its tail.
    Per arm and pair: both_right = the arm picked p on the p-file and q on the q-file; switched = the arm picked
    a different codec on the two files. Matched pairs share groups, so they are dependent: counts only.
    """
    winner = {}
    for r in rows:
        low = min(r["sizes"])
        if r["sizes"].count(low) == 1:
            winner[r["id"]] = r["sizes"].index(low)
    by_id = {r["id"]: r for r in rows}
    out = {}
    for p in range(len(METHODS)):
        for q in range(p + 1, len(METHODS)):
            wp = sorted(i for i, w in winner.items() if w == p)
            wq = sorted(i for i, w in winner.items() if w == q)
            matched = list(zip(wp, wq))
            pairwise_p = sum(r["sizes"][p] < r["sizes"][q] for r in rows)
            pairwise_q = sum(r["sizes"][q] < r["sizes"][p] for r in rows)
            arms = {}
            for a in ARMS:
                right = sum(by_id[i]["picks"][a] == p and by_id[j]["picks"][a] == q for i, j in matched)
                switched = sum(by_id[i]["picks"][a] != by_id[j]["picks"][a] for i, j in matched)
                arms[a] = {"both_right": right, "switched": switched, "denominator": len(matched)}
            out[f"{METHODS[p]}_vs_{METHODS[q]}"] = {
                "winner_a": METHODS[p],
                "winner_b": METHODS[q],
                "n_global_winner_a": len(wp),
                "n_global_winner_b": len(wq),
                "n_pairwise_strict_a": int(pairwise_p),
                "n_pairwise_strict_b": int(pairwise_q),
                "n_matched": len(matched),
                "matched_ids": [[i, j] for i, j in matched],
                "arms": arms,
            }
    return out


def compare(rows: Sequence[Mapping]) -> dict:
    """Compare the arms on validated rows. Returns plain Python types (JSON-safe)."""
    clean = sorted(validate(rows), key=lambda r: r["id"])  # canonical order: float sums do not depend on input order
    domains, diagnostic = {}, {}
    for d in DOMAINS:
        part = [r for r in clean if r["domain"] == d]
        domains[d] = _domain(part) if part else None
        diagnostic[d] = diagnose(part) if part else None
    diagnostic["all"] = diagnose(clean)
    docs = domains[PRIMARY[0]]
    return {
        "arms": list(ARMS),
        "columns": list(COLUMNS),
        "methods": list(METHODS),
        "n_rows": len(clean),
        "bootstrap": {"draws": DRAWS, "seed": SEED, "percentiles": list(PERCENTILES), "unit": "group, per domain"},
        "primary": None
        if docs is None
        else {"domain": PRIMARY[0], **docs["contrasts"][f"{PRIMARY[1]}_minus_{PRIMARY[2]}"]},
        "domains": domains,
        "diagnostic": diagnostic,
    }
