"""CPU NumPy state maps: frozen-encoder activations -> 17 public engineered fields. FP64 ridge, no sklearn.

Plan: lab/experiments/successes/2026-12-16-structured-versus-latent-readouts.md

fit(x, y)                           x [2n, dim], y [2n, 17]; rows 2j and 2j+1 are the two crops of world j
  xm, ym = column means;  Xc = x - xm;  Yc = y - ym
  lam = 0.01 * sum(Xc**2) / len(Xc)
  learned  = ridge(Xc -> Yc, lam)                      (native units, intercept = ym)
  sham     = ridge(Xc -> Yc[pair order permuted], lam) (same solve, extra right-hand side)
  random   = default_rng(0) Gaussian [dim, 17] / sqrt(dim)  (no variance matching)
  contrast = ridge(Xc[even]-Xc[odd] -> Yc[even]-Yc[odd], lam_d = 0.01 * sum(D**2) / len(D), no intercept)
  solve primal (dim x dim) when rows >= dim, else dual (rows x rows)
apply(weights, x)                   every map reads (x - xm) of the rows given; prediction + ym
                                    (contrast reads the original centered rows, not differences)
diagnostics(y, pred, groups)        learned map only; per-field and per-group error against actual y
"""

import numpy as np

N_FIELDS = 17
KEYS = ("learned", "random", "sham", "contrast")
RIDGE = 0.01
ACTION, STATE, INTERACTION = tuple(range(7)), (7, 8, 9, 16), tuple(range(10, 16))
FIELD_GROUPS = {"action": ACTION, "state": STATE, "interaction": INTERACTION}


def _ridge(a, b):
    """Solve (a'a + lam I) w = a'b with lam = RIDGE * sum(a**2) / len(a); primal if rows >= dim else dual."""
    lam = RIDGE * float(np.sum(a * a)) / len(a)
    if not lam > 0.0:
        raise ValueError("ridge needs a nonzero input matrix")
    rows, dim = a.shape
    if rows >= dim:
        return np.linalg.solve(a.T @ a + lam * np.eye(dim), a.T @ b)
    return a.T @ np.linalg.solve(a @ a.T + lam * np.eye(rows), b)


def _table(a, width, name):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or (width is not None and a.shape[1] != width) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite 2-D array" + (f" with {width} columns" if width else ""))
    return a


def fit(x, y):
    """Weights for the four maps as a dict of FP64 arrays (np.savez ready). Stores no training rows."""
    x, y = _table(x, None, "x"), _table(y, N_FIELDS, "y")
    if len(x) != len(y) or len(x) == 0 or len(x) % 2:
        raise ValueError("x and y need the same, nonzero, even number of rows (paired crops)")
    n, dim = len(x) // 2, x.shape[1]
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    perm = np.random.default_rng(0).permutation(n)
    sham = yc.reshape(n, 2, N_FIELDS)[perm].reshape(-1, N_FIELDS)
    both = _ridge(xc, np.hstack([yc, sham]))  # one solve for learned and sham
    diff = xc[0::2] - xc[1::2]
    return {
        "x_mean": xm,
        "y_mean": ym,
        "learned": both[:, :N_FIELDS],
        "sham": both[:, N_FIELDS:],
        "random": np.random.default_rng(0).standard_normal((dim, N_FIELDS)) / np.sqrt(dim),
        "contrast": _ridge(diff, yc[0::2] - yc[1::2]),
    }


def apply(weights, x):
    """Predictions n x 17 per key from the rows given and the stored weights only (rows are independent)."""
    xm = weights["x_mean"]
    x = _table(x, len(xm), "x")
    xc = x - xm
    out = {k: xc @ weights[k] for k in KEYS}
    for k in ("learned", "sham", "contrast"):
        out[k] = out[k] + weights["y_mean"]
    return out


def _r2(sse, sst):
    return None if sst <= 0.0 else float(1.0 - sse / sst)


def diagnostics(y, pred, groups):
    """JSON-safe fit report. R2 is None where the target does not vary (overall, or in every menu).

    within_menu_rmse is the RMS of the menu-centered error (never zeroed): for a field constant in every menu it
    is the RMS spread of the prediction across options, i.e. spurious variation.

    groups: menu sizes (positive ints) in row order. Group R2 is 1 - sum SSE / sum SST over the group's fields in
    native units, so large-scale fields weigh more; sst_share is the group's part of all within-menu variance.
    """
    y, pred = _table(y, N_FIELDS, "y"), _table(pred, N_FIELDS, "pred")
    if pred.shape != y.shape:
        raise ValueError("pred and y must have the same shape")
    if not all(type(g) is int and g > 0 for g in groups) or sum(groups) != len(y):
        raise ValueError("groups must be positive ints summing to len(y)")
    starts = np.concatenate([[0], np.cumsum(groups)[:-1]])
    sizes = np.asarray(groups)

    def centered(a):
        return a - np.repeat(np.add.reduceat(a, starts) / sizes[:, None], sizes, axis=0)

    flat = np.all(np.maximum.reduceat(y, starts) == np.minimum.reduceat(y, starts), axis=0)
    err = y - pred
    werr = centered(err)  # kept for constant fields too: predicted variation across a menu is real error
    sse, sst = (err**2).sum(0), ((y - y.mean(0)) ** 2).sum(0)
    wsst = (centered(y) ** 2).sum(0)
    wsst = np.where(flat, 0.0, wsst)
    wsse = (werr**2).sum(0)
    total = float(wsst.sum())
    groups_out = {}
    for name, idx in FIELD_GROUPS.items():
        i = list(idx)
        groups_out[name] = {
            "fields": i,
            "r2": _r2(sse[i].sum(), sst[i].sum()),
            "within_menu_r2": _r2(wsse[i].sum(), wsst[i].sum()),
            "within_menu_rmse": float(np.sqrt(wsse[i].sum() / (len(y) * len(i)))),
            "sst_share": None if total <= 0.0 else float(wsst[i].sum() / total),
        }
    return {
        "mae": [float(v) for v in np.abs(err).mean(0)],
        "r2": [None if sst[j] <= 0.0 or np.ptp(y[:, j]) == 0.0 else _r2(sse[j], sst[j]) for j in range(N_FIELDS)],
        "within_menu_r2": [None if flat[j] else _r2(wsse[j], wsst[j]) for j in range(N_FIELDS)],
        "within_menu_rmse": [float(v) for v in np.sqrt(wsse / len(y))],
        "groups": groups_out,
    }
