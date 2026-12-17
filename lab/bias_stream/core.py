"""Numerical CPU learner core of the preregistered one-bit intercept test (see PROTOCOL.md, no I/O, no global state).

Pseudocode (R = 16 replicas: balanced clean x4 rotations, balanced noisy x4, skewed clean x4, skewed noisy x4):
    mu = running FP64 sum/count of PAST raw rows; x_hat_t = unit((x_t - mu_{t-1})) in FP32 (OnlineNormalizer); then absorb x_t
    for t in stream order:
        z_i = x_hat W_i + b_i (FP32 gemv, as lab.online_date.learners.Bank); p_i = softmax(z_i)
        actor arms choose from their own z_i and the common uniforms u[t,0], u[t,1]:
            eps    : greedy (first argmax), unless u0 < 0.1, then floor(4 u1)         (epsilon policy; never softmax)
            sample : inverse CDF of softmax p with u0                                 (categorical policy; never epsilon)
        fixed always acts 0 and observes nothing; shadows act and see exactly their source arm's logged (action, bit)
        bit = (truth == action) xor (u[t,2] < NOISE[replica])   one common flip per (t, replica) for every arm
        d = p - onehot(action); failure-aware g = d if bit else -(p_a / max(1 - p_a, 1e-12)) d; positive-only g = d * bit
        supervised (reference): g = p - onehot(true action), noise-free, charged 4 receipts; no bit recorded (-1)
        W -= step x_hat g^T ; b -= step g (an arm with ``zero`` bias then sets b = 0 exactly); context arm: x_hat := 0
    Snapshots after the listed prefix counts are plain numeric arrays; ``predict`` is greedy and never updates.
Nothing here sees providers, tables, text or intents: ``truth`` is read only to form the one returned bit (and by supervised).
"""

import numpy as np

from lab.online_date.features import OnlineNormalizer
from lab.online_date.learners import softmax

NAMES = (
    "eps1",
    "eps1_zero",
    "eps316",
    "eps316_zero",
    "sample1",
    "sample1_zero",
    "sample316",
    "sample316_zero",
    "positive",
    "positive_zero",
    "context",
    "fixed",
    "supervised",
    "shadow_zero",
    "shadow_on",
)
PREFIXES = (64, 192, 384, 616)
R = 16
NOISE = np.array(
    [0.0] * 4 + [0.1] * 4 + [0.0] * 4 + [0.1] * 4
)  # replica order: balanced clean/noisy, skewed clean/noisy
EPS = 0.1
FLOOR = 1.0e-12
SENTINEL = -1
SHADOW_SOURCE = {
    "shadow_zero": "eps1",
    "shadow_on": "eps1_zero",
}  # no-bias writer on bias-on log; bias-on writer on no-bias log
# name -> (rule, actor, step, zero bias); rule fail/pos/ctx/sup/none, actor eps/sample/fixed/log (shadow: follows a source log)
SPEC = {}
for _n in NAMES[:8]:
    SPEC[_n] = (
        "fail",
        _n[:3] if _n.startswith("eps") else "sample",
        3.16 if "316" in _n else 1.0,
        _n.endswith("_zero"),
    )
SPEC.update(
    positive=("pos", "eps", 1.0, False),
    positive_zero=("pos", "eps", 1.0, True),
    context=("ctx", "eps", 1.0, False),
    fixed=("none", "fixed", 0.0, False),
    supervised=("sup", "eps", 1.0, False),
    shadow_zero=("fail", "log", 1.0, True),
    shadow_on=("fail", "log", 1.0, False),
)
A = len(NAMES)
WIDX = {
    n: k for k, n in enumerate(m for m in NAMES if SPEC[m][0] in ("fail", "pos", "sup"))
}  # arms with a weight matrix
RECEIPT = tuple(
    n for n in NAMES if SPEC[n][0] in ("fail", "pos", "ctx") and SPEC[n][1] != "log"
)  # arms that charge one receipt per step
CHARGE = {n: 1 if n in RECEIPT else 4 if n == "supervised" else 0 for n in NAMES}


def _check(x, truth, uniforms):
    x, truth, uniforms = np.asarray(x), np.asarray(truth), np.asarray(uniforms, dtype=np.float64)
    t = len(x)
    if x.ndim != 2 or truth.shape != (R, t) or uniforms.shape != (t, 3):
        raise ValueError(f"need x [T,D], truth [{R},T], uniforms [T,3]; got {x.shape} {truth.shape} {uniforms.shape}")
    if not np.issubdtype(truth.dtype, np.integer) or truth.min(initial=0) < 0 or truth.max(initial=0) > 3:
        raise ValueError("truth must be integer action indices 0..3")
    if not (np.isfinite(x).all() and (uniforms >= 0).all() and (uniforms < 1).all()):
        raise ValueError("x must be finite and uniforms in [0,1)")
    return x, truth, uniforms


def _logits(x, W, b, name):
    """Float32 logits [R,4] of one arm (context arm sees x_hat := 0, so only its bias)."""
    i = NAMES.index(name)
    if name in WIDX:
        return (x @ W[WIDX[name]].reshape(len(x), -1)).reshape(R, 4) + b[i]
    return b[i].copy()


def _act(actor, z, u0, u1):
    if actor == "eps":
        return np.where(u0 < EPS, min(int(4 * u1), 3), z.argmax(1)).astype(np.int64)
    c = np.cumsum(softmax(z), axis=1)  # sample
    return np.minimum((u0 > c).sum(1), 3).astype(np.int64)


def _grad(rule, z, a, bit, y):
    p = softmax(z)
    e = np.zeros((R, 4))
    e[np.arange(R), y if rule == "sup" else a] = 1.0
    d = p - e
    if rule == "sup":
        return d
    if rule == "pos":
        return d * bit[:, None]
    pa = p[np.arange(R), a]
    return d * np.where(bit > 0, 1.0, -(pa / np.maximum(1.0 - pa, FLOOR)))[:, None]


def train(x, truth, uniforms, prefixes=PREFIXES, resume=None):
    """Process the stream once. Returns (snapshots, ledger).

    snapshots: {prefix: {"W" [13,D,R,4] f32, "b" [15,R,4] f32, "mu_sum" [D] f64, "n" i64, "charges" [15,R] i64}} for every
    requested prefix (1 <= prefix <= T, and > snapshot n when resuming), taken after exactly that many updates.
    ledger: "actions" [15,R,T] i64, "bits" [15,R,T] i8 (-1 = no single receipt), "charges" [15,R] i64 (cumulative).
    resume=snapshot continues at step snapshot["n"] from the FULL x, truth, uniforms: the returned actions/bits then cover only
    steps n..T-1 (shape [...,T-n]) and charges stay cumulative. The snapshot argument is never modified.
    """
    x, truth, uniforms = _check(x, truth, uniforms)
    T, D = x.shape
    prefixes = tuple(sorted({int(p) for p in prefixes}))
    if resume is None:
        W = np.zeros((len(WIDX), D, R, 4), dtype=np.float32)
        b = np.zeros((A, R, 4), dtype=np.float32)
        charges = np.zeros((A, R), dtype=np.int64)
        norm, start = OnlineNormalizer(D), 0
    else:
        W, b, charges = (np.array(resume[k]) for k in ("W", "b", "charges"))
        if W.shape != (len(WIDX), D, R, 4) or b.shape != (A, R, 4) or W.dtype != np.float32 or b.dtype != np.float32:
            raise ValueError("resume state does not match the stream or the arms")
        norm, start = OnlineNormalizer(D), int(resume["n"])
        norm.load_state_dict({"mu_sum": resume["mu_sum"], "mu_n": resume["n"]})
        if not 0 <= start <= T:
            raise ValueError("resume step beyond the stream")
    if any(not (1 <= p <= T) for p in prefixes):
        raise ValueError("prefixes must lie in 1..T")
    actions = np.zeros((A, R, T - start), dtype=np.int64)
    bits = np.full((A, R, T - start), SENTINEL, dtype=np.int8)
    snaps = {}
    for t in range(start, T):
        xh = norm.step(x[t])
        u0, u1, uf = uniforms[t]
        flip = (uf < NOISE).astype(np.int8)
        zs = {n: _logits(xh, W, b, n).astype(np.float64) for n in NAMES}
        k = t - start
        for i, n in enumerate(NAMES):
            actor = SPEC[n][1]
            if actor == "log":
                src = NAMES.index(SHADOW_SOURCE[n])
                actions[i, :, k], bits[i, :, k] = actions[src, :, k], bits[src, :, k]
            else:
                actions[i, :, k] = 0 if actor == "fixed" else _act(actor, zs[n], u0, u1)
                if n in RECEIPT:
                    bits[i, :, k] = (truth[:, t] == actions[i, :, k]).astype(np.int8) ^ flip
        for i, n in enumerate(NAMES):
            rule, actor, eta, zero = SPEC[n]
            charges[i] += CHARGE[n]
            if rule == "none":
                continue
            g = _grad(
                rule, zs[n], actions[i, :, k], bits[i, :, k].astype(np.float64), truth[:, t] if rule == "sup" else None
            ).astype(np.float32)
            step = np.float32(eta)
            if n in WIDX:
                W[WIDX[n]] -= (step * xh)[:, None, None] * g[None]
            b[i] -= step * g
            if zero:
                b[i] = 0.0
        if t + 1 in prefixes:
            snaps[t + 1] = {
                "W": W.copy(),
                "b": b.copy(),
                "mu_sum": norm.total.copy(),
                "n": np.array(norm.n, dtype=np.int64),
                "charges": charges.copy(),
            }
    return snaps, {"actions": actions, "bits": bits, "charges": charges.copy()}


def predict(snapshot, x_eval):
    """Greedy actions [15,R,N] for raw rows, normalised with the frozen mean of the snapshot's past rows. No update."""
    n = int(snapshot["n"])
    norm = OnlineNormalizer(len(snapshot["mu_sum"]))
    norm.load_state_dict({"mu_sum": snapshot["mu_sum"], "mu_n": n})
    xh = norm.transform(np.asarray(x_eval))
    W, b = snapshot["W"], snapshot["b"]
    out = np.zeros((A, R, len(xh)), dtype=np.int64)
    for i, name in enumerate(NAMES):
        if SPEC[name][1] == "fixed":
            continue
        z = (
            b[i][None] + (xh @ W[WIDX[name]].reshape(xh.shape[1], -1)).reshape(len(xh), R, 4)
            if name in WIDX
            else np.broadcast_to(b[i], (len(xh), R, 4))
        )
        out[i] = z.argmax(-1).T
    return out
