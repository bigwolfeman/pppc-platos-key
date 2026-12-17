"""Pointwise softmax learners. They see (x_hat, action, bit) only; never intents, tables, providers or text.

Pseudocode (descent direction g on logits z, W -= eta x g^T, b -= eta g; p = softmax(z); a = taken action; r = bit):
    positive_only      r=1: g = p - e_a              r=0: g = 0
    failure_aware      r=1: g = p - e_a              r=0: g = -(p_a / (1 - p_a)) (p - e_a)     # loss -log(1 - p_a)
    baseline_pg        g = (r - rbar)(p - e_a);  rbar += alpha (r - rbar)
    supervised (priv.) g = p - e_y                    # y = true action, full 4-receipt vector
    context_free       failure_aware with x_hat := 0  (bias only)
Acting: sample inverse-CDF(p, u1); epsilon_failure: greedy unless u1 < eps, then floor(4 u2).
State is fixed size: W [d,R,4] float32, b [R,4] float32, rbar [R], t.
"""

import numpy as np

ONE_RECEIPT = ("context_free", "positive_only", "failure_aware", "baseline_pg", "epsilon_failure")
PRIVILEGED = ("supervised",)
RULES = ONE_RECEIPT + PRIVILEGED
STATE_KEYS = ("W", "b", "rbar", "t")


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class Bank:
    def __init__(self, rule, eta, replicas, d, eps=0.1, alpha=0.05):
        if rule not in RULES:
            raise ValueError(rule)
        self.rule, self.eta, self.R, self.d = rule, float(eta), int(replicas), int(d)
        self.eps, self.alpha = float(eps), float(alpha)
        self.W = np.zeros((d, replicas, 4), dtype=np.float32)
        self.b = np.zeros((replicas, 4), dtype=np.float32)
        self.rbar = np.full(replicas, 0.25, dtype=np.float64)
        self.t = np.array(0, dtype=np.int64)

    # -- inference ----------------------------------------------------------------------------------------------
    def _x(self, x):
        return np.zeros_like(x) if self.rule == "context_free" else x

    def logits(self, x):
        z = (self._x(x) @ self.W.reshape(self.d, -1)).reshape(self.R, 4) + self.b
        return z.astype(np.float64)

    def act(self, x, u1, u2):
        z = self.logits(x)
        greedy = z.argmax(1)
        if self.rule == "epsilon_failure":
            a = np.where(u1 < self.eps, min(int(4 * u2), 3), greedy)
        else:
            c = np.cumsum(softmax(z), axis=1)
            a = np.minimum((u1 > c).sum(1), 3)
        return a.astype(np.int64), greedy

    def audit(self, rows):
        """Logits [n, R, 4] for serving rows (float32 GEMM)."""
        if self.rule == "context_free":
            rows = np.zeros((len(rows), self.d), dtype=np.float32)
        return (rows @ self.W.reshape(self.d, -1)).reshape(len(rows), self.R, 4) + self.b

    # -- learning -----------------------------------------------------------------------------------------------
    def _apply(self, x, g):
        x = self._x(x)
        step = np.float32(self.eta)
        self.W -= (step * x)[:, None, None] * g.astype(np.float32)[None]
        self.b -= step * g.astype(np.float32)

    def update(self, x, a, bit):
        if self.rule == "supervised":
            raise TypeError("supervised learners take update_full")
        p = softmax(self.logits(x))
        e = np.zeros((self.R, 4))
        e[np.arange(self.R), a] = 1.0
        d = p - e
        r = np.asarray(bit, dtype=np.float64)
        if self.rule == "positive_only":
            g = d * r[:, None]
        elif self.rule == "baseline_pg":
            g = d * (r - self.rbar)[:, None]
            self.rbar += self.alpha * (r - self.rbar)
        else:  # failure_aware, epsilon_failure, context_free
            pa = p[np.arange(self.R), a]
            fail = -(pa / np.maximum(1.0 - pa, 1.0e-12))
            g = d * np.where(r > 0, 1.0, fail)[:, None]
        self._apply(x, g)
        self.t += 1

    def update_full(self, x, y):
        if self.rule != "supervised":
            raise TypeError("only privileged learners take full vectors")
        p = softmax(self.logits(x))
        e = np.zeros((self.R, 4))
        e[np.arange(self.R), y] = 1.0
        self._apply(x, p - e)
        self.t += 1

    # -- serving state ------------------------------------------------------------------------------------------
    def state_dict(self):
        return {"W": self.W, "b": self.b, "rbar": self.rbar, "t": self.t}

    def load_state_dict(self, s):
        for k in STATE_KEYS:
            if getattr(self, k).shape != np.shape(s[k]) or getattr(self, k).dtype != np.asarray(s[k]).dtype:
                raise ValueError(f"state mismatch: {k}")
        self.W, self.b = np.array(s["W"]), np.array(s["b"])
        self.rbar, self.t = np.array(s["rbar"]), np.array(s["t"])


def reader_bytes(bank, mu_dim):
    """Reader = W, b, mu (FP64). Writer additionally holds rbar and counters; no optimizer moments."""
    per = bank.W[:, 0].nbytes + bank.b[0].nbytes
    return {"reader_per_replica": per + 8 * mu_dim, "writer_extra_per_replica": bank.rbar[:1].nbytes + 8 + 8}


def ridge_scores(xtr, labels, xtest, lam=0.1, gram=None):
    """Privileged dual ridge, equal-weight one-hot channels, train-mean intercept.

    xtr [t,d] float32, labels [t,K] true actions for K rotations, xtest [n,d]. Returns scores [n,K,4] (float64).
    """
    t = len(xtr)
    y = np.eye(4)[labels].reshape(t, -1)  # [t, K*4]
    ybar = y.mean(0)
    g = (xtr @ xtr.T if gram is None else gram[:t, :t]).astype(np.float64)
    alpha = np.linalg.solve(g + lam * np.eye(t), y - ybar)
    w = xtr.astype(np.float64).T @ alpha
    return (xtest @ w.astype(np.float32)).astype(np.float64).reshape(len(xtest), -1, 4) + ybar.reshape(-1, 4)
