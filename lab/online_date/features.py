"""Causal normalization: centre with the mean of PAST inputs only, then unit length.

x_hat_t = (x_t - mu_{t-1}) / max(||x_t - mu_{t-1}||, EPS), mu_{t-1} = mean of the t-1 earlier raw inputs (0 if none).
Statistics in FP64, rows handed to the learner in FP32. No batch centre, no future or pooled statistics.
"""

import numpy as np

EPS = 1.0e-12


class OnlineNormalizer:
    """Streaming reference; fixed-size state (sum, n)."""

    def __init__(self, d):
        self.total = np.zeros(d, dtype=np.float64)
        self.n = 0

    def mean(self):
        return self.total / self.n if self.n else np.zeros_like(self.total)

    def _unit(self, x):
        c = np.asarray(x, dtype=np.float64) - self.mean()
        return (c / max(float(np.linalg.norm(c)), EPS)).astype(np.float32)

    def step(self, x):
        """Training row: uses past mean, then absorbs the row."""
        out = self._unit(x)
        self.total += np.asarray(x, dtype=np.float64)
        self.n += 1
        return out

    def transform(self, rows):
        """Serving rows (test): current mean, no update."""
        c = np.asarray(rows, dtype=np.float64) - self.mean()
        return (c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), EPS)).astype(np.float32)

    def state_dict(self):
        return {"mu_sum": self.total.copy(), "mu_n": np.array(self.n, dtype=np.int64)}

    def load_state_dict(self, s):
        self.total = np.array(s["mu_sum"], dtype=np.float64)
        self.n = int(s["mu_n"])


def stream_features(raw):
    """Vectorized equivalent of OnlineNormalizer.step over ordered rows. Returns (x_hat float32, cumulative sums float64)."""
    raw = np.asarray(raw)
    cs = np.cumsum(raw, axis=0, dtype=np.float64)
    prev = np.zeros(raw.shape, dtype=np.float64)
    prev[1:] = cs[:-1] / np.arange(1, len(raw))[:, None]
    c = raw.astype(np.float64) - prev
    c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), EPS)
    return c.astype(np.float32), cs


def serve_features(rows, cs, t):
    """Test rows normalised with the serving mean after t practice jobs (matches OnlineNormalizer.transform)."""
    c = np.asarray(rows, dtype=np.float64) - cs[t - 1] / t
    c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), EPS)
    return c.astype(np.float32)
