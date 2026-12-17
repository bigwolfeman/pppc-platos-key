"""Fixed-size serving state on disk: np.savez of plain arrays (no pickle). Size does not depend on jobs seen."""

import numpy as np


def state_arrays(normalizer, bank):
    return {**normalizer.state_dict(), **{f"bank_{k}": np.asarray(v) for k, v in bank.state_dict().items()}}


def save_serving(path, normalizer, bank):
    np.savez(path, **state_arrays(normalizer, bank))


def load_serving(path, normalizer, bank):
    with np.load(path, allow_pickle=False) as f:
        s = dict(f)
    normalizer.load_state_dict({"mu_sum": s["mu_sum"], "mu_n": s["mu_n"]})
    bank.load_state_dict({k: s[f"bank_{k}"] for k in ("W", "b", "rbar", "t")})


def nbytes(normalizer, bank):
    return int(sum(a.nbytes for a in state_arrays(normalizer, bank).values()))
