"""One-receipt audits. Each takes a bank factory and the evaluator table; none of them change a learner.

A poison_replay      replace every unchosen cell by random bits and rerun: one-receipt learners must not change
B bit_invariance     flip one returned bit at job s: nothing before s changes
C future_invariance  change raw rows after job t: state and actions up to t are unchanged
R restart_identity   save at job k, rebuild from file, continue: bytes equal the uninterrupted run
"""

import numpy as np

from .features import OnlineNormalizer, stream_features
from .provider import PrivilegedProvider, StrictProvider, poison_table
from .serving import load_serving, nbytes, save_serving
from .stream import play


def _provider(kind, table, q, v, cursor=0):
    if kind == "privileged":
        return PrivilegedProvider(table, np.zeros(len(table)), v, cursor)
    return StrictProvider(table, q, v, cursor)


def same_state(a, b):
    return all(np.array_equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())


def poison_replay(make_bank, table, q, v, X, u1, u2, kind="receipt", seed=0):
    one, two = make_bank(), make_bank()
    acts, _ = play(one, _provider(kind, table, q, v), X, u1, u2)
    # privileged learners read the table row; the poisoned row keeps only the chosen cell
    poisoned = poison_table(table, acts, np.random.default_rng(seed))
    acts2, _ = play(two, _provider(kind, poisoned, q, v), X, u1, u2)
    return {"same_actions": bool(np.array_equal(acts, acts2)), "same_state": same_state(one, two)}


class _FlipAt(StrictProvider):
    def __init__(self, *a, at, **k):
        super().__init__(*a, **k)
        self.at = at

    def query(self, job, actions):
        bit = super().query(job, actions)
        return bit ^ np.int8(job == self.at)


def bit_invariance(make_bank, table, q, v, X, u1, u2, at):
    one, two = make_bank(), make_bank()
    a1, _ = play(one, StrictProvider(table, q, v), X, u1, u2)
    a2, _ = play(two, _FlipAt(table, q, v, at=at), X, u1, u2)
    return {
        "same_before": bool(np.array_equal(a1[:, : at + 1], a2[:, : at + 1])),
        "differs_after": bool((a1[:, at + 1 :] != a2[:, at + 1 :]).any()),
    }


def future_invariance(make_bank, table, q, v, raw, u1, u2, t, rng):
    """raw [T,d]; rows after t are replaced by random vectors. Compares features, actions and state at t."""
    raw2 = raw.copy()
    raw2[t:] = rng.standard_normal(raw2[t:].shape).astype(raw.dtype) * 3.0
    X1, _ = stream_features(raw)
    X2, _ = stream_features(raw2)
    snap = {}
    out = []
    for X in (X1, X2):
        bank = make_bank()
        acts, _ = play(bank, StrictProvider(table, q, v), X, u1, u2, (t,), lambda b, p: snap.__setitem__(len(out), b.W.copy()))
        out.append(acts)
    return {
        "same_features": bool(np.array_equal(X1[:t], X2[:t])),
        "same_actions": bool(np.array_equal(out[0][:, :t], out[1][:, :t])),
        "same_state": bool(np.array_equal(snap[0], snap[1])),
    }


def restart_identity(make_bank, table, q, v, raw, u1, u2, k, path):
    """Streaming normalizer + bank; at job k write the serving state, rebuild everything from the file, continue."""
    T, d = raw.shape

    def features(norm, lo, hi):
        return np.stack([norm.step(raw[i]) for i in range(lo, hi)])

    norm, bank = OnlineNormalizer(d), make_bank()
    X = features(norm, 0, T)
    acts_full, _ = play(bank, StrictProvider(table, q, v), X, u1, u2)
    # first half
    norm1, bank1 = OnlineNormalizer(d), make_bank()
    X1 = features(norm1, 0, k)
    acts1, _ = play(bank1, StrictProvider(table, q, v), X1, u1, u2)
    size_k = nbytes(norm1, bank1)
    save_serving(path, norm1, bank1)
    # second half: fresh objects, state only from the file, provider resumed at job k
    norm2, bank2 = OnlineNormalizer(d), make_bank()
    load_serving(path, norm2, bank2)
    X2 = features(norm2, k, T)
    Xmix = np.vstack([np.zeros((k, d), np.float32), X2])
    acts2, _ = play(bank2, StrictProvider(table, q, v, cursor=k), Xmix, u1, u2, start=k)
    size_T = nbytes(norm2, bank2)
    joined = np.concatenate([acts1, acts2[:, k:]], 1)
    return {
        "same_actions": bool(np.array_equal(joined, acts_full)),
        "same_state": same_state(bank, bank2) and np.array_equal(norm.state_dict()["mu_sum"], norm2.state_dict()["mu_sum"]),
        "bytes_at_k": size_k,
        "bytes_at_end": size_T,
    }
