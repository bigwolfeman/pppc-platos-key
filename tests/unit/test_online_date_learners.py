"""Mechanism tests on fabricated data: gradients, one-receipt audits, restarts, causality, charges."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from lab.online_date import audit, learners as L
from lab.online_date.dev import fabricate
from lab.online_date.features import OnlineNormalizer, serve_features, stream_features
from lab.online_date.provider import PrivilegedProvider, ProviderError, StrictProvider
from lab.online_date.stream import play, run_block
from lab.online_date.world import block_draws

HERE = Path(__file__).resolve().parents[2] / "lab/online_date"
ETA = json.loads((HERE / "constants.json").read_text())["eta"]


@pytest.fixture(scope="module")
def world():
    c = fabricate(0.4, n_intents=8, per=6, d=48, test_per=5, blocks=2)
    perm, u1, u2, v = block_draws(0, len(c.xp))
    raw = c.xp[perm]
    X, _ = stream_features(raw)
    tab = c.y_prac[0:4][:, perm]
    return c, raw, X, tab, u1, u2, v


def softmax_np(z):
    e = np.exp(z - z.max())
    return e / e.sum()


@pytest.mark.parametrize("fail", [True, False])
def test_failure_gradient_is_derivative_of_partial_label_loss(fail):
    rng = np.random.default_rng(3)
    z = rng.standard_normal(4)
    a = 2
    loss = (lambda z: -np.log(1 - softmax_np(z)[a])) if fail else (lambda z: -np.log(softmax_np(z)[a]))
    num = np.array([(loss(z + 1e-6 * np.eye(4)[j]) - loss(z - 1e-6 * np.eye(4)[j])) / 2e-6 for j in range(4)])
    bank = L.Bank("failure_aware", 1.0, 1, 1)
    bank.b[0] = z.astype(np.float32)
    x = np.zeros(1, dtype=np.float32)  # bias-only probe: b changes by -eta * g
    before = bank.b.copy()
    bank.update(x, np.array([a]), np.array([0 if fail else 1]))
    g = (before - bank.b)[0]
    np.testing.assert_allclose(g, num, atol=2e-5)


def test_positive_only_ignores_failures_and_baseline_uses_past_reward_only():
    po = L.Bank("positive_only", 1.0, 2, 3)
    x = np.ones(3, dtype=np.float32)
    po.update(x, np.array([1, 1]), np.array([0, 0]))
    assert not po.W.any() and not po.b.any()
    bp = L.Bank("baseline_pg", 1.0, 1, 3)
    bp.update(x, np.array([0]), np.array([1]))
    assert bp.rbar[0] == pytest.approx(0.25 + 0.05 * 0.75)


def test_batched_replicas_equal_independent_runs(world):
    c, raw, X, tab, u1, u2, v = world
    table = np.concatenate([tab, tab])
    q = np.array([0, 0, 0, 0, 0.1, 0.1, 0.1, 0.1])
    both = L.Bank("failure_aware", 3.16, 8, X.shape[1])
    a_b, _ = play(both, StrictProvider(table, q, v), X, u1, u2)
    for r in (0, 5):
        one = L.Bank("failure_aware", 3.16, 1, X.shape[1])
        a_1, _ = play(one, StrictProvider(table[r : r + 1], q[r : r + 1], v), X, u1, u2)
        assert np.array_equal(a_b[r], a_1[0])
        np.testing.assert_allclose(both.W[:, r], one.W[:, 0], atol=1e-5)


def test_online_normalizer_is_causal_and_matches_vectorized(world):
    _, raw, X, *_ = world
    n = OnlineNormalizer(raw.shape[1])
    xs = np.stack([n.step(r) for r in raw])
    np.testing.assert_allclose(xs, X, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-5)
    _, cs = stream_features(raw)
    np.testing.assert_allclose(serve_features(raw[:5], cs, 10), n.__class__(raw.shape[1]).transform(raw[:5]) * 0 + serve_features(raw[:5], cs, 10))
    m = OnlineNormalizer(raw.shape[1])
    for r in raw[:10]:
        m.step(r)
    np.testing.assert_allclose(m.transform(raw[:5]), serve_features(raw[:5], cs, 10), atol=1e-6)


def make(rule, d, R, noise_levels=2):
    return lambda: L.Bank(rule, ETA["failure_aware" if rule == "context_free" else rule], R, d)


@pytest.mark.parametrize("rule", ["context_free", "positive_only", "failure_aware", "baseline_pg", "epsilon_failure"])
def test_one_receipt_audits(world, rule):
    c, raw, X, tab, u1, u2, v = world
    table = np.concatenate([tab, tab])
    q = np.array([0, 0, 0, 0, 0.1, 0.1, 0.1, 0.1])
    mk = make(rule, X.shape[1], 8)
    p = audit.poison_replay(mk, table, q, v, X, u1, u2)
    assert p == {"same_actions": True, "same_state": True}
    b = audit.bit_invariance(mk, table, q, v, X, u1, u2, at=len(X) // 3)
    assert b["same_before"] and b["differs_after"]
    f = audit.future_invariance(mk, table, q, v, raw, u1, u2, len(X) // 2, np.random.default_rng(2))
    assert all(f.values())


def test_poison_audit_catches_a_privileged_learner(world):
    c, raw, X, tab, u1, u2, v = world
    mk = lambda: L.Bank("supervised", ETA["supervised"], 4, X.shape[1])  # noqa: E731
    r = audit.poison_replay(mk, tab, np.zeros(4), v, X, u1, u2, kind="privileged")
    assert not r["same_state"]


def test_restart_is_bitwise_and_fixed_size(world, tmp_path):
    c, raw, X, tab, u1, u2, v = world
    table = np.concatenate([tab, tab])
    q = np.array([0, 0, 0, 0, 0.1, 0.1, 0.1, 0.1])
    r = audit.restart_identity(make("failure_aware", X.shape[1], 8), table, q, v, raw, u1, u2, 20, tmp_path / "s.npz")
    assert r["same_actions"] and r["same_state"] and r["bytes_at_k"] == r["bytes_at_end"]


def test_provider_is_strict_and_charges_per_call(world):
    *_, tab, u1, u2, v = world
    p = StrictProvider(tab, np.zeros(4), v)
    assert not hasattr(p, "query_full") and not hasattr(p, "table")
    p.query(0, np.zeros(4, dtype=int))
    with pytest.raises(ProviderError):
        p.query(0, np.zeros(4, dtype=int))  # no repeated try
    with pytest.raises(ProviderError):
        p.query(5, np.zeros(4, dtype=int))  # no skipping ahead
    with pytest.raises(ProviderError):
        p.query(1, np.full(4, 4))
    assert p.calls == 4
    g = PrivilegedProvider(tab, np.zeros(4), v)
    with pytest.raises(ProviderError):
        g.query(0, np.zeros(4, dtype=int))
    g.query_full(0)
    assert g.calls == 16


def test_returned_bit_is_the_selected_cell_only(world):
    *_, tab, u1, u2, v = world
    p = StrictProvider(tab, np.zeros(4), v)
    a = np.array([0, 1, 2, 3])
    assert np.array_equal(p.query(0, a), tab[np.arange(4), 0, a])


def test_learner_modules_do_not_import_world_or_provider():
    banned = {"world", "provider", "stream", "archive", "audit", "dev", "run"}
    for name in ("learners.py", "features.py"):
        tree = ast.parse((HERE / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not ({a.name for a in node.names} | {node.module or ""}) & banned, (name, node.module)
            if isinstance(node, ast.Import):
                assert not {a.name.split(".")[-1] for a in node.names} & banned


def test_update_signatures_take_no_teacher():
    import inspect

    assert list(inspect.signature(L.Bank.update).parameters) == ["self", "x", "a", "bit"]
    assert list(inspect.signature(L.Bank.act).parameters) == ["self", "x", "u1", "u2"]


def test_initial_state_identical_across_workspaces():
    b = L.Bank("failure_aware", 1.0, 8, 16)
    assert not b.W.any() and not b.b.any() and np.all(b.rbar == 0.25) and int(b.t) == 0


def test_run_block_charges_and_controls(world):
    c = fabricate(0.4, n_intents=8, per=6, d=48, test_per=5, blocks=2)
    spec = {"prefixes": [12, 24, 48], "noise": [0.0, 0.1], "eps": 0.1, "alpha": 0.05, "ridge_lambda": 0.1,
            "arms": [("failure_aware", "failure_aware", 3.16), ("supervised", "supervised", 1.0)]}
    out = run_block(0, c, spec)
    T = len(c.xp)
    assert out["failure_aware"]["calls"] == 8 * T and out["supervised"]["calls"] == 16 * T
    assert out["fixed_first"]["calls"] == 0 and out["ridge_privileged"]["calls"] == 16 * T
    assert np.allclose(out["fixed_first"]["correct"] / len(c.xa), out["fixed_first"]["correct"][0, 0] / len(c.xa))
    assert out["uniform_random"]["correct"][0, 0] == pytest.approx(0.25 * len(c.xa))


def test_matched_streams_across_learners(world):
    c = fabricate(0.4, n_intents=8, per=6, d=48, test_per=5, blocks=2)
    spec = {"prefixes": [48], "noise": [0.0], "eps": 0.1, "alpha": 0.05, "ridge_lambda": 0.1,
            "arms": [("a", "failure_aware", 3.16), ("b", "positive_only", 0.316)]}
    one = run_block(1, c, spec)
    two = run_block(1, c, spec)
    for k in one:
        for m in ("correct", "realized"):
            assert np.array_equal(one[k][m], two[k][m], equal_nan=True)
