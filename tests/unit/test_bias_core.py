"""Mechanism tests of lab.bias_stream.core on fabricated vectors: shapes, one-bit access, causality, shadows, bias, resume, math."""

import io

import numpy as np
import pytest

from lab.bias_stream import core
from lab.bias_stream.core import NAMES, NOISE, R, predict, train
from lab.online_date.features import stream_features
from lab.online_date.learners import Bank

IDX = {n: i for i, n in enumerate(NAMES)}
PRE = (20, 60, 100)


def fabricate(t=120, d=24, seed=0, classes=4, sigma=0.35):
    """Four clusters; replica r maps cluster c to action (c + r) % 4, so every replica must learn its own rotation."""
    g = np.random.default_rng(seed)
    centres = g.normal(size=(classes, d)) * 2.0 + 3.0 * g.normal(size=d)  # a large common offset: normalisation matters
    cls = g.integers(0, classes, t)
    x = (centres[cls] + sigma * g.normal(size=(t, d))).astype(np.float32)
    truth = (cls[None, :] + np.arange(R)[:, None]) % 4
    return x, truth, g.random((t, 3)), centres


@pytest.fixture(scope="module")
def run():
    x, truth, u, _ = fabricate()
    snaps, led = train(x, truth, u, PRE)
    return x, truth, u, snaps, led


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_shapes_dtypes_and_numeric_serialisation(run):
    x, truth, _, snaps, led = run
    T, D = x.shape
    assert len(NAMES) == 15 and core.PREFIXES == (64, 192, 384, 616) and NOISE.shape == (R,)
    assert set(snaps) == set(PRE) and set(led) == {"actions", "bits", "charges"}
    assert led["actions"].shape == led["bits"].shape == (15, R, T) and led["charges"].shape == (15, R)
    assert led["actions"].dtype.kind == "i" and led["bits"].dtype.kind == "i" and led["charges"].dtype.kind == "i"
    assert led["actions"].min() >= 0 and led["actions"].max() <= 3 and set(np.unique(led["bits"])) <= {-1, 0, 1}
    s = snaps[PRE[-1]]
    assert s["W"].shape == (13, D, R, 4) and s["b"].shape == (15, R, 4) and s["W"].dtype == s["b"].dtype == np.float32
    assert int(s["n"]) == PRE[-1] and s["mu_sum"].dtype == np.float64 and s["charges"].shape == (15, R)
    buf = io.BytesIO()
    np.savez(buf, **s)  # numeric arrays only: reloading without pickle must work
    buf.seek(0)
    back = dict(np.load(buf, allow_pickle=False))
    assert same(back, s)
    pred = predict(s, x[:7])
    assert pred.shape == (15, R, 7) and pred.min() >= 0 and pred.max() <= 3
    assert np.array_equal(pred[IDX["fixed"]], np.zeros((R, 7), dtype=pred.dtype))
    with pytest.raises(ValueError):
        train(x, truth[:8], np.zeros((T, 3)))
    with pytest.raises(ValueError):
        train(x, truth + 4, np.zeros((T, 3)))
    with pytest.raises(ValueError):
        train(x, truth, np.zeros((T, 3)), prefixes=(T + 1,))


def test_one_bit_poisoning_cannot_change_any_one_receipt_arm():
    """Arms are independent, so for each arm rewrite the truth wherever that arm did not choose it, to another action it also
    did not choose: its one returned bit is unchanged, hence its whole trajectory and weights must be identical."""
    x, truth, u, _ = fabricate(t=300, seed=4)
    snaps, led = train(x, truth, u, (300,))
    for n in ("eps1", "eps316_zero", "sample1", "sample316", "positive", "positive_zero", "context"):
        i = IDX[n]
        a = led["actions"][i]
        poisoned = truth.copy()
        miss = truth != a  # the chosen action was wrong: three unchosen cells remain, the truth is one of them
        other = (a + np.where((truth - a) % 4 == 1, 2, 1)) % 4  # neither a nor the truth, when miss
        poisoned[miss] = other[miss]
        assert (poisoned != truth).sum() > 100 and not (poisoned == a)[miss].any()
        snaps2, led2 = train(x, poisoned, u, (300,))
        assert np.array_equal(led2["actions"][i], a) and np.array_equal(led2["bits"][i], led["bits"][i]), n
        assert np.array_equal(snaps2[300]["b"][i], snaps[300]["b"][i]), n
        if n in core.WIDX:
            assert np.array_equal(snaps2[300]["W"][core.WIDX[n]], snaps[300]["W"][core.WIDX[n]]), n
    # control: full-information supervised does see the label
    assert not np.array_equal(snaps2[300]["W"][core.WIDX["supervised"]], snaps[300]["W"][core.WIDX["supervised"]])


def test_future_perturbations_cannot_change_the_past(run):
    x, truth, u, snaps, led = run
    t0 = 70
    x2, truth2, u2 = x.copy(), truth.copy(), u.copy()
    x2[t0:] = np.random.default_rng(1).normal(size=x2[t0:].shape) * 50
    truth2[:, t0:] = (truth[:, t0:] + 1) % 4
    u2[t0:] = np.random.default_rng(2).random(u2[t0:].shape)
    s2, l2 = train(x2, truth2, u2, PRE)
    assert np.array_equal(l2["actions"][..., :t0], led["actions"][..., :t0])
    assert np.array_equal(l2["bits"][..., :t0], led["bits"][..., :t0])
    assert same(s2[20], snaps[20]) and same(s2[60], snaps[60])
    assert not same(s2[100], snaps[100])  # the perturbation is real
    # normalisation uses only the past: a prefix snapshot's mean equals the mean of exactly those rows
    assert np.allclose(snaps[60]["mu_sum"], x[:60].astype(np.float64).sum(0))


def test_common_flip_one_charge_and_identical_shadow_log(run):
    x, truth, u, _, led = run
    a, b, ch = led["actions"], led["bits"], led["charges"]
    flip = (u[:, 2][None, :] < NOISE[:, None]).astype(np.int8)
    assert flip[:4].sum() == 0 and flip[8:12].sum() == 0 and 0 < flip[4:8].mean() < 0.3
    for n in core.RECEIPT + ("shadow_zero", "shadow_on"):
        assert np.array_equal(b[IDX[n]], (truth == a[IDX[n]]).astype(np.int8) ^ flip), n  # same flip for every arm
    for shadow, source in core.SHADOW_SOURCE.items():
        assert np.array_equal(a[IDX[shadow]], a[IDX[source]]) and np.array_equal(b[IDX[shadow]], b[IDX[source]])
        assert not ch[IDX[shadow]].any()  # a shadow update is not an extra observed outcome
    assert core.SHADOW_SOURCE == {"shadow_zero": "eps1", "shadow_on": "eps1_zero"}
    T = x.shape[0]
    expected = {n: (T if n in core.RECEIPT else 4 * T if n == "supervised" else 0) for n in NAMES}
    for n in NAMES:
        assert np.all(ch[IDX[n]] == expected[n]), n
    # one charge per chosen outcome: charges equal the number of recorded single receipts
    assert np.array_equal(ch[[IDX[n] for n in core.RECEIPT]], (b[[IDX[n] for n in core.RECEIPT]] >= 0).sum(-1))


def test_fixed_and_supervised_costs(run):
    x, truth, u, snaps, led = run
    T = x.shape[0]
    i = IDX["fixed"]
    assert not led["actions"][i].any() and np.all(led["bits"][i] == -1) and not led["charges"][i].any()
    assert not snaps[100]["b"][i].any()  # no observations, no learning
    j = IDX["supervised"]
    assert np.all(led["bits"][j] == -1) and np.all(led["charges"][j] == 4 * T)
    # supervised never sees flips: noisy replicas with the same truth as a clean one learn identically
    tr = truth.copy()
    tr[4], tr[8], tr[12] = tr[0], tr[0], tr[0]
    _, l2 = train(x, tr, u, PRE)
    sup = l2["actions"][j]
    assert np.array_equal(sup[4], sup[0]) and np.array_equal(sup[12], sup[0])
    assert not np.array_equal(
        l2["actions"][IDX["eps1"]][4], l2["actions"][IDX["eps1"]][0]
    )  # control: flips do matter elsewhere


def test_bias_intervention_is_only_a_zeroed_intercept(run):
    x, truth, u, snaps, _ = run
    for n in NAMES:
        if n.endswith("_zero"):
            assert not any(snaps[p]["b"][IDX[n]].any() for p in PRE), n
    for n in ("eps1", "eps316", "sample1", "sample316", "positive", "context", "shadow_on"):
        assert snaps[100]["b"][IDX[n]].any(), n
    # first step: all logits zero, identical choice and bit, so the weight update is identical and only b differs
    u1 = u.copy()
    u1[0, 0] = 0.9
    s, _ = train(x, truth, u1, (1,))
    for on, off in (("eps1", "eps1_zero"), ("eps316", "eps316_zero"), ("positive", "positive_zero")):
        assert np.array_equal(s[1]["W"][core.WIDX[on]], s[1]["W"][core.WIDX[off]])
        assert s[1]["b"][IDX[on]].any() and not s[1]["b"][IDX[off]].any()
    assert np.allclose(np.abs(s[1]["W"][core.WIDX["eps316"]]), 3.16 * np.abs(s[1]["W"][core.WIDX["eps1"]]), rtol=1e-6)


def test_resume_and_read_parity(run):
    x, truth, u, snaps, led = run
    s0 = {k: v.copy() for k, v in snaps[60].items()}
    s2, l2 = train(x, truth, u, PRE, resume=snaps[60])
    assert set(s2) == {100} and same(s2[100], snaps[100]) and same(snaps[60], s0)  # input state untouched
    assert l2["actions"].shape == (15, R, x.shape[0] - 60)
    assert np.array_equal(l2["actions"], led["actions"][..., 60:]) and np.array_equal(l2["bits"], led["bits"][..., 60:])
    assert np.array_equal(l2["charges"], led["charges"])  # cumulative
    # reading: deterministic, no updates, and the same through a save/load round trip
    before = {k: v.copy() for k, v in snaps[100].items()}
    p1, p2 = predict(snaps[100], x), predict(snaps[100], x)
    assert np.array_equal(p1, p2) and same(snaps[100], before)
    buf = io.BytesIO()
    np.savez(buf, **snaps[100])
    buf.seek(0)
    assert np.array_equal(predict(dict(np.load(buf)), x), p1)
    # the greedy reader agrees with a float64 reference of the stored state (away from ties)
    xh = (x - snaps[100]["mu_sum"] / 100).astype(np.float64)
    xh /= np.linalg.norm(xh, axis=1, keepdims=True)
    for n in ("eps1", "sample316_zero", "shadow_on"):
        z = (xh @ snaps[100]["W"][core.WIDX[n]].reshape(x.shape[1], -1).astype(np.float64)).reshape(-1, R, 4)
        z += snaps[100]["b"][IDX[n]]
        top2 = np.sort(z, -1)[..., -2:]
        sure = (top2[..., 1] - top2[..., 0] > 1e-4).T
        assert np.array_equal(p1[IDX[n]][sure], z.argmax(-1).T[sure])
    zc = np.broadcast_to(snaps[100]["b"][IDX["context"]].argmax(-1)[:, None], p1[0].shape)
    assert np.array_equal(p1[IDX["context"]], zc)
    # resume at the last step and at the start
    _, l3 = train(x, truth, u, (120,), resume=snaps[100])
    assert l3["actions"].shape[-1] == 20 and np.array_equal(l3["actions"], led["actions"][..., 100:])


def test_reference_math_matches_online_date_bank():
    """Independent re-derivation of every arm with the existing Bank (update and logits) plus a hand-written actor."""
    x, truth, u, _ = fabricate(t=90, d=16, seed=3)
    snaps, led = train(x, truth, u, (90,))
    X, _ = stream_features(x)
    flip = (u[:, 2][None, :] < NOISE[:, None]).astype(np.int8)
    rules = {"fail": "failure_aware", "pos": "positive_only", "ctx": "context_free", "sup": "supervised"}
    banks = {n: Bank(rules[core.SPEC[n][0]], core.SPEC[n][2], R, 16) for n in NAMES if core.SPEC[n][0] != "none"}
    acts, bits = np.zeros((15, R, 90), dtype=np.int64), np.full((15, R, 90), -1, dtype=np.int8)
    for t in range(90):
        for n, bank in banks.items():
            rule, actor = core.SPEC[n][:2]
            i = IDX[n]
            z = bank.logits(X[t])
            if actor == "eps":  # epsilon policy only: greedy unless u0 < 0.1, then uniform from u1
                a = np.where(u[t, 0] < 0.1, min(int(4 * u[t, 1]), 3), z.argmax(1))
            elif actor == "sample":  # softmax categorical only
                p = np.exp(z - z.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                a = np.minimum((u[t, 0] > np.cumsum(p, 1)).sum(1), 3)
            else:
                src = IDX[core.SHADOW_SOURCE[n]]
                a = acts[src, :, t]
            acts[i, :, t] = a
            if rule == "sup":
                continue
            bits[i, :, t] = (
                bits[IDX[core.SHADOW_SOURCE[n]], :, t] if actor == "log" else (truth[:, t] == a) ^ flip[:, t]
            )
        for n, bank in banks.items():
            i = IDX[n]
            if core.SPEC[n][0] == "sup":
                bank.update_full(X[t], truth[:, t])
            else:
                bank.update(X[t], acts[i, :, t], bits[i, :, t])
            if core.SPEC[n][3]:
                bank.b[:] = 0.0
    assert np.array_equal(led["actions"], acts)
    assert np.array_equal(led["bits"], bits)
    for n, bank in banks.items():
        if n in core.WIDX:
            assert np.array_equal(snaps[90]["W"][core.WIDX[n]], bank.W), n
        assert np.array_equal(snaps[90]["b"][IDX[n]], bank.b), n
    # eps and sample really differ: same step size and bias setting, different actions
    assert not np.array_equal(led["actions"][IDX["eps1"]], led["actions"][IDX["sample1"]])
    assert np.any(led["actions"][IDX["eps1"], :, 1:] != led["actions"][IDX["eps316"], :, 1:])  # step size matters


def test_fabricated_convergence_gate():
    """Positive learning smoke: on separable clusters every learning arm beats chance and the loss falls; a scrambled-label
    control does not (so the gate can fail)."""
    x, truth, u, centres = fabricate(t=616, d=32, seed=5, sigma=0.3)
    snaps, led = train(x, truth, u)
    g = np.random.default_rng(9)
    cls = g.integers(0, 4, 400)
    xe = (centres[cls] + 0.3 * g.normal(size=(400, 32))).astype(np.float32)
    te = (cls[None] + np.arange(R)[:, None]) % 4
    acc = lambda s, n: (predict(s, xe)[IDX[n]] == te).mean()
    for n in ("eps1", "eps1_zero", "eps316", "eps316_zero", "positive", "supervised", "shadow_zero", "shadow_on"):
        assert acc(snaps[616], n) > 0.9, n
        assert acc(snaps[616], n) > acc(snaps[64], n) - 1e-9, n
    assert acc(snaps[616], "sample316") > 0.6
    assert (predict(snaps[616], xe)[IDX["context"]] == te).mean() < 0.4 and acc(snaps[616], "fixed") < 0.4

    # loss of the eps1 learner on fresh rows falls between 64 and 616 arrivals
    def loss(s, n):
        xh = (xe - s["mu_sum"] / int(s["n"])).astype(np.float64)
        xh = (xh / np.linalg.norm(xh, axis=1, keepdims=True)).astype(np.float32)
        z = (xh @ s["W"][core.WIDX[n]].reshape(32, -1)).reshape(-1, R, 4) + s["b"][IDX[n]]
        z = z.astype(np.float64)
        lp = z - z.max(-1, keepdims=True)
        lp -= np.log(np.exp(lp).sum(-1, keepdims=True))
        return -np.take_along_axis(lp, te.T[..., None], -1).mean()

    assert loss(snaps[616], "eps1") < loss(snaps[64], "eps1") < np.log(4)
    # on-policy practice acceptance improves from the first to the last third (clean replicas, first 30 vs last 200)
    ok = led["bits"][IDX["eps1"], :4]
    assert ok[:, -200:].mean() > 0.85 and ok[:, -200:].mean() > ok[:, :30].mean() + 0.1
    bad_truth = np.random.default_rng(1).integers(0, 4, truth.shape)  # label noise only: nothing to learn
    snaps2, _ = train(x, bad_truth, u)
    assert acc(snaps2[616], "eps1") < 0.6
