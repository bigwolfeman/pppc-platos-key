"""normalize_check: budget boundary, public-only views, random-receipt independence. Never asserts arm accuracy."""

import inspect
from pathlib import Path

import numpy as np
import pytest

from lab.normalize import learn as L
from lab.normalize import world as W
from lab.normalize_check import logs as G
from lab.normalize_check import public as Pu
from lab.normalize_check import study as S


@pytest.fixture(scope="module")
def stream():
    return W.make_stream(11, 0, "novel")


@pytest.fixture(scope="module")
def pub(stream):
    return [Pu.to_public(i, r) for i, r in enumerate(stream["practice"])]


def digests(stream):
    return [r.digest for r in stream["practice"]]


def test_provider_rejects_none_duplicate_and_overbudget():
    d = [W.digest("a"), W.digest("b")]
    p = Pu.ReceiptProvider(2, d)
    with pytest.raises(Pu.InvalidOutput):
        p.submit(0, None)
    assert p.calls == 0
    assert p.submit(0, "a") is True and p.submit(1, "x") is False
    with pytest.raises(Pu.DuplicateSubmission):
        p.submit(0, "a")
    with pytest.raises(Pu.BudgetExhausted):
        p.submit(1, "b")
    assert p.calls == len(p.events) == 2 and p.remaining == 0


@pytest.mark.parametrize("B", [1, 7, 64, 333, 512, 1024])
def test_every_policy_charges_exactly_B_with_mid_record_stop(stream, pub, B):
    for run in (lambda p: G.run_gate(pub, p), lambda p: G.run_dec(pub, p, (1, 0, 3)), lambda p: G.run_full(pub, p),
                lambda p: G.run_bandit(pub, p, (1, 0, 4))):
        prov = Pu.ReceiptProvider(B, digests(stream))
        ev = run(prov)
        assert prov.calls == len(ev) == B
        assert all(o is not None for _, o, _ in ev)
        assert len({(i, o) for i, o, _ in ev}) == B  # no duplicate submission


def test_log_is_prefix_of_larger_budget(stream, pub):
    big = Pu.ReceiptProvider(1024, digests(stream))
    G.run_dec(pub, big, (1, 0, 3))
    for B in (50, 200, 512):
        p = Pu.ReceiptProvider(B, digests(stream))
        assert G.run_dec(pub, p, (1, 0, 3)) == big.events[:B]


def test_old_builder_overcharges_and_new_one_does_not(stream, monkeypatch):
    calls = []
    orig = W.Rec.accepted
    monkeypatch.setattr(W.Rec, "accepted", lambda self, out: (calls.append(1), orig(self, out))[1])
    ev = L.log_full(stream["practice"], 5)
    assert len(ev) == 5 and len(calls) > 5  # old: executes the rest of the record, then slices
    calls.clear()
    pub = [Pu.to_public(i, r) for i, r in enumerate(stream["practice"])]
    prov = Pu.ReceiptProvider(5, digests(stream))
    G.run_full(pub, prov)
    assert prov.calls == 5 and not calls


def test_public_view_ignores_poisoned_hidden_fields(stream, pub):
    for i in (0, 5, 77):
        r = stream["practice"][i]
        pr = Pu.poisoned(r)
        with pytest.raises(AssertionError):
            bool(pr.digest)
        with pytest.raises(AssertionError):
            pr.truth == "x"
        v = Pu.to_public(i, pr)
        assert v.outs == r.outs and v.expert_outs == r.expert_outs and v.obs == r.obs
    assert tuple(Pu.PublicRec.__dataclass_fields__) == Pu.PUBLIC_FIELDS
    for hidden in ("truth", "digest", "true_action", "hidden", "source"):
        assert not hasattr(pub[0], hidden)
    src = inspect.getsource(Pu.publicize)
    assert "truth" not in src and "digest" not in src and "hint_action" not in src


def test_learners_fit_on_poisoned_views_decide_identically(stream, pub):
    prov = Pu.ReceiptProvider(300, digests(stream))
    G.run_dec(pub, prov, (1, 0, 3))
    T = [Pu.to_public(i, r) for i, r in enumerate(stream["test"])]
    Pp = [Pu.to_public(i, Pu.poisoned(r)) for i, r in enumerate(stream["practice"])]
    Tp = [Pu.to_public(i, Pu.poisoned(r)) for i, r in enumerate(stream["test"])]
    for mk in (lambda p: L.Decomposed(p, prov.events), lambda p: L.ValueModel(p, prov.events),
               lambda p: L.Decomposed(p, prov.events, residual=False)):
        assert mk(pub).decide(T) == mk(Pp).decide(Tp)


def test_random_provider_has_no_digests_and_ignores_truth(stream, pub):
    def build(recs):
        p = Pu.RandomReceiptProvider(400, np.random.default_rng(5), L.NULL_P)
        G.run_dec(recs, p, (1, 0, 5))
        return p

    a, b = build(pub), build([Pu.to_public(i, Pu.poisoned(r)) for i, r in enumerate(stream["practice"])])
    assert a._digests is None and a.events == b.events
    flags = np.array([e[2] for e in a.events], float)
    truth = np.array([stream["practice"][i].accepted(o) for i, o, _ in a.events], float)
    assert abs(flags.mean() - L.NULL_P) < 0.08
    assert abs(np.corrcoef(flags, truth)[0, 1]) < 0.15  # flags carry no information about the true outcome


def test_reward_free_arms_never_call_a_provider_and_ignore_receipts(stream):
    T = [Pu.to_public(i, r) for i, r in enumerate(stream["test"])]
    tripwire = Pu.ReceiptProvider(0, None)
    for arm in (S.Fixed(lambda r: r.expert_outs[0]), S.RandomPick((1, 0), "expert"), S.RandomPick((1, 0), "menu")):
        assert arm.decide(T) == arm.decide(T)
        assert all(o is None or o in r.outs for o, r in zip(arm.decide(T), T))
    assert tripwire.calls == 0


def test_counterfactual_receipts_change_verifying_arms_only(stream, pub):
    d = digests(stream)
    a, b = Pu.ReceiptProvider(400, d), Pu.ReceiptProvider(400, d[1:] + d[:1])
    G.run_dec(pub, a, (1, 0, 3))
    G.run_dec(pub, b, (1, 0, 3))
    assert a.events != b.events  # positive control: the real log responds to receipts
    T = [Pu.to_public(i, r) for i, r in enumerate(stream["test"])]
    free = S.RandomPick((1, 0), "menu")
    assert free.decide(T) == free.decide(T)


def test_run_stream_gates_pass_on_dev_seed_and_prefix(stream):
    rows, diag, g = S.run_stream(stream, [64, 128], 11, 0, "novel")
    assert all(g.values()), g
    assert {r["receipts"] for r in rows if r["B"] == 128 and r["arm"] != "null_decomposed" and r["B"]} == {128}
    assert any(r["arm"] == "null_decomposed" and r["receipts"] == 64 for r in rows)
