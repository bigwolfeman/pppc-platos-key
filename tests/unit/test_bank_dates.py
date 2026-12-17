import numpy as np

from lab.bank_dates import build, learn, score
from lab.deadline import learn as dense
from lab.decision_replay.scorer import digest
from lab.voice_transfer.prepare import read


def test_bank_smoke():
    items, bank = build.generate(True, None)
    lock = read(build.HERE / "lock.json")
    assert digest(bank) == lock["smoke"]["bank"]
    assert lock["capture"]["encoding"]["practice"]["n"] == 2464 and lock["capture"]["encoding"]["audit"]["n"] == 6158
    y = score.receipts(items["practice"], True)
    assert y.shape == (8, 32, 4) and np.all(y.sum(1) == 8)


def test_sparse_equivalence():
    train = ["I paid twice", "Refund please", "Need a payment receipt", "paid for two orders", "my refund is missing"]
    test = ["Refund for two items", "Missing an order", "paid receipt"]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 3, 4, 8))
    z = rng.normal(size=(3, 3, 4, 8))
    grams = dict(learn.grams(x[:, :2], train, z[:, :2], test))
    books = {k: dense.vocab(train, k) for k in ("word", "char")}
    a = dense.inputs(x, train, books)
    b = dense.inputs(z, test, books)
    for k in ("head", "word", "char", "lexical"):
        mu = a[k].mean(0)
        t = dense.unit(a[k] - mu)
        q = dense.unit(b[k] - mu)
        np.testing.assert_allclose(grams[k][0], t @ t.T, atol=1.0e-12)
        np.testing.assert_allclose(grams[k][1], q @ t.T, atol=1.0e-12)


def test_counterbalance_real_scale():
    cases = [{"intent": j, "start": "2028-02-07"} for j in range(77)]
    t = score.receipts(cases, False)
    assert t.shape == (128, 77, 4)
    assert np.all(t.sum(0) == 32)
    assert np.all(t.sum(1).max(1) == 20)
