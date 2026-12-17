import random

import numpy as np

from lab.deadline import build, learn, score
from lab.voice_transfer.prepare import read


def test_independent_glossary_check():
    check = read(build.HERE / "blind.json")
    roles = [read(build.HERE / f) for f in ("source.json", "holdout.json")]
    keys = [k for d in roles for k, v in d.items() for _ in v]
    random.Random(check["shuffle"]).shuffle(keys)
    assert len(keys) == 192 and check["assignments"] == keys


def test_counterbalance():
    cases, bank = build.generate(False)
    assert len(bank["practice"]) == len(bank["audit"]) == 288
    for v in cases.values():
        q = score.verify(v)
        assert q.shape == (128, 96, 4) and np.all(q.sum(1) == 24) and np.all(q.reshape(32, 4, 96, 4).sum(1) == 1)
        for k in v:
            assert len(set(build.calendar(k["start"]))) == 4
    assert build.calendar("2027-02-05") == ["2027-02-08", "2027-02-09", "2027-02-11", "2027-02-16"]


def test_rank_and_no_audit_vocab():
    rng = np.random.default_rng(8)
    n = 16
    z = rng.normal(size=(n, 3, 4, 12))
    texts = ["request for something " + str(i) for i in range(n)]
    b = {k: learn.vocab(texts, k) for k in ("word", "char")}
    assert "unlikely" not in b["word"]
    v = learn.inputs(z, texts, b)
    r = score.verify(build.generate(True)[0]["practice"], True)
    w = learn.fit(v, r)
    logits = rng.normal(size=(n, 3, 4))
    a = learn.predict(v, w, logits)
    p = learn.predict({k: t[:1] for k, t in v.items()}, w, logits[:1])
    np.testing.assert_allclose(a["semantic"][:, :1], p["semantic"], atol=1e-10)
    assert np.all(a["semantic"].argmax(2) == r.argmax(2))
