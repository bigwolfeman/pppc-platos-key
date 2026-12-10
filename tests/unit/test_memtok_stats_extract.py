import numpy as np
import torch

from platokey import align, extract, hooks, memtok, scoring, stats
from platokey.positions import aligned_positions, encode


def test_paired_diff_and_auroc():
    r = stats.paired_diff([1, 1, 1, 0] * 50, [0, 0, 1, 0] * 50)
    assert r["above_zero"] and abs(r["mean"] - 0.5) < 1e-9
    r = stats.paired_diff([1, 0] * 50, [0, 1] * 50, clusters=list(range(100)))
    assert not r["above_zero"] and not r["below_zero"]
    assert stats.auroc([2, 3], [0, 1]) == 1.0
    assert stats.auroc([1, 1], [1, 1]) == 0.5


def test_paired_anchors_cross_tokenizer(hybrid, dense):
    texts = ["paris is the capital of france . the cat sat on the mat . rome is in italy ."] * 3
    X, Y = extract.paired_anchors(dense, 1, hybrid, 2, texts, per_doc=0, skip_first=0)
    assert X.shape[0] == Y.shape[0] > 0
    assert X.shape[1] == dense.d_model and Y.shape[1] == hybrid.d_model


def test_identity_transplant_recovers_native_nll(hybrid):
    """Anchor for transplant_loss: host's own states through the identity map give recovery exactly 1."""
    text = "the dog bit the man . paris is the capital of france ."
    ids = encode(hybrid.tok, text).input_ids
    own = hooks.run_capture(hybrid.model, ids[None], [1], early_exit=False)[1][0]
    P = aligned_positions(encode(hybrid.tok, text), encode(hybrid.tok, text))[:, 1]
    m = align.identity_map(hybrid.d_model)
    native = scoring.token_nll(hybrid, ids)
    got = scoring.token_nll(hybrid, ids, (1, hooks.replace_at(P, m(own[P]))))
    assert torch.allclose(native, got, atol=1e-5)


def test_bucket_kl_zero_for_identical_distributions():
    logits = torch.randn(5, 40)
    lp = torch.log_softmax(logits, -1)
    v, i = lp.topk(8, -1)
    assert float(memtok.bucket_kl(logits, i, v)) < 1e-6
    assert float(memtok.bucket_kl(torch.randn(5, 40), i, v)) > 1e-3


def test_memory_fit_lowers_kl(hybrid):
    """Fixed anchor: KL at step 0 is above KL at the last step when the student can match the teacher."""
    torch.manual_seed(0)
    ctx = "paris is the capital of france ."
    tgts = []
    for q, a in [("question : paris is the capital of", "france"), ("question : the cat sat on the", "mat")]:
        pre = encode(hybrid.tok, ctx + " " + q).input_ids
        ans = encode(hybrid.tok, a).input_ids
        logits = hybrid.model(input_ids=torch.cat([pre, ans])[None]).logits[0, len(pre) - 1:-1]
        v, i = torch.log_softmax(logits.float(), -1).topk(8, -1)
        tgts.append(memtok.Target(encode(hybrid.tok, q).input_ids, ans, i, v))
    M, curve = memtok.fit(hybrid, tgts, m=4, steps=60, lr=0.05, batch=2)
    assert M.shape == (4, hybrid.d_model)
    assert curve[-1] < curve[0]
    R = memtok.random_like(M)
    assert np.allclose(R.norm(dim=1).numpy(), M.norm(dim=1).numpy(), atol=1e-4)
