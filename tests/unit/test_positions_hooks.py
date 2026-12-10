"""Positions, hooks and batching on tiny CPU models. The replay-identity tests are the carrier gates: writing a model's
own state back must change nothing (anchor: max |logit diff| = 0 within fp32 tolerance)."""

import torch

from platokey import batching, hooks, scoring
from platokey.positions import aligned_positions, encode, last_token_in_span

TEXT = "paris is the capital of france . the cat sat on the mat ."


def test_alignment_pairs_end_at_same_char(word_tok, char_tok):
    a, b = encode(word_tok, TEXT), encode(char_tok, TEXT)
    P = aligned_positions(a, b)
    assert len(P) == len(TEXT.split())        # every word end is also a char end
    for i, j in P.tolist():
        assert a.offsets[i][1] == b.offsets[j][1]


def test_last_token_in_span(word_tok):
    e = encode(word_tok, TEXT)
    c = TEXT.index("france")
    i = last_token_in_span(e, c, c + len("france"))
    assert TEXT[e.offsets[i][0]:e.offsets[i][1]] == "france"


def test_layer_types_hybrid(hybrid, dense):
    assert hybrid.layer_types() == ["linear_attention"] * 3 + ["full_attention"]
    assert dense.layer_types() == ["full_attention"] * 3


def test_early_exit_capture_equals_full(hybrid):
    ids = encode(hybrid.tok, TEXT).input_ids[None]
    early = hooks.run_capture(hybrid.model, ids, [1], early_exit=True)
    full = hooks.run_capture(hybrid.model, ids, [1, 3], early_exit=False)
    assert torch.equal(early[1], full[1])


def test_self_replay_identity_gate(hybrid, dense):
    for m in (hybrid, dense):
        ids = encode(m.tok, TEXT).input_ids
        base = scoring.next_token_logits(m, ids)
        for layer in (-1, 0, m.n_layers - 2):
            own = hooks.run_capture(m.model, ids[None], [layer], early_exit=False)[layer][0]
            pos = torch.arange(len(ids))
            got = scoring.next_token_logits(m, ids, (layer, hooks.replace_at(pos, own[pos])))
            assert torch.allclose(base, got, atol=1e-5), (m.name, layer)


def test_patch_changes_output_and_fires_on_prefill_only(hybrid):
    ids = encode(hybrid.tok, TEXT).input_ids
    base = scoring.next_token_logits(hybrid, ids)
    noise = torch.randn(len(ids), hybrid.d_model) * 5
    got = scoring.next_token_logits(hybrid, ids, (1, hooks.replace_at(torch.arange(len(ids)), noise)))
    assert not torch.allclose(base, got)
    with hooks.patch(hybrid.model, 1, hooks.add_at(torch.zeros(hybrid.d_model)), expect_len=len(ids)) as fired:
        hybrid.model.generate(input_ids=ids[None], max_new_tokens=3, do_sample=False, pad_token_id=0)
    assert fired["n"] == 1


def test_right_padded_batch_matches_single_rows(hybrid):
    texts = ["paris is the capital of", "the cat sat on the mat . the dog bit the", "rome is in"]
    b = batching.make_batch(hybrid.tok, texts, hybrid.tok.pad_token_id)
    batched = batching.last_logits(hybrid.model, b, "cpu")
    for i, t in enumerate(texts):
        single = scoring.next_token_logits(hybrid, encode(hybrid.tok, t).input_ids)
        assert torch.allclose(batched[i], single, atol=1e-4), t


def test_batched_row_patch_matches_single(hybrid):
    texts = ["paris is the capital of", "berlin is the capital of"]
    b = batching.make_batch(hybrid.tok, texts, hybrid.tok.pad_token_id)
    pos = batching.span_last_positions(b, texts, ["paris", "berlin"])
    vals = torch.randn(2, hybrid.d_model)
    batched = batching.last_logits(hybrid.model, b, "cpu", (1, batching.replace_rows(pos, vals)))
    for i, t in enumerate(texts):
        ids = encode(hybrid.tok, t).input_ids
        single = scoring.next_token_logits(hybrid, ids, (1, hooks.replace_at(pos[i:i + 1], vals[i:i + 1])))
        assert torch.allclose(batched[i], single, atol=1e-4)
