"""Frozen-host feature export on fabricated prompts and the offline tiny hybrid (no data, network or GPU)."""

from __future__ import annotations

import copy
import glob
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lab.farm_voice import extract as ex
from lab.voice_transfer.writer import Engine, frozen_hash
from platokey.hooks import decoder_layers

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)
ALPHABET = [chr(c) for c in range(32, 127)] + ["\n"]


def make_tok(merge_newline=False):
    vocab = {"<pad>": 0, "<unk>": 1, **{c: i + 2 for i, c in enumerate(ALPHABET)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    pattern = Regex(r"\.\n|\n|.") if merge_newline else ""
    t.pre_tokenizer = pre_tokenizers.Split(pattern, behavior="isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>")
    tok.chat_template = TEMPLATE
    return tok


def text_of(tok, ids):
    return "".join(tok.convert_ids_to_tokens(list(ids)))


def prompt(crop="seed cost 20 per plot, matures 3 days after planting, gross 45 per plot at harvest", extra=""):
    return (
        f"Crop: {crop}.\nSituation: 12 days remain after today, cash is 300, 5 plots are free{extra}.\n"
        "Question: How promising is planting the largest affordable batch of this crop now for final cash?\n"
        "Assessment:"
    )


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fabricated(n):
    rows = []
    for i in range(n):
        text = prompt(f"seed cost {10 + i} per plot, matures {2 + i % 5} days after planting, gross {30 + 3 * i}")
        rows.append({"id": sha(text), "prompt": text})
    return rows


@pytest.fixture
def engine(hybrid):
    return Engine(replace(hybrid, revision="tiny"), True)


# ---------------------------------------------------------------------------------------------------- encoding


def test_encode_body_is_line_one_only():
    tok = make_tok()
    text = prompt()
    ids, body = ex.encode(tok, text)
    assert text_of(tok, [ids[i] for i in body]) == text.split("\n")[0]
    assert body == list(range(body[0], body[-1] + 1)) and "\n" not in text_of(tok, [ids[i] for i in body])
    assert text_of(tok, [ids[body[-1] + 1]]) == "\n" and body[-1] < len(ids) - 1
    # The generation prompt of the native non-thinking chat follows the user turn; the last token ends it.
    assert text_of(tok, ids).endswith("<think>\n\n</think>\n\n") and text_of(tok, [ids[-1]]) == "\n"
    # Changing a later line leaves the body tokens and positions unchanged.
    other, again = ex.encode(tok, prompt(extra=", and nothing else"))
    assert again == body and other[: body[-1] + 1] == ids[: body[-1] + 1] and len(other) > len(ids)


@pytest.mark.parametrize(
    "bad",
    [
        "Crop: x\nSituation: y\nQuestion: z",
        "Crop: x\nSituation: y\nQuestion: z\nAssessment:\n",
        "Situation: y\nCrop: x\nQuestion: z\nAssessment:",
        "Crop: \nSituation: y\nQuestion: z\nAssessment:",
        "Crop: x\nSituation: \nQuestion: z\nAssessment:",
    ],
)
def test_encode_rejects_wrong_format(bad):
    with pytest.raises(ValueError):
        ex.encode(make_tok(), bad)


def test_encode_rejects_token_across_the_boundary():
    # A tokenizer that merges ".\n" would carry the next line's boundary into the body pool.
    with pytest.raises(ValueError, match="crosses"):
        ex.encode(make_tok(merge_newline=True), prompt())


def test_encode_caps_without_truncating():
    tok = make_tok()
    short = prompt()
    long = prompt(extra="x" * ex.MAX_TOKENS)
    assert len(ex.encode(tok, short)[0]) < ex.MAX_TOKENS
    with pytest.raises(ValueError, match="input length"):
        ex.encode(tok, long)


def test_rows_must_be_exact_and_unique():
    rows = fabricated(3)
    ex._check_rows(rows)
    for bad in (
        [],
        [{**rows[0], "label": 1}],
        [{"id": "abc", "prompt": rows[0]["prompt"]}],
        [{"id": rows[0]["id"].upper(), "prompt": rows[0]["prompt"]}],
        [{"id": rows[0]["id"], "prompt": 3}],
        [rows[0], {"id": rows[1]["id"], "prompt": rows[0]["prompt"]}],
        [rows[0], rows[0]],
    ):
        with pytest.raises(ValueError):
            ex._check_rows(bad)


# ------------------------------------------------------------------------------------------- tiny hybrid pipeline


def test_fixture_integration_shapes_order_and_cost(engine):
    host = engine.host
    before = frozen_hash(host)
    rows = fabricated(37)
    feats, cost = ex.extract(engine, rows)
    assert feats.dtype == torch.bfloat16 and feats.device.type == "cpu"
    assert feats.shape == (37, 3, 2, host.d_model) and torch.isfinite(feats.float()).all()
    assert cost["calls"] == 3 and cost["prefills"] == 37 and cost["batches"] == 3 and cost["repeat"] is False
    assert cost["tokens"] > 0 and cost["padded"] >= cost["tokens"] and cost["seconds"] >= 0
    assert json.loads(json.dumps(cost)) == cost
    # Input order is restored: reversing the rows reverses the output exactly.
    back, _ = ex.extract(engine, rows[::-1])
    torch.testing.assert_close(back.flip(0).float(), feats.float(), rtol=3e-2, atol=3e-2)
    assert frozen_hash(host) == before


def test_rows_are_independent_of_batch_company(engine):
    seqs = ex._sequences(engine, fabricated(21))
    full, _ = ex._features(engine, seqs)
    for i in (0, 7, 20):
        solo, _ = ex._features(engine, [seqs[i]])
        torch.testing.assert_close(solo[0], full[i], rtol=1e-4, atol=1e-4)
    # Dropping the other rows and permuting them also changes nothing for a given row (right padding is inert).
    perm = [5, 20, 3, 0, 11]
    part, _ = ex._features(engine, [seqs[i] for i in perm])
    torch.testing.assert_close(part, full[perm], rtol=1e-4, atol=1e-4)


def test_repeat_doubles_the_passes_and_matches(engine):
    rows = fabricated(20)
    once, a = ex.extract(engine, rows)
    twice, b = ex.extract(engine, rows, repeat=True)
    assert b["calls"] == 2 * a["calls"] and b["tokens"] == 2 * a["tokens"] and b["prefills"] == 2 * a["prefills"]
    assert b["padded"] == 2 * a["padded"] and b["repeat"] is True
    assert torch.equal(once, twice)


def test_pools_match_an_independent_capture_at_each_layer(engine):
    layers = decoder_layers(engine.host.model)
    seqs = ex._sequences(engine, fabricated(4))
    got, _ = ex._features(engine, seqs)
    for r, (ids, body) in enumerate(seqs):
        taken = {}

        def grab(store, k):
            def hook(_m, _a, out):
                store[k] = out[0] if isinstance(out, tuple) else out

            return hook

        hs = [layers[k].register_forward_hook(grab(taken, k)) for k in range(3)]
        with torch.no_grad():
            engine.host.model(input_ids=torch.tensor([ids]), use_cache=False)
        for h in hs:
            h.remove()
        for slot, k in enumerate(ex.FIXTURE_LAYERS):
            y = taken[k][0].float()
            torch.testing.assert_close(got[r, slot, 0], y[list(body)].mean(0), rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(got[r, slot, 1], y[len(ids) - 1], rtol=1e-4, atol=1e-5)


def test_body_pool_is_causal_and_last_token_is_not(engine):
    """Same prefix through the crop body, different later lines: the body pool cannot move, the last token must."""
    tok = engine.host.tok
    prefix = [2 + k % (len(tok) - 2) for k in hashlib.sha256(b"crop").digest()[:10]]
    body = [3, 4, 5, 6]
    a = prefix + [11, 12, 13, 14, 15, 16]
    b = prefix + [21, 22, 23, 24, 25, 26, 27, 28]
    got, _ = ex._features(engine, [(a, body), (b, body)])
    assert torch.allclose(got[0, :, 0], got[1, :, 0], rtol=1e-4, atol=1e-5)
    assert (got[0, :, 1] - got[1, :, 1]).abs().amax() > 1e-2
    # Control: a pool that reaches past the body into the next line is contaminated by it.
    leaky, _ = ex._features(engine, [(a, body + [len(prefix)]), (b, body + [len(prefix)])])
    assert (leaky[0, :, 0] - leaky[1, :, 0]).abs().amax() > 1e-3


def test_padding_cannot_reach_true_positions(engine):
    ids = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    longer = [9, 8, 7, 6, 5, 4, 3, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    alone, _ = ex._features(engine, [(ids, [1, 2, 3])])
    padded, _ = ex._features(engine, [(ids, [1, 2, 3]), (longer, [1, 2, 3])])
    torch.testing.assert_close(alone[0], padded[0], rtol=1e-4, atol=1e-5)


def test_constant_or_degenerate_features_fail(engine):
    a = ([4, 5, 6, 7, 8, 9, 10, 11], [1, 2])
    with pytest.raises(ValueError, match="constant"):
        ex._features(engine, [a, a])
    with pytest.raises(ValueError):
        ex._features(engine, [([4, 5, 6], [])])
    with pytest.raises(ValueError):
        ex._features(engine, [([4, 5, 6], [2])])  # body may not include the last true token
    with pytest.raises(ValueError):
        ex._features(engine, [])


def test_nonfinite_features_fail(hybrid):
    sick = copy.deepcopy(replace(hybrid, revision="tiny"))
    e = Engine(sick, True)
    embed = sick.model.get_input_embeddings().weight
    with torch.no_grad():
        embed[5] = math.nan
    seqs = [([4, 5, 6, 7, 8, 9], [1, 2]), ([4, 6, 6, 7, 8, 9], [1, 2])]
    with pytest.raises(ValueError):
        ex._features(e, seqs)


def test_call_count_is_verified(engine, monkeypatch):
    real = engine.forward

    def twice(b, fast=None, collect=None):
        real(b, fast, collect)
        return real(b, fast, collect)

    monkeypatch.setattr(engine, "forward", twice)
    with pytest.raises(ValueError):
        ex.extract(engine, fabricated(5))


def test_hooks_are_removed(engine):
    layers = decoder_layers(engine.host.model)
    before = [len(m._forward_hooks) for m in layers]
    ex.extract(engine, fabricated(5))
    assert [len(m._forward_hooks) for m in layers] == before


# --------------------------------------------------------------------------------------- the pinned Qwen tokenizer


def _qwen_tokenizer():
    paths = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/*"))
    if not paths:
        pytest.skip("pinned Qwen tokenizer is not in the local cache")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(paths[0], local_files_only=True)


def test_qwen_tokenizer_boundary_on_fabricated_prompts():
    tok = _qwen_tokenizer()
    for row in fabricated(12):
        ids, body = ex.encode(tok, row["prompt"])
        assert tok.decode([ids[i] for i in body]) == row["prompt"].split("\n")[0]
        assert tok.decode(ids[body[-1] + 1]) == "\n" and len(ids) <= ex.MAX_TOKENS
        assert tok.decode(ids[-5:]).endswith("</think>\n\n")
