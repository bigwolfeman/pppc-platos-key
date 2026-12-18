import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lab.portable_rehearsal import capture
from lab.voice_transfer.writer import frozen_hash


def test_real_tiny_hybrid_and_cleanup():
    utils = runpy.run_path(str(Path(__file__).resolve().parents[1] / "conftest.py"))
    model = utils["_hybrid"](32).bfloat16().eval().requires_grad_(False)
    ids = [1, 2, 5, 7]
    head = model.get_output_embeddings()
    orig = capture.parent_hash(model)
    assert orig == frozen_hash(SimpleNamespace(model=model))
    v = capture.last_vector(model, ids, 64, "cpu")
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([ids]),
            use_cache=False,
            logits_to_keep=torch.tensor([[3]]),
            output_hidden_states=True,
        )
    np.testing.assert_array_equal(v, out.hidden_states[-1][0, -1].float().numpy())
    assert not head._forward_pre_hooks
    assert capture.parent_hash(model) == orig
    with pytest.raises(ValueError):
        capture.last_vector(model, ids, 4096, "cpu")
    assert not head._forward_pre_hooks
    with pytest.raises(ValueError):
        capture.last_vector(model.train(), ids, 64, "cpu")


def test_no_ambiguous_text_or_silent_truncation():
    class Stub:
        def apply_chat_template(self, turns, **kw):
            assert len(turns) == 1 and kw == {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
            return turns[0]["content"]

        def __call__(self, prompt, **kw):
            return {"input_ids": [1] * len(prompt)}

    for bad in ("", "  ", "X" * 513, None):
        with pytest.raises(ValueError):
            capture.tokenize(Stub(), bad)
    with pytest.raises(ValueError):
        capture.check_tokenizer(Stub())
