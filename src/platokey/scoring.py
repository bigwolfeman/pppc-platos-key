"""Scoring helpers that work with or without a residual patch active.

All functions take an optional `patch_spec = (layer, fn)`; the patch fires on the prefill only.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F

from . import hooks
from .models import Loaded

LETTERS = ["A", "B", "C", "D", "E", "F"]


def _ctx(m: Loaded, patch_spec, expect_len):
    if patch_spec is None:
        return contextlib.nullcontext()
    layer, fn = patch_spec
    return hooks.patch(m.model, layer, fn, expect_len=expect_len)


@torch.no_grad()
def next_token_logits(m: Loaded, ids: torch.Tensor, patch_spec=None) -> torch.Tensor:
    ids = ids.to(m.device)[None] if ids.ndim == 1 else ids.to(m.device)
    with _ctx(m, patch_spec, ids.shape[1]):
        out = m.model(input_ids=ids, use_cache=False, logits_to_keep=1)
    return out.logits[0, -1].float()


@torch.no_grad()
def token_nll(m: Loaded, ids: torch.Tensor, patch_spec=None, start: int = 1) -> torch.Tensor:
    """Per-token NLL (nats) of ids[t] given ids[:t], for t >= start. Returns [T - start]."""
    ids = ids.to(m.device)[None] if ids.ndim == 1 else ids.to(m.device)
    with _ctx(m, patch_spec, ids.shape[1]):
        logits = m.model(input_ids=ids, use_cache=False).logits[0].float()
    lp = F.log_softmax(logits[start - 1:-1], -1)
    return -lp.gather(1, ids[0, start:, None]).squeeze(1)


@torch.no_grad()
def option_scores(m: Loaded, prompt_ids: torch.Tensor, option_token_ids: list[int], patch_spec=None) -> torch.Tensor:
    """Log-probs of single-token options (e.g. ' A', ' B', ...) after the prompt. MCQ anchor: 1/len(options)."""
    logits = next_token_logits(m, prompt_ids, patch_spec)
    return F.log_softmax(logits, -1)[option_token_ids]


@torch.no_grad()
def greedy(m: Loaded, prompt_ids: torch.Tensor, max_new_tokens: int = 32, patch_spec=None,
           inputs_embeds: torch.Tensor | None = None) -> str:
    ids = prompt_ids.to(m.device)[None]
    kw = {"input_ids": ids} if inputs_embeds is None else {"inputs_embeds": inputs_embeds.to(m.device)[None]}
    plen = ids.shape[1] if inputs_embeds is None else inputs_embeds.shape[0]
    with _ctx(m, patch_spec, plen):
        out = m.model.generate(**kw, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=m.tok.pad_token_id)
    gen = out[0, plen:] if inputs_embeds is None else out[0]
    return m.tok.decode(gen, skip_special_tokens=True)


def bits_per_byte(total_nll_nats: float, n_bytes: int) -> float:
    """Tokenizer-independent loss, for comparing models with different vocabularies."""
    return total_nll_nats / math.log(2) / max(1, n_bytes)


def single_token_ids(tok, strings: list[str]) -> list[int]:
    ids = []
    for s in strings:
        t = tok(s, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"option {s!r} is {len(t)} tokens for {type(tok).__name__}; pick single-token options")
        ids.append(t[0])
    return ids
