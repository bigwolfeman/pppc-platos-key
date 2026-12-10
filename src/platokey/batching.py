"""Right-padded batches with per-row positions, and a per-row residual write.

Causal models (attention and GatedDeltaNet alike) never let a pad token AFTER position t change the state at t,
so right padding plus reading each row at its own last real index is exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import hooks
from .positions import Encoded, encode, last_token_in_span


@dataclass
class Batch:
    ids: torch.Tensor        # [B, T] right padded
    mask: torch.Tensor       # [B, T]
    last: torch.Tensor       # [B] index of the last real token
    encs: list[Encoded]


def make_batch(tok, texts: list[str], pad_id: int, max_len: int | None = None) -> Batch:
    encs = [encode(tok, t, max_len=max_len) for t in texts]
    T = max(len(e) for e in encs)
    ids = torch.full((len(encs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(encs), T), dtype=torch.long)
    for i, e in enumerate(encs):
        ids[i, : len(e)] = e.input_ids
        mask[i, : len(e)] = 1
    last = torch.tensor([len(e) - 1 for e in encs], dtype=torch.long)
    return Batch(ids, mask, last, encs)


def span_last_positions(b: Batch, texts: list[str], spans: list[str]) -> torch.Tensor:
    """Per row, the last token of the LAST occurrence of spans[i] in texts[i]."""
    out = []
    for e, t, s in zip(b.encs, texts, spans):
        c = t.rfind(s)
        if c < 0:
            raise ValueError(f"span {s!r} not in text")
        out.append(last_token_in_span(e, c, c + len(s)))
    return torch.tensor(out, dtype=torch.long)


def replace_rows(positions: torch.Tensor, values: torch.Tensor):
    """fn for hooks.patch(): state[i, positions[i]] := values[i]."""
    def fn(h):
        h = h.clone()
        r = torch.arange(h.shape[0], device=h.device)
        h[r, positions.to(h.device)] = values.to(h.device, h.dtype)
        return h
    return fn


@torch.no_grad()
def last_logits(model, b: Batch, device, patch_spec=None) -> torch.Tensor:
    """[B, V] float logits at each row's last real token, optionally with (layer, fn) patched on this forward."""
    ids, mask = b.ids.to(device), b.mask.to(device)
    if patch_spec is None:
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    else:
        layer, fn = patch_spec
        with hooks.patch(model, layer, fn, expect_len=ids.shape[1]):
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    return out.logits[torch.arange(ids.shape[0], device=device), b.last.to(device)].float()


@torch.no_grad()
def capture_rows(model, b: Batch, layers: list[int], positions: torch.Tensor, device) -> dict[int, torch.Tensor]:
    """state(l)[i, positions[i]] for each layer, with early exit after the deepest layer. Returns {l: [B, d]}."""
    ids, mask = b.ids.to(device), b.mask.to(device)
    with hooks.capture(model, layers, stop_after=max(layers)) as cap:
        try:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        except hooks.StopForward:
            pass
    r = torch.arange(ids.shape[0], device=device)
    return {l: cap[l][r, positions.to(device)].float() for l in layers}
