"""State extraction and paired anchor building.

Pseudocode (paired anchors for a frame map between model A at layer la and model B at layer lb):

    for text in anchor_texts:
        ea, eb = encode(A.tok, text), encode(B.tok, text)
        pairs  = aligned_positions(ea, eb)           # same end character
        Sa = state_A(la)[pairs[:,0]];  Sb = state_B(lb)[pairs[:,1]]
        keep at most per_doc random pairs (skip the first skip_first positions: early tokens are atypical)
    X, Y = cat(Sa), cat(Sb)                          # [N, dA], [N, dB]
"""

from __future__ import annotations

import torch

from . import hooks
from .models import Loaded
from .positions import aligned_positions, encode


@torch.no_grad()
def states(m: Loaded, text: str, layers: list[int], max_len: int = 4096) -> tuple[dict[int, torch.Tensor], object]:
    enc = encode(m.tok, text, max_len=max_len)
    if len(enc) == 0:
        raise ValueError("empty encoding")
    cap = hooks.run_capture(m.model, enc.input_ids[None].to(m.device), layers)
    return {l: cap[l][0] for l in layers}, enc


@torch.no_grad()
def paired_anchors_multi(a: Loaded, las: list[int], b: Loaded, lbs: list[int], texts: list[str], per_doc: int = 256,
                         skip_first: int = 8, max_len: int = 2048, seed: int = 0
                         ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Same aligned positions for every layer, so any (la, lb) pair can be fitted from one pass per model."""
    g = torch.Generator().manual_seed(seed)
    xs = {l: [] for l in las}
    ys = {l: [] for l in lbs}
    for text in texts:
        sa, ea = states(a, text, list(las), max_len)
        sb, eb = states(b, text, list(lbs), max_len)
        # only chars both encodings fully covered (truncation may differ)
        hi = min(ea.offsets[-1][1], eb.offsets[-1][1])
        pairs = aligned_positions(ea, eb, char_hi=hi)
        pairs = pairs[(pairs[:, 0] >= skip_first) & (pairs[:, 1] >= skip_first)]
        if len(pairs) == 0:
            continue
        if per_doc and len(pairs) > per_doc:
            pairs = pairs[torch.randperm(len(pairs), generator=g)[:per_doc]]
        for l in las:
            xs[l].append(sa[l][pairs[:, 0].to(sa[l].device)].float().cpu())
        for l in lbs:
            ys[l].append(sb[l][pairs[:, 1].to(sb[l].device)].float().cpu())
    if not xs[las[0]]:
        raise RuntimeError("no aligned positions in any anchor text")
    return {l: torch.cat(v) for l, v in xs.items()}, {l: torch.cat(v) for l, v in ys.items()}


def paired_anchors(a: Loaded, la: int, b: Loaded, lb: int, texts: list[str], **kw) -> tuple[torch.Tensor, torch.Tensor]:
    X, Y = paired_anchors_multi(a, [la], b, [lb], texts, **kw)
    return X[la], Y[lb]


@torch.no_grad()
def pooled_key(m: Loaded, text: str, layer: int, pool: str = "mean", max_len: int = 512) -> torch.Tensor:
    """One vector per text: mean over tokens, or the last token's state."""
    s, _ = states(m, text, [layer], max_len)
    h = s[layer].float()
    return h.mean(0) if pool == "mean" else h[-1]
