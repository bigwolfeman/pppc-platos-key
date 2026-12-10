"""Match token positions across two tokenizers by character offsets.

Two models read the same text. Their tokens differ. A pair of positions (i in A, j in B) is matched when token i of A
and token j of B END at the same character. At a matched pair both models have read exactly the same prefix of the
text, so their states describe the same thing. TransLatent (2612.09098) used this rule.

Pseudocode:

    ends_A = {end_char(t): i for i, t in tokens_A if not special}
    ends_B = {end_char(t): j for j, t in tokens_B if not special}
    pairs  = [(ends_A[c], ends_B[c]) for c in sorted(ends_A & ends_B)]
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Encoded:
    input_ids: torch.Tensor          # [T]
    offsets: list[tuple[int, int]]   # per token (start, end) char offsets; (0, 0) for special tokens

    def __len__(self) -> int:
        return len(self.offsets)


def encode(tok, text: str, add_special_tokens: bool = False, max_len: int | None = None) -> Encoded:
    if not getattr(tok, "is_fast", False):
        raise TypeError("offset matching needs a fast tokenizer (tok.is_fast)")
    enc = tok(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True,
              truncation=max_len is not None, max_length=max_len)
    return Encoded(torch.tensor(enc["input_ids"], dtype=torch.long), [tuple(o) for o in enc["offset_mapping"]])


def end_index(enc: Encoded, char_lo: int = 0, char_hi: int | None = None) -> dict[int, int]:
    """end char -> token index, for non-special tokens whose end lies in [char_lo, char_hi]."""
    out = {}
    for i, (s, e) in enumerate(enc.offsets):
        if s == e:
            continue
        if e < char_lo or (char_hi is not None and e > char_hi):
            continue
        out[e] = i  # if two tokens end at the same char (rare), keep the later one: it has read the most
    return out


def aligned_positions(a: Encoded, b: Encoded, char_lo: int = 0, char_hi: int | None = None) -> torch.Tensor:
    """[K, 2] long tensor of (pos_in_a, pos_in_b), sorted by position."""
    ea, eb = end_index(a, char_lo, char_hi), end_index(b, char_lo, char_hi)
    common = sorted(set(ea) & set(eb))
    if not common:
        return torch.empty(0, 2, dtype=torch.long)
    return torch.tensor([[ea[c], eb[c]] for c in common], dtype=torch.long)


def last_token_in_span(enc: Encoded, char_start: int, char_end: int) -> int:
    """Index of the last token that overlaps [char_start, char_end). Fails loud if none does."""
    idx = [i for i, (s, e) in enumerate(enc.offsets) if s != e and s < char_end and e > char_start]
    if not idx:
        raise ValueError(f"no token overlaps chars [{char_start}, {char_end})")
    return idx[-1]


def tokens_in_span(enc: Encoded, char_start: int, char_end: int) -> list[int]:
    return [i for i, (s, e) in enumerate(enc.offsets) if s != e and s >= char_start and e <= char_end]
