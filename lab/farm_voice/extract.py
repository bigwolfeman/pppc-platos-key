"""Frozen-host activation export for the Farm prompts: three layers, two causal pools. See PROTOCOL.md.

Home: ``lab/farm_voice``. Prompts come from ``lab.farm_voice.actor`` (four lines: Crop / Situation / Question /
Assessment:). This module only reads them: no label, reward, grade, optimizer or cache. One forward pass per batch
through the unchanged frozen parent (``lab.binding.neural.native``, itself ``Engine.forward`` with no adapter). The
only additions are read-only forward hooks that reduce each layer output to two vectors before it is dropped, so full
activations are never stored.

Pseudocode:
    for each row (id, prompt):                    # prompt = 4 lines, no embedded newlines, no answer tokens
        text = chat(user = prompt, non-thinking, generation prompt)      # native Qwen chat, no truncation, cap 768
        ids, body = encode(tok, prompt)           # body = tokens lying inside line 1 ("Crop: ..."), never "\\n"
    order = rows sorted by (token length, input position); batches of 16; right pad
    for batch in order:
        mask[b, 0] = 1/|body_b| on body tokens;  mask[b, 1] = 0;  mask[b, 2] = one-hot(last true token)
        f, h, z, again = native(e, batch, mask, repeat)       # parent forward, 'again' only when repeat (smoke)
        hooks on decoder layers (7, 15, 23; fixture 0, 1, 2) reduce y to [mask0 @ y, y[last]]
        check: hook values at the native layer equal native's own pooled features
    feature[row] = [layer][body mean (causal: a body token never attends right of itself), last true token]
    restore input order; require finite and non-constant; require calls == batches * (1 + repeat)

Causality: decoder layers are left-to-right, so the state at a body token depends only on tokens up to itself. The
body ends before the first newline, so line 2 and later never enter the body pool. Right padding follows the last
true token and cannot reach a true position. The last-token pool alone reads the whole prompt and the chat suffix.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from lab.binding import neural
from lab.voice_transfer.prepare import render, require
from lab.voice_transfer.writer import Batch
from platokey.hooks import decoder_layers

MAX_TOKENS = 768
BATCH = 16
LAYERS = (7, 15, 23)
FIXTURE_LAYERS = (0, 1, 2)
POOLS = ("crop_body_mean", "last_token")
FIXTURE_BODY = (3, 4, 5)  # token positions of the dummy body in the offline fixture (lab.binding.neural.batch)
LABELS = ("Crop: ", "Situation: ", "Question: ", "Assessment:")
_HEX = re.compile(r"^[0-9a-f]{64}$")


def encode(tok, text: str) -> tuple[list[int], list[int]]:
    """Token ids of the native non-thinking chat for ``text`` and the indices of the crop-body tokens.

    The body is exactly line 1 of ``text``. Every body token must lie inside it, and the body tokens must cover it
    from its first to its last character, so no token carries the next line. Fail loud otherwise or over MAX_TOKENS.
    """
    require(isinstance(text, str), "prompt must be text")
    lines = text.split("\n")
    require(len(lines) == 4 and all(a.startswith(b) for a, b in zip(lines, LABELS, strict=True)), "unexpected format")
    body = lines[0]
    require(all(x[len(k) :].strip() for x, k in zip(lines[:3], LABELS, strict=False)), "empty prompt line")
    rendered = render(tok, text)
    require(rendered.count(text) == 1, "ambiguous prompt position")
    start = rendered.index(text)
    end = start + len(body)
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    spans = enc["offset_mapping"]
    require(0 < len(ids) <= MAX_TOKENS, f"input length {len(ids)} is outside 1..{MAX_TOKENS}")
    pool = [i for i, (a, b) in enumerate(spans) if a < end and b > start and a < b]
    require(pool, "empty crop body")
    require(all(spans[i][0] >= start and spans[i][1] <= end for i in pool), "a token crosses the body boundary")
    require(spans[pool[0]][0] == start and spans[pool[-1]][1] == end, "body is not fully covered")
    require(pool == list(range(pool[0], pool[-1] + 1)), "body tokens are not contiguous")
    require(pool[-1] < len(ids) - 1, "nothing follows the body")
    return ids, pool


def _check_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    require(len(rows) > 0, "no rows")
    for r in rows:
        require(isinstance(r, Mapping) and set(r) == {"id", "prompt"}, "rows must be exactly {id, prompt}")
        require(isinstance(r["id"], str) and _HEX.match(r["id"]) is not None, "id must be sha256 hex")
        require(isinstance(r["prompt"], str), "prompt must be text")
    require(len({r["id"] for r in rows}) == len(rows), "duplicate ids")
    require(len({r["prompt"] for r in rows}) == len(rows), "duplicate prompts: deduplicate within a role first")


def _sequences(e, rows: Sequence[Mapping[str, Any]]) -> list[tuple[list[int], list[int]]]:
    """(ids, body indices) per row. The offline fixture uses the dummy tokens of ``lab.binding.neural.batch``."""
    if not e.fixture:
        return [encode(e.host.tok, r["prompt"]) for r in rows]
    out = []
    for r in rows:
        b, _ = neural.batch(e, [r])
        out.append((b.ids[0, : b.lengths[0]].tolist(), list(FIXTURE_BODY)))
    return out


def _layout(e) -> tuple[int, ...]:
    layers = FIXTURE_LAYERS if e.fixture else LAYERS
    require(len(decoder_layers(e.host.model)) > max(layers), "host has too few decoder layers")
    return layers


def _features(e, seqs: Sequence[tuple[Sequence[int], Sequence[int]]], repeat: bool = False):
    """float32 features ``[n, 3, 2, d]`` in input order and the cost of the passes; see ``extract``."""
    layers = _layout(e)
    n = len(seqs)
    require(n > 0, "no sequences")
    for ids, body in seqs:
        require(0 < len(ids) <= MAX_TOKENS, "invalid token length")
        require(len(body) > 0 and 0 <= min(body) and max(body) < len(ids) - 1 and len(set(body)) == len(body), "body")
    host_layers = decoder_layers(e.host.model)
    d = e.host.d_model
    pad = e.host.tok.pad_token_id
    order = sorted(range(n), key=lambda i: (len(seqs[i][0]), i))
    out = torch.zeros(n, len(layers), 2, d)
    ref = 0 if e.fixture else 1  # the layer that ``native`` itself pools: layer 0 (fixture) or layer 15
    passes = 2 if repeat else 1
    calls0, tokens0 = e.calls, e.tokens
    batches = padded = true = 0
    start = time.monotonic()
    for first in range(0, n, BATCH):
        index = order[first : first + BATCH]
        lengths = [len(seqs[i][0]) for i in index]
        width = max(lengths)
        ids = torch.tensor([list(seqs[i][0]) + [pad] * (width - len(seqs[i][0])) for i in index], device=e.device)
        pool = torch.zeros(len(index), 3, width)
        for r, i in enumerate(index):
            body = list(seqs[i][1])
            pool[r, 0, body] = 1 / len(body)
            pool[r, 2, lengths[r] - 1] = 1
        pool = pool.to(e.device)
        batch = Batch(ids, torch.tensor(lengths, device=e.device)[:, None] - 1, lengths)
        seen: list[list[torch.Tensor]] = [[] for _ in layers]

        def reducer(store, mask):
            def hook(_module, _args, y):
                h = (y[0] if isinstance(y, tuple) else y).float()
                pooled = mask @ h  # [B, 3, d]; rows 0 and 2 are the body mean and the last true token
                store.append(torch.stack([pooled[:, 0], pooled[:, 2]], 1).detach())

            return hook

        handles = [host_layers[layer].register_forward_hook(reducer(seen[k], pool)) for k, layer in enumerate(layers)]
        try:
            f, _, _, _ = neural.native(e, batch, pool, repeat)
        finally:
            for handle in handles:
                handle.remove()
        require(all(len(s) == passes for s in seen), "layer hook did not fire once per forward pass")
        if repeat:
            require(all(torch.equal(s[0], s[1]) for s in seen), "identical input repeat changed a pooled feature")
        got = torch.stack([s[0] for s in seen], 1)  # [B, layers, 2, d]
        mine = got[:, ref]
        for a, b in ((mine[:, 0], f["c"]), (mine[:, 1], f["e"])):
            require(float((a - b).abs().max()) <= 1e-4 * (1 + float(b.abs().max())), "hooks disagree with native pool")
        out[torch.tensor(index)] = got.cpu()
        batches += 1
        padded += width * len(index) * passes
        true += sum(lengths) * passes
    require(e.calls - calls0 == batches * passes, "unexpected number of forward calls")
    require(e.tokens - tokens0 == true, "unexpected token count")
    require(bool(torch.isfinite(out).all()), "nonfinite features")
    require(bool((out.abs().amax(-1) > 0).all()), "an all-zero feature vector")
    if n > 1:
        # A pool may be constant only when its input tokens are: identical crop bodies give identical body means.
        same_body = len({tuple(seqs[i][0][j] for j in seqs[i][1]) for i in range(n)}) == 1
        spread = out.std(0).amax(-1)  # [layers, 2]
        need = torch.ones_like(spread, dtype=torch.bool)
        need[:, 0] = not same_body
        require(bool((spread[need] > 0).all()), "a layer and pool is constant across rows")
    cost = {
        "seconds": round(time.monotonic() - start, 3),
        "tokens": int(true),
        "calls": int(e.calls - calls0),
        "prefills": int(n * passes),
        "padded": int(padded),
        "rows": n,
        "batches": batches,
        "repeat": bool(repeat),
        "layers": list(layers),
        "pools": list(POOLS),
    }
    return out, cost


def extract(e, rows: Sequence[Mapping[str, Any]], repeat: bool = False):
    """Features and cost for ``rows`` = ``[{id, prompt}]``, with ``e`` a ``lab.voice_transfer.writer.Engine``.

    Returns ``(features, cost)``. ``features`` is a CPU bfloat16 tensor ``[n, 3, 2, d_model]`` in input order:
    dim 1 is the layer (7, 15, 23; fixture 0, 1, 2), dim 2 is (crop-body mean, last true token). ``cost`` holds
    ``seconds``, ``tokens`` (true tokens, both passes when ``repeat``), ``calls`` (parent forwards), ``prefills``
    (sequence prefills), ``padded`` (token slots including right padding) and run metadata. ``repeat=True`` is for
    smoke only: it runs each batch twice and requires bit-identical logits and pooled features.
    """
    _check_rows(rows)
    out, cost = _features(e, _sequences(e, rows), repeat)
    require(out.shape[-1] == e.host.d_model and out.shape[0] == len(rows), "unexpected feature shape")
    return out.to(torch.bfloat16), cost
