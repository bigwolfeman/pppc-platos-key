"""Matched interventions before revealing any destination binding. See PROTOCOL.md."""

from __future__ import annotations

import torch

from lab.invariance.render import require
from lab.latent_scope.intervention import padded
from platokey import hooks

from .world import FIELDS, TAIL


def aligned(tok, case):
    enc = lambda x: tok.encode(x, add_special_tokens=False)
    pre, fields, post = case.latent()
    start = len(enc(pre))
    end = len(enc(pre + fields[0] + TAIL))
    seq = [enc(pre + field + TAIL + post) for field in fields]
    for s, field in zip(seq, fields, strict=True):
        require(s[:start] == enc(pre) and s[:end] == enc(pre + field + TAIL), "cue or mapping boundary merged")
        require(len(enc(pre + field)) == start + 3 and s[start + 3 :] == seq[0][start + 3 :], "unaligned case")
        require(end > start + 7 and len(s) <= 512, "bad span")
    return seq, start, end


def intervene(host, rows, starts, ends, labels, layer=7):
    """[case][neutral,correct,incorrect][token]. Same row geometry on every pass."""
    device = host.device
    ids, last = padded(host, [case[0] for case in rows])
    other = [padded(host, [case[j] for case in rows])[0] for j in (1, 2)]
    start = torch.tensor(starts, device=device)[:, None]
    end = torch.tensor(ends, device=device)[:, None]
    pos = torch.arange(ids.size(1), device=device)[None, :]
    require(
        all(
            a.shape == ids.shape
            and torch.equal(
                a.masked_fill((start <= pos) & (pos < start + 3), 0),
                ids.masked_fill((start <= pos) & (pos < start + 3), 0),
            )
            for a in other
        ),
        "input difference beyond cue",
    )

    def forward(inputs):
        return host.model(input_ids=inputs, logits_to_keep=last[:, None], use_cache=False).logits[:, 0]

    def replace(h, at, mask):
        with hooks.patch(
            host.model, at, lambda old: torch.where(mask[:, :, None], h, old), expect_len=ids.size(1)
        ) as fired:
            result = forward(ids)
        require(fired["n"] == 1, "missed or repeated patch")
        return result

    def small(output):
        z = output[:, labels].float()
        require(bool(torch.isfinite(z).all()), "nonfinite patch scores")
        return z.tolist()

    out = {}
    full = (start <= pos) & (pos < end)
    tail = (end - 4 <= pos) & (pos < end)
    with torch.inference_mode():
        for kind, inputs in zip(FIELDS, [ids, *other], strict=True):
            with hooks.capture(host.model, [-1, layer]) as states:
                raw = forward(inputs)
            require(
                set(states) == {-1, layer} and all(bool(torch.isfinite(h).all()) for h in states.values()),
                "bad capture",
            )
            out[kind] = small(raw)
            if kind == "neutral":
                require(torch.equal(raw, replace(states[layer], layer, full)), "self replay failed")
            else:
                require(torch.equal(raw, replace(states[-1], -1, full)), "embedding replay failed")
                out[kind + "_span"] = small(replace(states[layer], layer, full))
                out[kind + "_tail"] = small(replace(states[layer], layer, tail))
    return [{k: v[i] for k, v in out.items()} for i in range(len(rows))]


def measure(host, cases, labels):
    from lab.decision_replay.scorer import digest

    seq = [aligned(host.tok, q) for q in cases]
    data = []
    for offset in range(0, len(seq), 16):
        batch = seq[offset : offset + 16]
        xs, begin, end = zip(*batch, strict=True)
        logits = intervene(host, xs, begin, end, labels)
        for i, z in enumerate(logits):
            data.append(
                {
                    **cases[offset + i].record(),
                    "logits": z,
                    "start": begin[i],
                    "end": end[i],
                    "tokens": len(xs[i][0]),
                    "ids_sha256": digest(xs[i]),
                }
            )
    return data
