"""Local score probes, not a truth signal. See PROTOCOL.md and ../spikes/weak-spans/NOTES.md."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from platokey import hooks


def chat(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@dataclass
class Signal:
    logp: list[float]
    state: torch.Tensor

    @property
    def nll(self):
        return -sum(self.logp) / len(self.logp)


def encode(tok, prefix, span, limit):
    p = tok.encode(prefix, add_special_tokens=False)
    full = tok.encode(prefix + span, add_special_tokens=False)
    if not p or len(full) <= len(p) or full[: len(p)] != p:
        raise ValueError("empty span or token crosses action boundary")
    if len(full) > limit:
        raise ValueError("over budget: never silently truncate an episode")
    return full, len(p)


def measure(host, batch, layer, limit=4096, chunk=32):
    """Teacher-force exact (prefix, action) strings. Capture the last prefix token, before seeing the action.

    Causal LM only. Select logits just for the predicted tokens. Use small chunks of positions for long spans.
    A reconstructed prompt is a replay score, not the provider's generation probability.
    """
    if not batch or chunk < 1 or host.model.training:
        raise ValueError("need frozen eval, a nonempty batch and positive chunk")
    jobs = [encode(host.tok, a, b, limit) for a, b in batch]
    width = max(len(x) - n for x, n in jobs)
    if width * len(batch) > 512:
        raise ValueError("logit budget exceeded; reduce batch or segment the action explicitly")
    pad = host.tok.pad_token_id
    if pad is None:
        raise ValueError("pad token required")
    longest = max(len(x) for x, n in jobs)
    ids = torch.tensor([x + [pad] * (longest - len(x)) for x, n in jobs], device=host.device)
    start = torch.tensor([n for x, n in jobs], device=host.device)
    times = torch.arange(width, device=host.device)
    idx = (start[:, None] + times[None, :]).clamp_max(longest - 1)
    with torch.inference_mode():
        with hooks.capture(host.model, [layer]) as states:
            logits = host.model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=idx - 1).logits
        if logits.shape[:2] != idx.shape or layer not in states:
            raise RuntimeError("misaligned positions")
        pre = states[layer][torch.arange(len(batch), device=host.device), start - 1].float().cpu()
        labels = ids.gather(1, idx)
        scores = []
        for i in range(0, width, chunk):
            z = logits[:, i : i + chunk].float()
            y = labels[:, i : i + chunk]
            scores.append(z.gather(-1, y[..., None]).squeeze(-1) - torch.logsumexp(z, dim=-1))
        logp = torch.cat(scores, dim=1).cpu()
        if not torch.isfinite(logp).all() or not torch.isfinite(pre).all():
            raise ValueError("nonfinite signal")
    return [Signal(logp[i, : len(x) - n].tolist(), pre[i].clone()) for i, (x, n) in enumerate(jobs)]


def unit(x):
    scale = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("bad state")
    return x / scale


def fit_key(states, wrong):
    z = unit(torch.stack(states).float())
    mask = torch.tensor(wrong, dtype=torch.bool)
    if len(z) != len(mask):
        raise ValueError("missing evidence")
    if not mask.any() or mask.all():
        return None
    return unit(z[mask].mean(0)) - unit(z[~mask].mean(0))


def key_scores(key, states):
    if key is None:
        return None
    return (unit(torch.stack(states).float()) @ key).tolist()
