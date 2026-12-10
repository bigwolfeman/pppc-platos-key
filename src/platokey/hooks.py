"""Read and write the residual stream of a Hugging Face decoder (dense or hybrid such as Qwen3.5).

Convention used everywhere in this repo:
    state(l) = the OUTPUT of decoder layer index l (0-based), i.e. the residual stream after l+1 blocks.
    state(-1) is the input embedding (embedding output, before layer 0).

Pseudocode for a write:

    with patch(model, layer=l, fn=f):
        logits = model(ids)            # during the forward, state(l) := f(state(l))
    f only fires on the prefill call (sequence length == expected), so KV-cache decode steps run unpatched.

Pseudocode for an early-exit read:

    with capture(model, layers=[l1, l2], stop_after=max(l1, l2)) as cap:
        model(ids)                     # raises StopForward after the deepest layer; caught here
    cap[l1]  -> [B, T, d]
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable

import torch

_LAYER_PATHS = (
    "model.layers",
    "model.language_model.layers",
    "model.model.layers",
    "language_model.model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
)


class StopForward(Exception):
    """Raised inside a hook to end a forward pass early after the deepest needed layer."""


def _getattr_path(obj, path: str):
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


def decoder_layers(model) -> torch.nn.ModuleList:
    for p in _LAYER_PATHS:
        try:
            layers = _getattr_path(model, p)
        except AttributeError:
            continue
        if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
            return layers
    raise AttributeError(f"cannot find decoder layers on {type(model).__name__}; add its path to hooks._LAYER_PATHS")


def input_embeddings(model) -> torch.nn.Module:
    return model.get_input_embeddings()


def _module_for(model, layer: int) -> torch.nn.Module:
    return input_embeddings(model) if layer == -1 else decoder_layers(model)[layer]


def _split(out):
    """Decoder layers return a tensor (transformers>=5) or a tuple whose first item is the hidden state."""
    if isinstance(out, tuple):
        return out[0], out[1:]
    return out, None


def _join(h, rest):
    return h if rest is None else (h, *rest)


@contextlib.contextmanager
def capture(model, layers: Iterable[int], stop_after: int | None = None, to_cpu: bool = False,
            positions: torch.Tensor | None = None):
    """Capture state(l) for each l. positions ([K] long) keeps only those sequence positions (batch must be 1).
    stop_after ends the forward after that layer (saves compute: a 27B read at 1/3 depth costs 1/3)."""
    cap: dict[int, torch.Tensor] = {}
    handles = []

    def make(l):
        def hook(mod, inp, out):
            h, _ = _split(out)
            x = h.detach()
            if positions is not None:
                if x.shape[0] != 1:
                    raise ValueError("positions capture needs batch size 1")
                x = x[:, positions.to(x.device)]
            cap[l] = x.cpu() if to_cpu else x
            if stop_after is not None and l == stop_after:
                raise StopForward
        return hook

    for l in sorted(set(layers)):
        handles.append(_module_for(model, l).register_forward_hook(make(l)))
    try:
        yield cap
    finally:
        for h in handles:
            h.remove()


def run_capture(model, input_ids: torch.Tensor, layers: Iterable[int], early_exit: bool = True, **kw) -> dict:
    layers = list(layers)
    with torch.no_grad(), capture(model, layers, stop_after=max(layers) if early_exit else None, **kw) as cap:
        try:
            model(input_ids=input_ids, use_cache=False)
        except StopForward:
            pass
    missing = set(layers) - set(cap)
    if missing:
        raise RuntimeError(f"layers {sorted(missing)} were not captured")
    return dict(cap)


@contextlib.contextmanager
def patch(model, layer: int, fn: Callable[[torch.Tensor], torch.Tensor], expect_len: int | None = None):
    """Replace state(layer) with fn(state) during forward passes. If expect_len is set, fire only when the
    sequence length equals it (the prefill), so cached decode steps are left alone."""
    fired = {"n": 0}

    def hook(mod, inp, out):
        h, rest = _split(out)
        if expect_len is not None and h.shape[1] != expect_len:
            return None
        fired["n"] += 1
        new = fn(h)
        if new.shape != h.shape:
            raise ValueError(f"patch fn changed shape {tuple(h.shape)} -> {tuple(new.shape)}")
        return _join(new.to(h.dtype), rest)

    handle = _module_for(model, layer).register_forward_hook(hook)
    try:
        yield fired
    finally:
        handle.remove()


def replace_at(positions: torch.Tensor, values: torch.Tensor, batch_index: int = 0):
    """fn for patch(): state[b, positions] := values ([K, d])."""
    def fn(h):
        h = h.clone()
        h[batch_index, positions.to(h.device)] = values.to(h.device, h.dtype)
        return h
    return fn


def add_at(delta: torch.Tensor, positions: torch.Tensor | None = None, alpha: float = 1.0):
    """fn for patch(): state[:, positions] += alpha * delta. delta is [d] or [K, d]; positions None means all."""
    def fn(h):
        h = h.clone()
        d = (alpha * delta).to(h.device, h.dtype)
        if positions is None:
            h += d
        else:
            h[:, positions.to(h.device)] += d
        return h
    return fn


def layer_types(model) -> list[str]:
    """Per-layer type names, e.g. 'linear_attention' (GatedDeltaNet) or 'full_attention'. Dense models: all attention."""
    cfg = model.config
    cfg = getattr(cfg, "text_config", None) or cfg
    lt = getattr(cfg, "layer_types", None)
    n = len(decoder_layers(model))
    if lt is None:
        return ["full_attention"] * n
    if len(lt) != n:
        raise ValueError(f"config.layer_types has {len(lt)} entries but model has {n} layers")
    return list(lt)


def layer_at_depth(model, frac: float) -> int:
    """Layer index at a relative depth in [0, 1]. 0.5 of a 32-layer model -> layer 15 (output after 16 blocks)."""
    n = len(decoder_layers(model))
    if not 0.0 <= frac <= 1.0:
        raise ValueError("frac must be in [0, 1]")
    return max(0, min(n - 1, round(frac * n) - 1))
