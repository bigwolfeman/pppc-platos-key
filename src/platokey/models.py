"""Model loading. One place for dtype, device, revision pins and the frozen-weights rule."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import hooks


@dataclass
class Loaded:
    name: str
    model: torch.nn.Module
    tok: object
    revision: str | None
    device: torch.device

    @property
    def n_layers(self) -> int:
        return len(hooks.decoder_layers(self.model))

    @property
    def d_model(self) -> int:
        return hooks.input_embeddings(self.model).weight.shape[1]

    def layer_types(self) -> list[str]:
        return hooks.layer_types(self.model)

    def layer_at_depth(self, frac: float) -> int:
        return hooks.layer_at_depth(self.model, frac)

    def pin(self) -> dict:
        return {"name": self.name, "revision": self.revision,
                "commit": getattr(self.model.config, "_commit_hash", None), "n_layers": self.n_layers,
                "d_model": self.d_model, "dtype": str(next(self.model.parameters()).dtype)}


def load(spec, device: str | None = None) -> Loaded:
    """spec: a config node with name (HF id or path), optional revision, dtype, device, attn_implementation.
    Weights are frozen (requires_grad False) and the model is in eval mode. Nothing in this repo trains a host."""
    name = spec["name"]
    dtype = getattr(torch, spec.get("dtype", "bfloat16"))
    dev = torch.device(device or spec.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    kw = {"dtype": dtype, "revision": spec.get("revision")}
    if spec.get("attn_implementation"):
        kw["attn_implementation"] = spec["attn_implementation"]
    model = AutoModelForCausalLM.from_pretrained(name, **kw).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(name, revision=spec.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return Loaded(name, model, tok, spec.get("revision"), dev)


def same_vocab(a: Loaded, b: Loaded) -> bool:
    """True when two tokenizers map every string to the same ids (KL between the two models is then defined)."""
    return a.tok.get_vocab() == b.tok.get_vocab()


def free(*loaded: Loaded) -> None:
    for x in loaded:
        del x.model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
