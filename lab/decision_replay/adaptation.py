"""Conditional D4/D5 mechanics, not a training launcher. See DESIGN.md.

One fresh unpadded prefix and one verified action token per call. One active hook at
most, single-threaded eager execution, no KV reuse or gradient checkpointing.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from platokey import hooks


class Intervention(nn.Module):
    """A removable projection delta or last-position residual. Never register host weights."""

    def __init__(self, host, scope: str, evidence_hash: str, site: str | int, rank=4, seed=0):
        super().__init__()
        if not scope or not evidence_hash or not host.revision or rank <= 0:
            raise ValueError("need scope, evidence, host revision and positive rank")
        if isinstance(site, int):
            if not 0 <= site < host.n_layers:
                raise ValueError("invalid decoder layer")
            din = dout = host.d_model
        else:
            proj = host.model.get_submodule(site)
            if not isinstance(proj, nn.Linear):
                raise TypeError("expected one linear projection")
            din, dout = proj.in_features, proj.out_features
        self.spec = {
            "host": host.name,
            "revision": host.revision,
            "scope": scope,
            "evidence": evidence_hash,
            "site": site,
            "rank": rank,
            "din": din,
            "dout": dout,
        }
        init = torch.randn(rank, din, generator=torch.Generator().manual_seed(seed)) / math.sqrt(din)
        self.a = nn.Parameter(init.to(host.device))
        self.b = nn.Parameter(torch.zeros(dout, rank, device=host.device, dtype=torch.float32))

    def forward(self, x):
        return F.linear(F.linear(x.float(), self.a), self.b)

    def logits(self, host, ids, scope, enabled=True):
        if host.name != self.spec["host"] or host.revision != self.spec["revision"]:
            raise ValueError("base mismatch")
        if host.model.training or any(p.requires_grad for p in host.model.parameters()):
            raise ValueError("expected frozen, eval-mode base")
        if ids.ndim != 1 or not ids.numel():
            raise ValueError("one complete unpadded prefix required")

        def prefill():
            return (
                host.model(input_ids=ids[None].to(host.device), use_cache=False, logits_to_keep=1).logits[0, -1].float()
            )

        if not enabled or scope != self.spec["scope"]:
            return prefill()
        site = self.spec["site"]
        if isinstance(site, int):

            def residual(h):
                z = h[:, -1:].float()
                delta = self(z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6))
                return torch.cat((h[:, :-1], (z + delta).to(h.dtype)), dim=1)

            with hooks.patch(host.model, site, residual, expect_len=ids.numel()) as fired:
                result = prefill()
            calls = fired["n"]
        else:
            calls = 0

            def projection(module, args, output):
                nonlocal calls
                calls += 1
                return output + self(args[0]).to(output.dtype)

            handle = host.model.get_submodule(site).register_forward_hook(projection)
            try:
                result = prefill()
            finally:
                handle.remove()
        if calls != 1:
            raise RuntimeError(f"intervention fired {calls} times")
        return result

    def update(self, host, ids, token, optimizer):
        if {id(p) for g in optimizer.param_groups for p in g["params"]} != {id(p) for p in self.parameters()}:
            raise ValueError("optimizer must target this sidecar alone")
        optimizer.zero_grad(set_to_none=True)
        logits = self.logits(host, ids, self.spec["scope"])
        loss = F.cross_entropy(logits[None], torch.tensor([token], device=logits.device))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return loss.item()

    def save(self, path: Path, optimizer, step):
        tmp = path.with_suffix(".tmp")
        torch.save(
            {"spec": self.spec, "factors": self.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, tmp
        )
        tmp.replace(path)

    def restore(self, path: Path, optimizer):
        checkpoint = torch.load(path, map_location=self.a.device, weights_only=True)
        if checkpoint["spec"] != self.spec:
            raise ValueError("incompatible base, scope, evidence or site")
        self.load_state_dict(checkpoint["factors"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        return checkpoint["step"]
