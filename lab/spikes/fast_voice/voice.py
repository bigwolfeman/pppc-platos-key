"""Fixed-size fast weights and an offline proposal writer. See NOTES.md. Single-threaded eager prefill only."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Receipt:
    # Offline writer input only. None of these fields is needed for a reader checkpoint.
    prefix: tuple[int, ...]
    prior: int
    digest: str


def _hash(meta, *tensors):
    h = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode())
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class Voice:
    """No reference to the host, lookup table, history, KV cache or optimizer is kept on this object."""

    def __init__(self, host, site: str, width: int = 32, seed: int = 0):
        if not host.revision or not site.endswith(".mlp.down_proj"):
            raise ValueError("require a pinned host and one feedforward output projection")
        projection = host.model.get_submodule(site)
        if not isinstance(projection, torch.nn.Linear) or not 0 < width <= projection.in_features:
            raise ValueError("invalid projection or width")
        self.spec = {
            "format": 1,
            "host": host.pin(),
            "site": site,
            "width": width,
            "input": projection.in_features,
            "output": projection.out_features,
        }
        self._check(host)
        self.p = (
            torch.randn(
                width, projection.in_features, generator=torch.Generator().manual_seed(seed), dtype=torch.float32
            )
            / math.sqrt(width)
        ).to(host.device)
        self.fast = torch.zeros(projection.out_features, width, device=host.device, dtype=torch.float32)

    def _check(self, host):
        if host.pin() != self.spec["host"]:
            raise ValueError("base mismatch")
        if host.model.training or any(p.requires_grad for p in host.model.parameters()):
            raise ValueError("host must be frozen and in eval mode")

    def _forward(self, host, ids, fast, collect=None):
        self._check(host)
        if ids.ndim != 1 or ids.dtype != torch.long or ids.numel() == 0:
            raise ValueError("expected one nonempty token prefix")
        n = 0

        def branch(module, args, out):
            nonlocal n
            n += 1
            z = F.linear(args[0].float(), self.p)
            if collect is not None:
                collect.append(z[0].detach())
            return (out.float() + F.linear(z, fast)).to(out.dtype)

        handle = host.model.get_submodule(self.spec["site"]).register_forward_hook(branch)
        try:
            output = host.model(input_ids=ids[None].to(host.device), use_cache=False, logits_to_keep=1)
            scores = output.logits[0, -1].float()
        finally:
            handle.remove()
        if n != 1 or not torch.isfinite(scores).all():
            raise ValueError("invalid prefill")
        return scores

    @torch.no_grad()
    def logits(self, host, ids):
        return self._forward(host, ids, self.fast)

    def _receipt(self, ids, scores):
        prefix = tuple(ids.tolist())
        prior = int(scores.argmax())
        return Receipt(prefix, prior, _hash([self.spec, prefix, prior], self.p, self.fast, scores))

    def observe(self, host, ids):
        return self._receipt(ids, self.logits(host, ids))

    @torch.no_grad()
    def _protect(self, host, protected, g):
        bank = []
        for prefix in protected:
            self._forward(host, prefix, self.fast, bank)
        if not bank:
            return g
        # Tiny diagnostic only: every position of each supplied prefix. This can consume the entire span.
        z = torch.cat(bank).double()
        _, s, vh = torch.linalg.svd(z, full_matrices=False)
        q = vh[s > s.max() * max(z.shape) * torch.finfo(z.dtype).eps]
        return (g.double() - (g.double() @ q.T) @ q).float()

    def propose(self, host, receipt: Receipt, target: int | None, *, verified: bool, protected=(), radius: float = 0.1):
        """Return a quarantined new branch or None. Only use independently verified replacement labels."""
        if verified is not True or target is None:
            return None
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("invalid update radius")
        ids = torch.tensor(receipt.prefix, dtype=torch.long, device=host.device)
        with torch.enable_grad():
            trial = self.fast.detach().clone().requires_grad_(True)
            scores = self._forward(host, ids, trial)
            if self._receipt(ids, scores) != receipt:
                raise ValueError("stale or mismatched receipt")
            if type(target) is not int or not 0 <= target < scores.numel():
                raise ValueError("invalid target")
            if target == receipt.prior:
                return None
            loss = -scores.log_softmax(0)[target]
            (g,) = torch.autograd.grad(loss, trial)
        direction = self._protect(host, protected, g)
        norm = direction.norm()
        if not torch.isfinite(norm) or norm <= 1e-6 * g.norm():
            return None
        # Bounded line search, not authorization to serve. Never commit to the supplied parent or reader.
        with torch.no_grad():
            for i in range(6):
                updated = self.fast - direction * (radius * (0.5**i) / norm)
                after = self._forward(host, ids, updated)
                if -after.log_softmax(0)[target] < loss.detach():
                    proposal = copy.copy(self)
                    proposal.fast = updated
                    return proposal
        return None

    def save(self, path: Path):
        data = {"spec": self.spec, "p": self.p, "fast": self.fast, "checksum": _hash(self.spec, self.p, self.fast)}
        torch.save(data, path)

    @classmethod
    def load(cls, host, path: Path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if set(data) != {"spec", "p", "fast", "checksum"}:
            raise ValueError("unexpected checkpoint fields")
        spec = data["spec"]
        if spec["host"] != host.pin():
            raise ValueError("base mismatch")
        result = cls(host, spec["site"], spec["width"])
        if spec != result.spec or _hash(spec, data["p"], data["fast"]) != data["checksum"]:
            raise ValueError("invalid checkpoint")
        for name in ("p", "fast"):
            t = data[name]
            if t.shape != getattr(result, name).shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError("invalid checkpoint tensor")
            setattr(result, name, t.to(host.device))
        return result
