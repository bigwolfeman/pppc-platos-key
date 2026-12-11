"""Score exactly three single-token continuations. No decoding, tools or second model."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

from .protocol import LABELS


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path: Path, text: str):
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(text)
    partial.replace(path)


def write_json(path, value):
    atomic(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


class ModelScores:
    def __init__(self, host, max_tokens):
        import torch

        self.host = host
        self.max_tokens = max_tokens
        tok = host.tok
        if tok.pad_token_id is None:
            raise ValueError("need a padding token")
        enc = lambda text: tok.encode(text, add_special_tokens=False)
        choices = [enc(" " + x) for x in LABELS]
        if len({tuple(c) for c in choices}) != 3 or any(len(c) != 1 for c in choices):
            raise ValueError("labels must be distinct single tokens")
        if any(enc("Answer: " + x) != enc("Answer:") + c for x, c in zip(LABELS, choices, strict=True)):
            raise ValueError("label boundary merges with answer cue")
        self.ids = torch.tensor([c[0] for c in choices], device=host.device)
        if host.model.training or any(p.requires_grad for p in host.model.parameters()):
            raise ValueError("use a frozen host in eval mode")

    def __call__(self, texts):
        import torch

        # The last real position is causal. Do not compute full [B,T,248k] vocabulary logits.
        encoded = self.host.tok(texts, add_special_tokens=False)["input_ids"]
        lengths = list(map(len, encoded))
        if min(lengths) < 1 or max(lengths) > self.max_tokens:
            raise ValueError(f"refusing truncation: batch lengths {lengths}, limit {self.max_tokens}")
        padded = [r + [self.host.tok.pad_token_id] * (max(lengths) - len(r)) for r in encoded]
        device = self.host.device
        last = torch.tensor(lengths, device=device)[:, None] - 1
        with torch.inference_mode():
            out = self.host.model(input_ids=torch.tensor(padded, device=device), use_cache=False, logits_to_keep=last)
            if out.logits.shape[:2] != (len(texts), 1):
                raise RuntimeError("need per-row logits_to_keep (tested with transformers 5.27.0)")
            logits = out.logits[:, 0, self.ids].float().cpu().tolist()
        return list(zip(logits, lengths, strict=True))


class CachedScores:
    """One atomic JSON checkpoint per prompt. Cache is private to a sealed output dir."""

    def __init__(self, directory, batch_size, forward):
        self.path = Path(directory) / "scores"
        self.path.mkdir(exist_ok=True)
        self.forward = forward
        self.batch_size = batch_size
        self.fresh = self.tokens = 0
        self.seconds = 0.0

    def __call__(self, prompts):
        values, missing = {}, []
        for p in sorted(set(prompts), key=lambda p: (len(p), p)):
            f = self.path / (digest(p) + ".json")
            if f.exists():
                entry = json.loads(f.read_text())
                if digest([p, entry["scores"]]) != entry["checksum"]:
                    raise ValueError(f"corrupt checkpoint: {f}")
                values[p] = entry["scores"]
            else:
                missing.append(p)
        if missing and self.forward is None:
            raise ValueError("cannot verify: missing saved scores")
        start = time.monotonic()
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i : i + self.batch_size]
            for p, score in zip(batch, self.forward(batch), strict=True):
                logits, tokens = score
                if len(logits) != 3 or not all(map(math.isfinite, logits)) or tokens < 1:
                    raise ValueError("invalid model output")
                write_json(self.path / (digest(p) + ".json"), {"scores": score, "checksum": digest([p, score])})
                values[p] = score
                self.fresh += 1
                self.tokens += tokens
            if i % (8 * self.batch_size) == 0 or i + len(batch) == len(missing):
                print(f"{i + len(batch)}/{len(missing)} new prompts, {time.monotonic() - start:.1f}s", flush=True)
        self.seconds += time.monotonic() - start
        return values
