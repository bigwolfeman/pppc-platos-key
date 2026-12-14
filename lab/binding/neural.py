"""Matched internal-layer comparison and a separate structured, task-specific neural interface."""

from __future__ import annotations

import hashlib
import time

import torch

from lab.voice_transfer.prepare import require
from lab.voice_transfer.writer import Batch, tensor_hash
from platokey.hooks import decoder_layers

from . import bridge
from .data import PAD, encode

LINEAR = ("linear_ce", "linear_diff", "linear_swap")
BOUND = ("cold_ce", "cold_diff", "warm_ce", "warm_diff", "warm_swap")


def batch(engine, rows, note=False):
    texts = [r["note" if note else "prompt"] for r in rows]
    tok = engine.host.tok
    if engine.fixture:
        arr = [
            (
                [2 + k % (len(tok) - 2) for k in hashlib.sha256(s.encode()).digest()[: 12 + len(s) % 3]],
                [[0, 1], [3, 4, 5], [7, 8, 9]],
            )
            for s in texts
        ]
        limit = 16
    else:
        arr = [encode(tok, t, not note) for t in texts]
        limit = PAD
    lengths = [len(ids) for ids, _ in arr]
    padded = [ids + [tok.pad_token_id] * (limit - len(ids)) for ids, _ in arr]
    device = engine.device
    mask = torch.zeros(len(arr), 3, limit)
    if not note:
        for i, (_, pools) in enumerate(arr):
            for j, pool in enumerate(pools):
                mask[i, j, pool] = 1 / len(pool)
    b = Batch(torch.tensor(padded, device=device), torch.tensor(lengths, device=device)[:, None] - 1, lengths)
    return b, mask.to(device)


def unroll(rows, n):
    families = sorted({r["family"] for r in rows})
    require(len(families) % 2 == 0, "paired batches")
    require([r["family"] for r in rows] == [f for f in families for _ in range(2 * n)], "incorrect stream grouping")
    for start in range(0, len(rows), 4 * n):
        yield rows[start : start + 4 * n]


def values(logits, engine):
    out = logits[:, engine.labels]
    require(torch.isfinite(out).all(), "nonfinite margin")
    return out


def difference(z):
    return z[..., 1] - z[..., 0]


def swapped(y):
    return y.flip(-1)


def label_tensor(rows, n, device):
    return torch.tensor([r["gold"] for r in rows], device=device).reshape(-1, n, 2)


def emit(engine, h, r):
    # Exactly the pre-vocabulary hidden state, not a decoded action. Re-evaluate the frozen vocabulary head.
    head = engine.host.model.get_output_embeddings()
    w = head.weight[engine.labels].float()
    v = w[1] - w[0]
    edited = h.float() + r.reshape(-1, 1) * (v / v.square().sum())
    return head(edited.to(h.dtype)[:, None, :])[:, 0].float()


@torch.no_grad()
def native(engine, b, pool, repeat=False):
    layer = decoder_layers(engine.host.model)[0 if engine.fixture else 15]
    head = engine.host.model.get_output_embeddings()
    cached = {}

    def store(_m, _x, out):
        y = out[0] if isinstance(out, tuple) else out
        cached["features"] = pool @ y.float()

    def final(_m, x):
        cached["h"] = x[0][:, 0].detach()

    a = layer.register_forward_hook(store)
    d = head.register_forward_pre_hook(final)
    try:
        z = engine.forward(b)
    finally:
        a.remove()
        d.remove()
    features = cached["features"]
    h = cached["h"]
    require(len(features) == len(b.lengths) and h.shape[0] == len(b.lengths), "incorrect capture")
    f = {"c": features[:, 0], "e": features[:, 2] - features[:, 1], "m": difference(values(z, engine))}
    require(torch.equal(emit(engine, h, torch.zeros_like(f["m"])), z), "zero branch differs")
    repeated = None
    if repeat:
        repeated = engine.forward(b)
        require(torch.equal(repeated, z), "identical input repeat mismatch")
    return f, h, z, repeated


def shape(f, n):
    return {k: v.reshape(-1, n, 2, *v.shape[1:]) for k, v in f.items()}


def capture(engine, rows, n):
    groups = []
    for pack in unroll(rows, n):
        b, p = batch(engine, pack)
        x, _, _, _ = native(engine, b, p)
        groups.append(x)
    features = shape({k: torch.cat([g[k] for g in groups]) for k in groups[0]}, n)
    features["y"] = label_tensor(rows, n, engine.device)
    return features


def linear_fit(engine, b, y, key):
    fast = engine.fresh(len(y))
    curve = []
    for step in range(9):
        trial = fast.detach().requires_grad_(True)
        z = engine.forward(b, trial.repeat_interleave(12, dim=0))
        m = difference(values(z, engine)).view_as(y)
        per = bridge.loss(m, swapped(y) if key == "linear_swap" else y, key != "linear_ce")
        curve.append(per.detach().tolist())
        if step == 8:
            break
        (grad,) = torch.autograd.grad(per.sum(), trial)
        norm = grad.flatten(1).norm(dim=1)
        require(torch.isfinite(norm).all(), "gradient")
        fast = fast - 0.025 * grad / norm.clamp_min(1e-20)[:, None, None]
    require(torch.isfinite(fast).all() and fast.flatten(1).norm(dim=1).max() <= 0.2001, "update bound")
    return fast.detach(), curve


def train(engine, rows, cold, warm):
    start = time.monotonic()
    mats = {k: [] for k in (*LINEAR, *BOUND)}
    metrics = []
    for pack in unroll(rows, 6):
        b, p = batch(engine, pack)
        x, h, native_scores, _ = native(engine, b, p)
        f = shape(x, 6)
        y = label_tensor(pack, 6, engine.device)
        require(torch.equal(native_scores, engine.forward(b, engine.fresh(len(pack)))), "zero linear delta differs")
        logs = {}
        for k in LINEAR:
            fast, curve = linear_fit(engine, b, y, k)
            mats[k].append(fast)
            logs[k] = curve
        for k in BOUND:
            params = cold if k.startswith("cold") else warm
            target = swapped(y) if k == "warm_swap" else y
            matrix = bridge.adapt({**f, "y": target}, params, not k.endswith("_ce")).detach()
            require(matrix.shape == (len(y), 32, 32) and torch.isfinite(matrix).all(), "fast state")
            mats[k].append(matrix)
            r = bridge.read(f, params, matrix)
            actual = difference(values(emit(engine, h, r), engine)).view_as(y)
            logs[k] = [bridge.loss(m, target, not k.endswith("_ce")).tolist() for m in (f["m"], actual)]
        metrics.append(logs)
        print("trained", pack[0]["family"], round(time.monotonic() - start, 1), flush=True)
    return {k: torch.cat(v) for k, v in mats.items()}, metrics


@torch.no_grad()
def evaluate(engine, rows, cold, warm, mats, n, diagnostic=False):
    scores = []
    fingerprints = []
    start = time.monotonic()
    for step, pack in enumerate(unroll(rows, n)):
        b, p = batch(engine, pack)
        x, h, z, again = native(engine, b, p, True)
        f = shape(x, n)
        records = {"native": engine.scores(b, z), "repeat": engine.scores(b, again)}
        deltas = {}
        checks = {}
        for k in (*LINEAR, *BOUND):
            state = mats[k][2 * step : 2 * step + 2]
            if k in LINEAR:
                out = engine.forward(b, state.repeat_interleave(2 * n, dim=0))
            else:
                params = cold if k.startswith("cold") else warm
                r = bridge.read(f, params, state)
                require(torch.isfinite(r).all(), "bad bridge read")
                out = emit(engine, h, r)
                deltas[k] = r.flatten().tolist()
            records[k] = engine.scores(b, out)
            if diagnostic:
                checks[k] = tensor_hash(out)
        fingerprints.append(checks)
        scores.extend(
            {
                "id": row["id"],
                "scores": {k: v[i] for k, v in records.items()},
                "ideal": {k: v[i] for k, v in deltas.items()},
            }
            for i, row in enumerate(pack)
        )
    print("read", len(rows), round(time.monotonic() - start, 1), flush=True)
    return scores, fingerprints


@torch.no_grad()
def reference(engine, rows):
    scores = []
    for pack in unroll(rows, 8):
        b, _ = batch(engine, pack, True)
        z = engine.scores(b, engine.forward(b))
        scores.extend({"id": r["id"], "note": s} for r, s in zip(pack, z, strict=True))
    return scores
