"""Factor width and view changes without changing the host, addressing or optimization. See PROTOCOL.md."""

from __future__ import annotations

import time

import torch
from torch.nn import functional as F

from lab.binding.neural import batch, emit, native, shape, unroll, values
from lab.decision_replay.scorer import digest
from lab.voice_transfer.prepare import require
from lab.voice_transfer.writer import tensor_hash
from platokey.hooks import decoder_layers

from .cases import SIGNS, views

KEYS = ("learned", "random", "full", "sham", "views", "views32", "depth", "swapped")


def unit(x):
    return F.normalize(x.float(), dim=-1)


def fuse(e, mid, params):
    """Return unit features. e[j] is always computed from the temporary East minus North."""
    require(len(e) == 7 and len(mid) == 2, "missing perspectives")
    aligned = unit(torch.stack([unit(e[i]) * SIGNS[i] for i in range(4)]).mean(0))
    result = {
        "full": unit(e[0]),
        "sham": unit(torch.stack([unit(e[i]) for i in (0, 4, 5, 6)]).mean(0)),
        "depth": unit(unit(e[0]) + unit(mid[0]) + unit(mid[1])),
        "views": aligned,
        "swapped": aligned,
        "learned": unit(e[0] @ params["warm"]["E"].T),
        "random": unit(e[0] @ params["cold"]["E"].T),
        "views32": unit(aligned @ params["warm"]["E"].T),
    }
    return result


def evidence(pool, x):
    y = pool @ x.float()
    return y[:, 2] - y[:, 1]


@torch.no_grad()
def extract(engine, rows, n, params):
    parts = []
    scores = []
    repeat = []
    hidden = []
    aligned_logits = []
    views_log = []
    start = time.monotonic()
    early, late = (1, 2) if engine.fixture else (7, 23)
    layers = decoder_layers(engine.host.model)
    for pack in unroll(rows, n):
        layouts = [views(r["prompt"]) for r in pack]
        bank = []
        margins = []
        mid = {}
        for j in range(7):
            b, pool = batch(engine, [{"prompt": layout[j]} for layout in layouts])
            if j == 0:

                def hook(idx, pool=pool, mid=mid):
                    def read(_m, _x, y):
                        mid[idx] = evidence(pool, y[0] if isinstance(y, tuple) else y)

                    return read

                handles = [layers[i].register_forward_hook(hook(i)) for i in (early, late)]
                try:
                    x, h, z, again = native(engine, b, pool, True)
                finally:
                    for handle in handles:
                        handle.remove()
                c = unit((x["c"] - params["warm"]["mu"]) @ params["warm"]["C"].T)
                scores.extend(engine.scores(b, z))
                repeat.extend(engine.scores(b, again))
                hidden.append(h)
                bank.append(x["e"])
                margins.append(x["m"])
                continue
            # Both four-view arms get the same number of complete forward passes.
            x, _, _, _ = native(engine, b, pool, False)
            if j < 4:
                margins.append(x["m"] * SIGNS[j])
            bank.append(x["e"])
        item = fuse(bank, [mid[early], mid[late]], params)
        item["c"] = c
        item["m"] = margins[0]
        views_log.extend(torch.stack(margins, 1).tolist())
        aligned_logits.append(torch.stack(margins).mean(0))
        parts.append(item)
    f = shape({k: torch.cat([x[k] for x in parts]) for k in parts[0]}, n)
    for k in (*KEYS, "c"):
        require(torch.isfinite(f[k]).all() and (f[k].norm(dim=-1) - 1).abs().max() < 0.001, "degenerate evidence: " + k)
    print("features", len(rows), "in", round(time.monotonic() - start, 1), "s", flush=True)
    return f, torch.cat(hidden), scores, repeat, torch.cat(aligned_logits), views_log


def increment(x, c, w):
    return ((x.flatten(1, 2) @ w) * c.flatten(1, 2)).sum(-1).reshape(x.shape[:3])


def adapt(x, c, m, y):
    # Exact analytical SGD: one independent full batch per family. Same updates as autograd on ordinary BCE.
    w = x.new_zeros((len(x), x.shape[-1], c.shape[-1]))
    losses = []
    n = m[0].numel()
    for i in range(9):
        score = m + increment(x, c, w)
        loss = F.binary_cross_entropy_with_logits(score, y, reduction="none").mean((1, 2))
        losses.append(loss.tolist())
        if i < 8:
            d = (score.sigmoid() - y) / n
            w = w - 16 * x.flatten(1, 2).transpose(1, 2) @ (d[..., None] * c).flatten(1, 2)
    require(torch.isfinite(w).all() and torch.isfinite(loss).all(), "nonfinite update")
    return w, losses


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def writer(engine, rows, params):
    f, _, scores, _, _, _ = extract(engine, rows, 16, params)
    y = torch.tensor([r["gold"] for r in rows], device=engine.device, dtype=torch.float32).reshape_as(f["m"])
    weights = {}
    log = {"native": scores, "losses": {}, "seconds": {}, "bytes": {}, "norms": {}}
    for k in KEYS:
        sync(engine.device)
        start = time.perf_counter()
        w, curve = adapt(f[k], f["c"], f["m"], y.flip(-1) if k == "swapped" else y)
        sync(engine.device)
        log["seconds"][k] = time.perf_counter() - start
        weights[k] = w
        log["losses"][k] = curve
        log["bytes"][k] = w[0].numel() * w.element_size()
        log["norms"][k] = w.flatten(1).norm(dim=1).tolist()
    return weights, log


@torch.no_grad()
def reader(engine, rows, params, mats, gate, n=10):
    require(all(set(v) == {"id", "family", "prompt"} for v in rows), "reader metadata leak")
    f, h, z, again, vote, parents = extract(engine, rows, n, params)
    scores = {"native": z, "repeat": again}
    r = {}
    timing = {}
    checks = {}
    for k in KEYS:
        sync(engine.device)
        start = time.perf_counter()
        r[k] = increment(f[k], f["c"], mats[k]).flatten()
        sync(engine.device)
        timing[k] = time.perf_counter() - start
    amp = torch.where(f["m"].flatten().abs() <= gate["threshold"], gate["low"], gate["high"])
    effects = {k: 2 * v for k, v in r.items()}
    effects["gate"] = r["full"] * amp
    effects["fixed"] = r["full"] * gate["low"]
    for k, d in effects.items():
        records = []
        hashes = []
        for start in range(0, len(rows), 4 * n):
            sl = slice(start, start + 4 * n)
            logits = emit(engine, h[sl], d[sl])
            require(torch.isfinite(logits).all(), "invalid readout")
            if n == 1:
                hashes.append(tensor_hash(logits))
            selected = values(logits, engine)
            ranks = torch.stack([(logits > x[:, None]).sum(1) + 1 for x in selected.unbind(1)], 1)
            records.extend({"logits": v, "ranks": q} for v, q in zip(selected.tolist(), ranks.tolist(), strict=True))
        scores[k] = records
        checks[k] = digest(hashes)
    ideal = {k: v.tolist() for k, v in r.items()}
    result = [
        {
            "id": row["id"],
            "scores": {k: s[i] for k, s in scores.items()},
            "ideal": {k: s[i] for k, s in ideal.items()},
            "vote": v,
            "views": parents[i],
        }
        for i, (row, v) in enumerate(zip(rows, vote.tolist(), strict=True))
    ]
    return result, digest(checks), timing
