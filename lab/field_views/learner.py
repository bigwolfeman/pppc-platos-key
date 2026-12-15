"""FP32 fast matrices from prior preferences; BF16 parent readout, no question history. See PROTOCOL.md."""

import time
from itertools import groupby

import torch

from lab.binding.neural import batch as fixture_batch
from lab.binding.neural import difference, emit, native, values
from lab.decision_replay.scorer import digest
from lab.evidence_width.learner import adapt, sync, unit
from lab.voice_transfer.prepare import require
from lab.voice_transfer.writer import Batch, tensor_hash

from .data import encode, view

KEYS = ("one", "four", "exchange", "relist", "swap")


def pack(e, rows, i):
    texts = [view(r["prompt"], i) for r in rows]
    if e.fixture:
        return fixture_batch(e, [{"prompt": s} for s in texts])
    arr = [encode(e.host.tok, s) for s in texts]
    lens = [len(x) for x, _ in arr]
    n = max(lens)
    ids = torch.tensor([x + [e.host.tok.pad_token_id] * (n - len(x)) for x, _ in arr], device=e.device)
    mask = torch.zeros(len(rows), 3, n)
    for j, (_, pools) in enumerate(arr):
        for k, p in enumerate(pools):
            mask[j, k, p] = 1 / len(p)
    return Batch(ids, torch.tensor(lens, device=e.device)[:, None] - 1, lens), mask.to(e.device)


def fuse(es):
    a = {"one": unit(es[0])}
    if len(es) == 4:
        x, y, z, t = [unit(r) for r in es]
        a.update(four=unit(x + y - z - t), exchange=unit(x - z), relist=unit(x + y))
    return a


@torch.no_grad()
def extract(e, rows, params, nviews, repeat=False):
    require(nviews in (1, 4) and all(r["distinct"] for r in rows), "view count or degenerate action")
    start = time.monotonic()
    count = e.calls
    tokens = e.tokens
    used = 0
    records = []
    parts = []
    padded = 0
    chunks = []
    for _, block in groupby(rows, key=lambda r: (r["stream"], (r["t"] - 1) // 20)):
        items = list(block)
        chunks.extend(items[j : j + 16] for j in range(0, len(items), 16))
    for chunk in chunks:
        es = []
        margins = []
        d = {}
        for i in range(nviews):
            b, pool = pack(e, chunk, i)
            f, h, z, _ = native(e, b, pool, repeat and not i)
            used += len(chunk)
            padded += b.ids.numel()
            if not i:
                d["c"] = unit((f["c"] - params["mu"]) @ params["C"].T)
                d["h"] = h
                records.extend(
                    {"id": r["id"], "native": s, "margins": {"native": m}}
                    for r, s, m in zip(chunk, e.scores(b, z), f["m"].tolist(), strict=True)
                )
            es.append(f["e"])
            margins.append(f["m"] * (1 if i < 2 else -1))
        d.update(fuse(es))
        d["m"] = margins[0]
        d["vote"] = torch.stack(margins).mean(0)
        parts.append(d)
    features = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    for k, v in features.items():
        require(torch.isfinite(v).all(), "nonfinite " + k)
        if k not in ("h", "m", "vote") and not e.fixture:
            require((v.norm(dim=-1) - 1).abs().max() < 0.001, "degenerate " + k)
    require(
        used == nviews * len(rows) and e.calls - count == len(chunks) * (nviews + int(repeat)),
        "prefill accounting",
    )
    sync(e.device)
    return (
        features,
        records,
        {
            "seconds": time.monotonic() - start,
            "calls": e.calls - count,
            "tokens": e.tokens - tokens,
            "padded": padded,
            "prefills": used,
            "repeat": len(rows) if repeat else 0,
        },
    )


def fit(f, indices, targets):
    d = f["one"].shape[-1]
    device = f["one"].device
    if not indices:
        return torch.zeros(5, d, 32, device=device), []
    x = torch.stack([f[k][indices] for k in (*KEYS[:4], "four")]).unsqueeze(2)
    c = f["c"][indices][None, :, None].expand(5, -1, -1, -1)
    m = f["m"][indices][None, :, None].expand(5, -1, -1)
    y = torch.tensor(targets, dtype=torch.float32, device=device)
    return adapt(x, c, m, torch.stack([y, y, y, y, 1 - y]).unsqueeze(2))


def factor(w):
    u, s, v = torch.linalg.svd(w.cpu().double(), full_matrices=False)
    a = (u * s[:, None, :]).float().contiguous()
    b = v.float().contiguous()
    recon = a @ b
    rel = (recon - w.cpu()).flatten(1).norm(dim=1) / w.cpu().flatten(1).norm(dim=1).clamp_min(1.0e-12)
    require(rel.max() < 1e-5, "SVD reconstruction")
    rank = (s > s[:, :1] * max(w.shape[-2:]) * torch.finfo(torch.float32).eps).sum(1)
    energy = s.square()
    share = energy[:, :2].sum(1) / energy.sum(1).clamp_min(1e-30)
    return (a, b), {
        "rank": rank.tolist(),
        "share2": share.tolist(),
        "error": rel.tolist(),
        "reconstructed": tensor_hash(recon),
    }


def writer(rows, f, all_rows):
    states = {}
    logs = {}
    for stream in sorted({r["stream"] for r in all_rows}):
        times = [r["t"] for r in all_rows if r["stream"] == stream]
        require(times == list(range(1, len(times) + 1)) and len(times) % 20 == 0, "clock")
        for t in range(20, len(times) + 1, 20):
            ix = [
                j
                for j, r in enumerate(rows)
                if r["stream"] == stream and r["t"] <= t and r["reward"][0] != r["reward"][1]
            ]
            y = [int(rows[j]["reward"][1] > rows[j]["reward"][0]) for j in ix]
            w, curve = fit(f, ix, y)
            k = f"{stream}-{t}"
            states[k], stats = factor(w)
            logs[k] = dict(n=len(ix), loss=curve, **stats)
    return states, logs


def restore(path, d):
    states = torch.load(path, map_location="cpu", weights_only=True)
    checks = {}
    for key, (a, b) in states.items():
        require(
            a.shape == (5, d, min(d, 32))
            and b.shape == (5, min(d, 32), 32)
            and a.dtype == b.dtype == torch.float32
            and torch.isfinite(a).all()
            and torch.isfinite(b).all(),
            "malformed state",
        )
        checks[key] = tensor_hash(a @ b)
    return states, digest(checks)


@torch.no_grad()
def predict(e, rows, f, records, states, multi):
    spec = (
        {
            "one_four": (0, "four"),
            "four_four": (1, "four"),
            "exchange": (2, "exchange"),
            "relist": (3, "relist"),
            "double_gain": (1, "four"),
        }
        if multi
        else {"one_one": (0, "one"), "four_one": (1, "one"), "swap": (4, "one"), "rank2": (1, "one")}
    )
    groups = {}
    for j, r in enumerate(rows):
        require(set(r) == {"id", "stream", "t", "distinct", "prompt"} and r["t"] % 20 == 0, "reader fields or time")
        groups.setdefault(f"{r['stream']}-{r['t']}", []).append(j)
    shifts = {k: torch.empty_like(f["m"]) for k in spec}
    for key, ix in groups.items():
        a, b = (v.to(e.device) for v in states[key])
        w = a @ b
        for arm, (k, ev) in spec.items():
            m = a[k, :, :2] @ b[k, :2] if arm == "rank2" else w[k]
            shifts[arm][ix] = ((f[ev][ix] @ m) * f["c"][ix]).sum(-1) * (4 if arm == "double_gain" else 2)
    for arm, shift in shifts.items():
        for i in range(0, len(rows), 32):
            sl = slice(i, i + 32)
            z = emit(e, f["h"][sl], shift[sl])
            val = values(z, e)
            ranks = torch.stack([(z > x[:, None]).sum(1) + 1 for x in val.unbind(1)], 1)
            for r, s, v, rank in zip(
                records[sl], shift[sl].tolist(), difference(val).tolist(), ranks.tolist(), strict=True
            ):
                r["margins"][arm] = v
                r.setdefault("ideal", {})[arm] = s
                r.setdefault("ranks", {})[arm] = rank
    if multi:
        for r, v in zip(records, f["vote"].tolist(), strict=True):
            m = r["margins"]
            m.update(vote=v, combined=v + m["four_four"] - m["native"])
    return records
