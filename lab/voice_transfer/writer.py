"""Batched independent linear branches. See PROTOCOL.md. No cache, adapter selector, or host optimization."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from lab.decision_replay.scorer import digest
from lab.spikes.fast_voice.voice import Voice
from platokey.hooks import decoder_layers

from .prepare import LABELS, render, require


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_hash(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def frozen_hash(host):
    # Stream one parameter at a time instead of materializing a second parent model.
    return digest(
        [(name, list(t.shape), str(t.dtype), tensor_hash(t.reshape(-1))) for name, t in host.model.state_dict().items()]
    )


@dataclass(frozen=True)
class Batch:
    ids: torch.Tensor
    last: torch.Tensor
    lengths: list[int]


class Engine:
    def __init__(self, host, fixture=False):
        self.host = host
        self.device = host.device
        self.fixture = fixture
        target = decoder_layers(host.model)[1 if fixture else 23].mlp.down_proj
        site = next(name for name, m in host.model.named_modules() if m is target)
        self.voice = Voice(host, site, 32, 0)
        self.target = target
        self.labels = [2, 3] if fixture else [host.tok.encode(x, add_special_tokens=False)[0] for x in LABELS]
        self.calls = 0
        self.tokens = 0
        if not fixture:
            require(self.voice.fast.shape == (4096, 32) and self.voice.p.shape == (32, 12288), "wrong 9B projection")

    def inputs(self, texts):
        tok = self.host.tok
        if self.fixture:
            seq = [
                [2 + k % (len(tok) - 2) for k in hashlib.sha256(s.encode()).digest()[: 10 + len(s) % 8]] for s in texts
            ]
        else:
            seq = tok([render(tok, s) for s in texts], add_special_tokens=False)["input_ids"]
        lengths = list(map(len, seq))
        mx = max(lengths)
        require(0 < min(lengths) and mx <= 2048, "invalid token length")
        ids = torch.tensor([x + [tok.pad_token_id] * (mx - len(x)) for x in seq], device=self.device)
        return Batch(ids, torch.tensor(lengths, device=self.device)[:, None] - 1, lengths)

    def fresh(self, count):
        return self.voice.fast.expand(count, -1, -1).clone()

    def forward(self, b, fast=None, collect=None):
        # Each batch lane is a different experiment. There is no mixing between lane weights or losses.
        fired = 0

        def hook(_module, args, out):
            nonlocal fired
            fired += 1
            z = F.linear(args[0].float(), self.voice.p)
            if collect is not None:
                collect.append(z.detach())
            return (out.float() + torch.bmm(z, fast.transpose(1, 2))).to(out.dtype)

        handle = None if fast is None else self.target.register_forward_hook(hook)
        try:
            out = self.host.model(input_ids=b.ids, use_cache=False, logits_to_keep=b.last).logits
        finally:
            if handle is not None:
                handle.remove()
        self.calls += 1
        self.tokens += sum(b.lengths)
        require(fired == int(fast is not None) and out.shape[:2] == (len(b.lengths), 1), "projection or output shape")
        return out[:, 0].float()

    def scores(self, b, logits):
        require(torch.isfinite(logits).all(), "nonfinite scores")
        selected = logits[:, self.labels]
        ranks = torch.stack([(logits > x[:, None]).sum(1) + 1 for x in selected.unbind(1)], 1)
        return [
            {"logits": z, "ranks": r, "tokens": n}
            for z, r, n in zip(selected.detach().tolist(), ranks.tolist(), b.lengths, strict=True)
        ]

    def save(self, folder, families, key, weights):
        for i, f in enumerate(families):
            # Clone slices: serialization must not include other streams' storage.
            self.voice.fast = weights[i].detach().clone()
            self.voice.save(folder / f"{f}-{key}.pt")
        self.voice.fast = torch.zeros_like(self.voice.fast)

    def load(self, folder, families, key):
        states = [Voice.load(self.host, folder / f"{f}-{key}.pt") for f in families]
        require(
            all(v.spec == self.voice.spec and torch.equal(v.p, self.voice.p) for v in states), "checkpoint mismatch"
        )
        return torch.stack([v.fast for v in states])


def pick(row):
    return int(row["logits"][1] > row["logits"][0])


def project(bank, device):
    qs = []
    ranks = []
    for arrays in bank:
        q = torch.zeros(8, 32, dtype=torch.float32)
        if arrays:
            x = torch.cat(arrays).cpu().double()
            _, s, v = torch.linalg.svd(x, full_matrices=False)
            rank = int((s > s.max() * max(x.shape) * torch.finfo(torch.float32).eps).sum())
            k = min(8, rank)
            q[:k] = v[:k].float()
        else:
            rank = 0
        qs.append(q)
        ranks.append(rank)
    return torch.stack(qs).to(device), ranks


def bind(b, fast, labels, eligible):
    return digest([tensor_hash(b.ids), b.lengths, tensor_hash(fast), labels, eligible])


def update(engine, b, fast, labels, eligible, q, receipt):
    require(receipt == bind(b, fast, labels, eligible), "stale receipt")
    require(
        all(type(x) is int and x in (0, 1) for x in labels) and all(type(x) is bool for x in eligible),
        "disputed feedback",
    )
    features = []
    trial = fast.detach().clone().requires_grad_()
    logits = engine.forward(b, trial, features)
    pre = engine.scores(b, logits.detach())
    targets = torch.tensor([engine.labels[x] for x in labels], device=engine.device)
    losses = F.cross_entropy(logits, targets, reduction="none")
    active = torch.tensor(
        [e and pick(z) != y for e, z, y in zip(eligible, pre, labels, strict=True)], device=engine.device
    )
    stats = [
        {"pre": z, "eligible": e, "loss": l, "after": l, "step": 0.0, "projected_fraction": None}
        for z, e, l in zip(pre, eligible, losses.detach().tolist(), strict=True)
    ]
    if not active.any():
        return fast, stats, features[0]
    (g,) = torch.autograd.grad(losses[active].sum(), trial)
    direction = g if q is None else g - (g @ q.transpose(1, 2)) @ q
    norm = direction.flatten(1).norm(dim=1)
    orig = g.flatten(1).norm(dim=1)
    require(torch.isfinite(norm).all() and torch.isfinite(orig).all(), "nonfinite gradient")
    for i in active.nonzero().flatten().tolist():
        stats[i]["projected_fraction"] = float(norm[i] / orig[i]) if orig[i] > 0 else 0.0
    active = active & (norm > 1e-6 * orig)
    result = fast.clone()
    with torch.no_grad():
        for attempt in range(6):
            if not active.any():
                break
            radius = 0.1 * 0.5**attempt
            proposal = fast - direction * (radius / norm.clamp_min(1e-30))[:, None, None]
            current = engine.forward(b, torch.where(active[:, None, None], proposal, fast))
            after = F.cross_entropy(current, targets, reduction="none")
            require(torch.isfinite(after).all(), "bad loss")
            use = active & (after < losses.detach())
            result[use] = proposal[use]
            for i in use.nonzero().flatten().tolist():
                stats[i].update(after=float(after[i]), step=radius)
            active = active & ~use
    require((result - fast).flatten(1).norm(dim=1).max() <= 0.10001, "bound violated")
    return result, stats, features[0]


def chunks(rows):
    families = sorted({r["family"] for r in rows})
    require(len(families) % 4 == 0, "incomplete stream batch")
    for start in range(0, len(families), 4):
        fs = families[start : start + 4]
        streams = [[r for r in rows if r["family"] == i] for i in fs]
        yield fs, list(zip(*streams, strict=True))


def diagnostic(engine, weights):
    b = engine.inputs([f"In sample {i}, copy the second label: North East." for i in range(len(weights))])
    with torch.no_grad():
        return tensor_hash(engine.forward(b, weights))


def fit(engine, rows, folder, logdir):
    folder.mkdir()
    logs = []
    summaries = []
    checks = {}
    start = time.monotonic()
    for fs, stream in chunks(rows):
        require(
            len(stream) == 16 and all(r["project"] == int(i >= 8) for i, block in enumerate(stream) for r in block),
            "wrong chronology",
        )
        initial = engine.fresh(len(fs))
        current = {a: initial for a in ("shared", "shuffled")}
        banks = {a: [[] for _ in fs] for a in current}
        basis = {}
        ranks = {}
        for i, block in enumerate(stream):
            b = engine.inputs([r["prompt"] for r in block])
            gold = [r["gold"] for r in block]
            with torch.no_grad():
                full = engine.forward(b)
                score = engine.scores(b, full)
                if i == 0:
                    require(torch.equal(engine.forward(b, initial), full), "native mismatch")
            eligible = [pick(z) != g for z, g in zip(score, gold, strict=True)]
            if i == 8:
                for name, bank in banks.items():
                    basis[name], ranks[name] = project(bank, engine.device)
                engine.save(folder, fs, "after_a", current["shared"])
                resumed = engine.load(folder, fs, "after_a")
                require(torch.equal(resumed, current["shared"]), "checkpoint resume failure")
                checks[f"{fs[0]}-after_a"] = diagnostic(engine, resumed)
                current = {"protected": resumed, "plain": resumed, "shuffled": current["shuffled"]}
            lane = [
                {"id": r["id"], "family": r["family"], "project": r["project"], "native": z, "trial": {}}
                for r, z in zip(block, score, strict=True)
            ]
            for a, f in current.items():
                inp = engine.inputs([r["swapped"] for r in block]) if a == "shuffled" else b
                q = basis.get("shared" if a == "protected" else a)
                rec = bind(inp, f, gold, eligible)
                new, info, features = update(engine, inp, f, gold, eligible, q, rec)
                current[a] = new
                for j, z in enumerate(info):
                    lane[j]["trial"][a] = {**z, "batch_receipt": rec}
                    if i < 8 and not eligible[j]:
                        banks[a][j].append(features[j, : inp.lengths[j]].clone())
            logs.extend(lane)
        for a, f in current.items():
            engine.save(folder, fs, a, f)
            reloaded = engine.load(folder, fs, a)
            require(torch.equal(reloaded, f), "bad reload")
            checks[f"{fs[0]}-{a}"] = diagnostic(engine, f)
        summaries.append(
            {
                "families": fs,
                "ranks": ranks,
                "norms": {a: f.flatten(1).norm(dim=1).tolist() for a, f in current.items()},
            }
        )
        from lab.decision_replay.scorer import write_json

        write_json(logdir / "training.json", logs)
        write_json(logdir / "groups.json", summaries)
        print("wrote", fs, "elapsed seconds", round(time.monotonic() - start, 1), flush=True)
    return {"checks": checks, "checkpoints": {p.name: sha(p) for p in sorted(folder.glob("*.pt"))}}, logs


@torch.no_grad()
def measure(engine, rows, folder, phase):
    start = time.monotonic()
    out = []
    checks = {}
    for fs, stream in chunks(rows):
        if phase == "neural":
            keys = ["protected", "plain", "shuffled", "after_a"]
        elif phase == "practice":
            keys = ["protected", "after_a", "plain", "shuffled"]
        else:
            keys = []
        weights = {a: engine.load(folder, fs, a) for a in keys}
        if phase == "neural":
            for a, w in weights.items():
                checks[f"{fs[0]}-{a}"] = diagnostic(engine, w)
        for block in stream:
            zs = {}
            if phase == "text":
                for a in ("note", "history"):
                    b = engine.inputs([x[a] for x in block])
                    zs[a] = engine.scores(b, engine.forward(b))
            else:
                b = engine.inputs([x["prompt"] for x in block])
                z = engine.forward(b)
                zs["native"] = engine.scores(b, z)
                for a, f in weights.items():
                    zs[a] = engine.scores(b, engine.forward(b, f))
                if phase == "neural":
                    off = engine.forward(b)
                    require(torch.equal(z, off), "disable did not restore native logits")
                    zs["disabled"] = engine.scores(b, off)
                    swap = engine.inputs([x["swapped"] for x in block])
                    zs["swap"] = engine.scores(swap, engine.forward(swap, weights["protected"]))
            out.extend({"id": x["id"], "scores": {a: v[i] for a, v in zs.items()}} for i, x in enumerate(block))
        print(phase, fs, "elapsed seconds", round(time.monotonic() - start, 1), flush=True)
    return out, checks
