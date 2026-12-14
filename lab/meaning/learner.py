"""Externally verified constrained dream, fixed bridge, and held-back activation reads. See PROTOCOL.md."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from lab.binding.bridge import read as increment
from lab.binding.neural import batch, emit, native, shape, unroll, values
from lab.decision_replay.scorer import digest
from lab.voice_transfer.prepare import require
from lab.voice_transfer.writer import tensor_hash
from platokey.hooks import run_capture

from .cases import lens, parts, proposal, substitute

KEYS = ("wake", "sham", "rewrite", "oracle", "swapped", "meaning", "literal")
LENSES = ("meaning", "literal")


def chunks(seq, size=32):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


@torch.no_grad()
def score_plain(e, prompts):
    out = []
    for chunk in chunks(prompts):
        ids, _ = batch(e, [{"note": s} for s in chunk], True)
        out.extend(e.scores(ids, e.forward(ids)))
    return out


def margin(z):
    return z["logits"][1] - z["logits"][0]


def references(e, rows):
    return [{"id": r["id"], "note": s} for r, s in zip(rows, score_plain(e, [r["note"] for r in rows]), strict=True)]


def choices(p):
    return [
        proposal(z["old"], opt) for g in p["menu"] for z in g["entries"] for opt in (z["options"], z["options"][::-1])
    ]


def replay(p, scores):
    require(len(scores) == len(p["menu"]) * 8, "incomplete proposals")
    i = 0
    maps = {}
    log = []
    for g in p["menu"]:
        f = g["family"]
        checked = {}
        oracle = {}
        for z in g["entries"]:
            a, b = map(margin, scores[i : i + 2])
            i += 2
            same = a * b < 0
            correct = int(a > 0) == z["check"]
            valid = same and correct
            target = z["options"][z["check"]]
            oracle[z["old"]] = target
            if valid:
                checked[z["old"]] = target
            log.append(
                {
                    "family": f,
                    "source": z["old"],
                    "views": [a, b],
                    "status": "accepted" if valid else ("opposite" if same else "unstable"),
                }
            )
        maps[f] = checked, oracle

    def change(s):
        return [{**r, "prompt": substitute(r["prompt"], maps[r["family"]][s])} for r in p["sham"]]

    return {"wake": p["wake"], "sham": p["sham"], "rewrite": change(0), "oracle": change(1)}, log


@torch.no_grad()
def clause_table(e, rows):
    # No adaptation or test-time lookup against a writer cache. Each unique clause independently re-encoded.
    clauses = sorted({x for r in rows for side in parts(r["prompt"])[1] for x in side})
    result = {}
    site = 0 if e.fixture else 15
    for mode in LENSES:
        table = {}
        for chunk in chunks(clauses):
            b, _ = batch(e, [{"note": lens(x, mode)} for x in chunk], True)
            state = run_capture(e.host.model, b.ids, [site], early_exit=True)[site]
            z = state[torch.arange(len(chunk), device=e.device), b.last.flatten()].float()
            require(torch.isfinite(z).all(), "invalid feature")
            table.update(zip(chunk, z, strict=True))
            e.tokens += sum(b.lengths)
            e.calls += 1
        result[mode] = table
    return result


def pool(table, rows):
    vectors = []
    for row in rows:
        n, e = parts(row["prompt"])[1]
        vectors.append(torch.stack([table[x] for x in e]).mean(0) - torch.stack([table[x] for x in n]).mean(0))
    return torch.stack(vectors)


@torch.no_grad()
def features(e, rows, n, aux=None, repeat=False):
    banks = []
    scores = []
    last = []
    repeated = []
    for pack in unroll(rows, n):
        b, mask = batch(e, pack)
        x, h, z, z2 = native(e, b, mask, repeat)
        last.append(h)
        scores.extend(e.scores(b, z))
        if repeat:
            repeated.extend(e.scores(b, z2))
        banks.append(x)
    f = {k: torch.cat([x[k] for x in banks]) for k in banks[0]}
    if aux:
        for k, table in aux.items():
            f[k] = pool(table, rows)
    return f, torch.cat(last), scores, repeated


def fit_one(f, labels, params):
    # Same ordinary objective across conditions; no gradients can mix independent projects' streams.
    mat = torch.zeros((len(labels), 32, 32), device=labels.device)
    curve = []
    for i in range(9):
        mat.requires_grad_(True)
        m = f["m"] + increment(f, params, mat)
        loss = F.binary_cross_entropy_with_logits(m, labels.float(), reduction="none").mean((1, 2))
        require(torch.isfinite(loss).all(), "loss")
        curve.append(loss.detach().tolist())
        if i == 8:
            break
        (grad,) = torch.autograd.grad(loss.sum(), mat)
        require(torch.isfinite(grad).all(), "gradient")
        mat = mat.detach() - 16 * grad
    return mat.detach(), curve


def writer(e, practice, params):
    scores = score_plain(e, choices(practice))
    rows, log = replay(practice, scores)
    aux = clause_table(e, rows["wake"] + rows["rewrite"])
    data = {}
    native_scores = {}
    for k, items in rows.items():
        f, _, s, _ = features(e, items, 6, aux if k in ("wake", "rewrite") else None)
        data[k] = f
        native_scores[k] = s
    labels = torch.tensor([v["gold"] for v in rows["wake"]], device=e.device).reshape(-1, 6, 2)
    require([r["gold"] for r in rows["wake"]] == [r["gold"] for r in rows["sham"]], "mismatched practice answers")
    gold = torch.cat([labels, labels], 1)
    mats = {}
    losses = {}
    for key in KEYS:
        later = data[key if key in data else "rewrite"]
        view = key if key in LENSES else "e"
        f = {}
        for name in ("c", "e", "m"):
            feat = view if name == "e" else name
            f[name] = torch.cat([shape(v, 6)[feat] for v in [data["wake"], later]], dim=1)
        mats[key], losses[key] = fit_one(f, gold.flip(-1) if key == "swapped" else gold, params)
    return mats, {"native": native_scores, "proposals": scores, "log": log, "losses": losses}


def choose_gate(outputs, truth):
    gold = {v["id"]: v["gold"] for v in truth}
    require({r["id"] for r in outputs} == set(gold) and len(outputs) == len(gold), "calibration mismatch")
    m = torch.tensor([margin(z["scores"]["native"]) for z in outputs], dtype=torch.float64)
    r = torch.tensor([z["ideal"]["rewrite"] for z in outputs], dtype=torch.float64)
    y = torch.tensor([gold[z["id"]] for z in outputs])
    best = None
    for t in [-1.0, *sorted(set(abs(m).tolist()))]:
        for low in (0, 1, 2, 4):
            for high in (0, 1, 2, 4):
                pred = (m + torch.where(m.abs() <= t, low, high) * r) > 0
                merit = (-int((pred == y).sum()), int((pred != (m > 0)).sum()), low + high, low, high, t)
                if best is None or merit < best:
                    best = merit
    return {"threshold": best[-1], "low": best[3], "high": best[4]}


@torch.no_grad()
def reader(e, rows, params, mats, gate, n=10, postscore=None):
    require(all(set(r) == {"prompt", "family", "id"} for r in rows), "reader leak")
    table = clause_table(e, rows)
    f, h, base, repeat = features(e, rows, n, table, True)
    scores = {"native": base, "repeat": repeat}
    rs = {}
    hashes = {}
    for key in KEYS:
        x = shape({"c": f["c"], "e": f[key] if key in LENSES else f["e"], "m": f["m"]}, n)
        rs[key] = increment(x, params, mats[key]).flatten()
    rs["four"] = 4 * rs["rewrite"]
    rs["gate"] = rs["rewrite"] * torch.where(f["m"].abs() <= gate["threshold"], gate["low"], gate["high"])
    for key, v in rs.items():
        out = []
        check = []
        # Match the shape of the original head call, including smaller diagnostic batches.
        for start in range(0, len(rows), 4 * n):
            sl = slice(start, start + 4 * n)
            z = emit(e, h[sl], v[sl])
            require(torch.isfinite(z).all(), "nonfinite head")
            check.append(tensor_hash(z))
            a = values(z, e)
            ranks = torch.stack([(z > t[:, None]).sum(1) + 1 for t in a.unbind(1)], 1)
            out.extend({"logits": l, "ranks": r} for l, r in zip(a.tolist(), ranks.tolist(), strict=True))
        scores[key] = out
        hashes[key] = digest(check)
    result = [
        {
            "id": r["id"],
            "scores": {k: v[j] for k, v in scores.items()},
            "ideal": {k: float(v[j]) for k, v in rs.items()},
        }
        for j, r in enumerate(rows)
    ]
    if postscore is not None:
        postscore.update(geometry(f, params, len(rows) // 20))
    return result, digest(hashes)


def geometry(features, params, streams):
    """After scoring only. See ../../spikes/meaning-geometry/NOTES.md for the local analysis."""
    data = {}
    for key in ("e", *LENSES):
        raw = features[key].reshape(streams, 20, -1)
        for label, vectors in [("raw", raw), ("compressed", raw @ params["E"].T)]:
            x = F.normalize(vectors, dim=-1)
            data[key + "_" + label] = (x @ x.transpose(-1, -2)).cpu().tolist()
    return data
