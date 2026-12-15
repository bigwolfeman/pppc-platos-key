"""Construct matched verified practice forks, then fit one shared bounded residual. See PROTOCOL.md."""

import hashlib
import json
import time
from collections import defaultdict
from itertools import combinations

import numpy as np

from lab.voice_transfer.prepare import require

from .engine import ACTION_DIM, DIM, HEADS, rollout


def encode(plan):
    return json.dumps(plan, separators=(",", ":"), allow_nan=False)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def branches(public, verify):
    pairs = []
    log = []
    for task_ix, v in enumerate(public):
        for h in HEADS:
            _, _, path = rollout(v, h)
            candidates = [i for i, t in enumerate(path) if len(t["crops"]) >= 2]
            if not candidates:
                continue
            for ix in sorted({candidates[0], candidates[len(candidates) // 2], candidates[-1]}):
                fork = path[ix]
                crops = fork["crops"]
                end = []
                for c in crops:
                    plan, profit, trace = rollout(v, h, force=(ix, c))
                    require(
                        all(trace[j]["chosen"] == path[j]["chosen"] for j in range(ix))
                        and np.array_equal(trace[ix]["features"], fork["features"])
                        and trace[ix]["crops"][trace[ix]["chosen"]] == c,
                        "prefix drift",
                    )
                    body = encode(plan)
                    result = verify(task_ix, body, profit)
                    end.append({"crop": c, "plan": sha(body), "profit": result["profit"]})
                log.append({"task": task_ix, "head": h, "ix": ix, "day": fork["day"], "actions": end})
                for a, b in combinations(range(len(crops)), 2):
                    if end[a]["profit"] == end[b]["profit"]:
                        continue
                    pairs.append(
                        (
                            task_ix,
                            ix,
                            (h, crops[a], crops[b]),
                            fork["features"][[a, b]],
                            float(fork["prior"][b] - fork["prior"][a]),
                            int(end[b]["profit"] > end[a]["profit"]),
                        )
                    )
    return pairs, log


def tensors(pairs):
    require(len(pairs) > 0, "no strict comparisons")
    return (
        np.stack([x[3] for x in pairs]).astype("f"),
        np.array([x[4] for x in pairs], dtype="f"),
        np.array([x[5] for x in pairs], dtype="f"),
    )


def normalize(x, mu, sd, static):
    z = np.clip((x.astype("f") - mu) / sd, -5, 5)
    if static:
        z[..., ACTION_DIM:] = 0
    return z


def forward(w, x, static=False):
    z = normalize(x, w["mu"], w["sd"], static)
    h = np.tanh(z @ w["A"].T + w["a"])
    return 1.5 * np.tanh((h @ w["B"].T + w["b"])[..., 0])


def fit(pairs, name, steps=160):
    import torch
    from torch import nn

    torch.manual_seed(0)
    x, prior, target = tensors(pairs)
    if name == "inverted":
        target = 1 - target
    if name == "shuffled":
        target = np.where(np.random.default_rng(0).random(len(target)) < 0.5, 1 - target, target)
    static = name == "static"
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clip(min=1e-6)
    z = torch.from_numpy(normalize(x, mu, sd, static))
    p = torch.from_numpy(prior)
    y = torch.from_numpy(target)
    model = nn.Sequential(nn.Linear(DIM, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())
    nn.init.zeros_(model[2].weight)
    nn.init.zeros_(model[2].bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    require(opt.param_groups[0]["lr"] == 0.01, "learning rate")
    losses = []
    for i in range(steps + 1):
        delta = 1.5 * model(z).squeeze(-1)
        logits = p + delta[:, 1] - delta[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        losses.append(loss.item())
        if i < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    require(np.isfinite(losses).all() and (name != "learned" or losses[-1] < losses[0]), "invalid learning curve")
    w = {
        "mu": mu,
        "sd": sd,
        **{k: v.detach().numpy().copy() for k, v in zip(("A", "a", "B", "b"), model.parameters(), strict=True)},
    }
    np.testing.assert_allclose(forward(w, x, static), delta.detach().numpy(), atol=5e-6, rtol=1e-5)
    return w, losses


def restore(path):
    shapes = {"mu": (17,), "sd": (17,), "A": (32, 17), "a": (32,), "B": (1, 32), "b": (1,)}
    with np.load(path, allow_pickle=False) as f:
        w = dict(f)
    require(
        set(w) == set(shapes)
        and all(v.shape == shapes[k] and v.dtype == np.float32 and np.isfinite(v).all() for k, v in w.items())
        and (w["sd"] > 0).all(),
        "bad payload",
    )
    return w


def prequential(pairs, early, static):
    x, p, y = tensors(pairs)
    bins = defaultdict(lambda: [[], []])
    report = {}
    for j, row in enumerate(pairs):
        bins[row[2]][row[5]].append(j)
    order = lambda i: (pairs[i][0], pairs[i][1])
    matches = [
        (l, r) for a, b in bins.values() for l, r in zip(sorted(a, key=order), sorted(b, key=order), strict=False)
    ]
    for arm, w in [("fixed", None), ("early", early), ("static", static)]:
        d = np.zeros_like(y) if w is None else np.diff(forward(w, x, arm == "static"), axis=1)[:, 0]
        pred = p + d > 0
        report[arm] = {
            "correct": int((pred == y).sum()),
            "both": sum(not pred[l] and bool(pred[r]) for l, r in matches),
            "switched": sum(bool(pred[l] != pred[r]) for l, r in matches),
            "offset_switched": sum(bool(d[l] * d[r] < 0) for l, r in matches),
        }
    return {
        "comparisons": len(pairs),
        "matched": len(matches),
        "same_task": sum(pairs[l][0] == pairs[r][0] for l, r in matches),
        "arms": report,
    }


def propose(v, w, arm, budget=1.0):
    start = time.process_time()
    schedules = []
    profits = []
    for h in HEADS:
        plan, cash, _ = rollout(v, h, adjust=lambda x: forward(w, x, arm == "static"))
        schedules.append(encode(plan))
        profits.append(cash)
    best = int(np.argmax(profits))
    elapsed = time.process_time() - start
    require(elapsed <= budget, "time cap")
    return {
        "body": schedules[best],
        "profit": profits[best],
        "head": best,
        "seconds": elapsed,
        "unique": len(set(schedules)),
        "hashes": list(map(sha, schedules)),
        "cash": profits,
    }
