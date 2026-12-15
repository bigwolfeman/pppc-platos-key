"""Verified counterfactual forks at expert head-0 decisions and the fallback-aware residual fit."""

import numpy as np

from lab.farm_challenge import expert
from lab.farm_search import policy
from lab.farm_search.engine import DIM, rollout
from lab.voice_transfer.prepare import require

SLOT = 0  # predetermined expert head whose proposal is replaced
TIE_WEIGHT = 0.1
SHRINK = 0.01


def expert_adjust(head):
    return lambda x: expert.adjust(head, x)


def forks(public, verify):
    """Return strict/tie pair records and a log. ``verify(task_ix, body, profit)`` returns the official profit."""
    pairs, log, calls = [], [], {"rollouts": 0, "official_runs": 0}
    for ix, v in enumerate(public):
        full = []
        for h in policy.HEADS:
            plan, profit, trace = rollout(v, h, adjust=expert_adjust(h))
            calls["rollouts"] += 1
            calls["official_runs"] += 1
            full.append((verify(ix, policy.encode(plan), profit)["profit"], trace))
        fallback = max(p for h, (p, _) in enumerate(full) if h != SLOT)
        own, path = full[SLOT]
        cand = [i for i, t in enumerate(path) if len(t["crops"]) >= 2]
        if not cand:
            log.append({"task": ix, "forks": [], "fallback": fallback, "own": own})
            continue
        entries = []
        for pos in sorted({cand[0], cand[len(cand) // 2], cand[-1]}):
            fork = path[pos]
            crops = fork["crops"]
            score = fork["prior"] + expert.adjust(SLOT, fork["features"])
            ends = []
            for c in crops:
                plan, profit, trace = rollout(v, SLOT, adjust=expert_adjust(SLOT), force=(pos, c))
                calls["rollouts"] += 1
                require(
                    all(trace[j]["chosen"] == path[j]["chosen"] for j in range(pos))
                    and np.array_equal(trace[pos]["features"], fork["features"]),
                    "prefix drift",
                )
                calls["official_runs"] += 1
                ends.append(verify(ix, policy.encode(plan), profit)["profit"])
            kept = [max(fallback, p) for p in ends]
            entries.append({"day": fork["day"], "pos": pos, "crops": crops, "end": ends, "kept": kept})
            for a in range(len(crops)):
                for b in range(a + 1, len(crops)):
                    pairs.append(
                        {
                            "x": fork["features"][[a, b]],
                            "s": float(score[b] - score[a]),
                            "raw": (ends[a], ends[b]),
                            "kept": (kept[a], kept[b]),
                        }
                    )
        log.append({"task": ix, "forks": entries, "fallback": fallback, "own": own})
    return pairs, log, calls


def fit(pairs, name, steps=160):
    """name: repair, crop_only, no_fallback or inverted. Same net, optimizer and steps in every arm."""
    import torch
    from torch import nn

    torch.manual_seed(0)
    key = "raw" if name == "no_fallback" else "kept"
    x = np.stack([p["x"] for p in pairs]).astype("f")
    s = np.array([p["s"] for p in pairs], dtype="f")
    gap = np.array([p[key][1] - p[key][0] for p in pairs])
    strict = gap != 0
    require(strict.any(), "no strict comparisons")
    y = (gap > 0).astype("f")
    if name == "inverted":
        y = 1 - y
    static = name == "crop_only"
    rows = x.reshape(-1, DIM)
    mu = rows.mean(0)
    sd = rows.std(0).clip(min=1e-6)
    z = torch.from_numpy(policy.normalize(x, mu, sd, static))
    s_t, y_t, m = torch.from_numpy(s), torch.from_numpy(y), torch.from_numpy(strict)
    model = nn.Sequential(nn.Linear(DIM, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())
    nn.init.zeros_(model[2].weight)
    nn.init.zeros_(model[2].bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    losses = []
    for i in range(steps + 1):
        delta = 1.5 * model(z).squeeze(-1)
        diff = delta[:, 1] - delta[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits((s_t + diff)[m], y_t[m])
        if (~m).any():
            loss = loss + TIE_WEIGHT * (diff[~m] ** 2).mean()
        loss = loss + SHRINK * (delta**2).mean()
        losses.append(loss.item())
        if i < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    require(np.isfinite(losses).all() and (name != "repair" or losses[-1] < losses[0]), "invalid learning curve")
    w = {
        "mu": mu,
        "sd": sd,
        **{k: v.detach().numpy().copy() for k, v in zip(("A", "a", "B", "b"), model.parameters(), strict=True)},
    }
    np.testing.assert_allclose(policy.forward(w, x, static), delta.detach().numpy(), atol=5e-6, rtol=1e-5)
    return w, losses, {"pairs": len(pairs), "strict": int(strict.sum()), "ties": int((~strict).sum())}
