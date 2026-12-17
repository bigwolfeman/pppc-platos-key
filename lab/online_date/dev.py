"""Fabricated development data: freezes constants. No archive, no real feature, no real score ever enters here.

Pseudocode:
    for rho in (0.15, 0.4, 0.7):            # within-class cosine after centring (difficulty)
        world: 77 intents x 16 jobs, d=512, x = offset + s m_c + noise, s^2 = rho/(1-rho)
        4 dev blocks x 4 rotations; 10 test rows per intent
    for each SGD rule: eta* = argmax over GRID of mean final-prefix unseen greedy acceptance (ties: smaller eta)
"""

import json
from pathlib import Path

import numpy as np

from .stream import Corpus, run_block
from .world import mapping, receipts

GRID = (0.1, 0.316, 1.0, 3.16, 10.0, 31.6)
RHOS = (0.15, 0.4, 0.7)
RULES = ("positive_only", "failure_aware", "baseline_pg", "epsilon_failure", "supervised")
DEV_SEED = 20261719
HERE = Path(__file__).parent


def fabricate(rho, seed=DEV_SEED, n_intents=77, per=16, d=512, test_per=10, blocks=4, maps_seed=DEV_SEED + 1):
    rng = np.random.default_rng([seed, int(rho * 1000)])
    centers = rng.standard_normal((n_intents, d))
    offset = 6.0 * rng.standard_normal(d)
    s = np.sqrt(rho / (1 - rho))

    def rows(per_intent):
        intents = np.repeat(np.arange(n_intents), per_intent)
        x = offset + s * centers[intents] + rng.standard_normal((len(intents), d))
        return x.astype(np.float32), intents

    xp, ip = rows(per)
    xa, ia = rows(test_per)
    maps = mapping(n_intents, blocks, maps_seed)
    sp = np.full(len(ip), "2027-02-01")
    sa = np.full(len(ia), "2028-02-07")
    return Corpus(xp, xa, receipts(sp, ip, maps), receipts(sa, ia, maps), ia, n_intents)


def spec_for(arms, noise=(0.0,), prefixes=(32, 128, 512, 1232)):
    return {"prefixes": prefixes, "noise": noise, "arms": arms, "eps": 0.1, "alpha": 0.05, "ridge_lambda": 0.1}


def freeze(blocks=4, rhos=RHOS, grid=GRID, rules=RULES):
    table = {}
    for rho in rhos:
        corpus = fabricate(rho, blocks=blocks)
        arms = [(f"{r}@{e}", r, e) for r in rules for e in grid]
        res = [run_block(b, corpus, spec_for(arms, prefixes=(len(corpus.xp),))) for b in range(blocks)]
        for r in rules:
            for e in grid:
                table.setdefault(r, {}).setdefault(str(e), []).append(
                    float(np.mean([m[f"{r}@{e}"]["correct"][:, -1].mean() / len(corpus.xa) for m in res]))
                )
    chosen = {}
    for r in rules:
        means = {e: float(np.mean(v)) for e, v in table[r].items()}
        best = max(means.values())
        chosen[r] = min(float(e) for e, m in means.items() if m == best)
    return {"eta": chosen, "dev_table": table, "grid": list(grid), "rhos": list(rhos), "seed": DEV_SEED}


if __name__ == "__main__":
    out = freeze()
    (HERE / "constants.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["eta"]))
