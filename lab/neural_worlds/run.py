"""Matched-world reversal study driver. See PROTOCOL.md and the planned experiment file.

    python -m lab.neural_worlds.run mode=qualify|smoke|trial [key=value ...]

Pseudocode:

    qualify: simulate dev quads with comparators only; check environment gates (no learned reader)
    smoke:   disjoint tiny practice/test; check training gates (loss falls, LR grid, restart, reload, memory)
    trial:   build practice (matched, random worlds) and fresh test sets; train every arm with matched
             initializations; read every test cell independently; grade against the verified oracle;
             write compact portable rows + summary; paired whole-case bootstrap
"""

from __future__ import annotations

import gzip
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from lab.neural_worlds import features, objectives, readers, stats, world as W

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
LINEAR_KINDS = ("main", "bilinear", "cubic")
NEURAL_ARMS = {
    "match_dod": ("match", "mean_dod", False),
    "match_ord": ("match", "ordinary", False),
    "match_shuf": ("match", "shuffled_dod", False),
    "rand_ord": ("random", "ordinary", False),
    "rand_dod": ("random", "mean_dod", False),
    "blind_match_dod": ("match", "mean_dod", True),
}
LINEAR_ARMS = {
    "match_dod": ("match", "mean_dod"),
    "match_ord": ("match", "ordinary"),
    "match_shuf": ("match", "shuffled_dod"),
    "rand_ord": ("random", "ordinary"),
    "rand_dod": ("random", "mean_dod"),
}
PRIMARY = ("neural/match_dod", "neural/rand_ord")


def load_cfg(argv):
    cfg = OmegaConf.load(ROOT / "configs/neural_worlds.yaml")
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(argv)))


# ------------------------------------------------------------------ data


def build(split, families, cfg, n=None):
    seed, count = cfg.splits[split]
    return [W.make_quad(int(seed), i, families) for i in range(int(count if n is None else n))]


def worlds_of(quads, data):
    return [(q.w, q.w_matched if data == "match" else q.w_random) for q in quads]


def oracle_cells(quads, worlds):
    Y = np.zeros((len(quads), 2, 2))
    for i, (q, ws) in enumerate(zip(quads, worlds)):
        for a, b in enumerate((q.A, q.B)):
            for k, w in enumerate(ws):
                Y[i, a, k] = W.profit(b, w, W.TRUE)
    return Y


def disjoint(*sets):
    seen = set()
    for quads in sets:
        for q in quads:
            for b in (q.A, q.B):
                i = b.ident()
                if i in seen:
                    return False
                seen.add(i)
    return True


def grid_predict(model, quads, ws):
    """Predict all four (batch, world) cells of each quad independently; returns (N,2,2)."""
    J, Wv = features.cell_tensors(quads, ws)
    Jf, Wf = readers._grid(J, Wv)
    return model.predict(Jf, Wf).reshape(len(quads), 2, 2)


def comparator_predict(comp, quads, ws):
    P = np.zeros((len(quads), 2, 2))
    for i, (q, wp) in enumerate(zip(quads, ws)):
        for a, b in enumerate((q.A, q.B)):
            for k, w in enumerate(wp):
                P[i, a, k] = comp.predict(b, w)
    return P


# ------------------------------------------------------------------ grading


def classify(Y):
    d0, d1 = Y[:, 0, 0] - Y[:, 1, 0], Y[:, 0, 1] - Y[:, 1, 1]
    tied = (np.abs(d0) < 1e-9) | (np.abs(d1) < 1e-9)
    rev = (np.sign(d0) != np.sign(d1)) & ~tied
    return np.where(tied, "tied", np.where(rev, "reversal", "stable"))


def grade(P, Y):
    """Per-quad metrics for predictions P against verified outcomes Y (both (N,2,2))."""
    t0, t1 = np.sign(Y[:, 0, 0] - Y[:, 1, 0]), np.sign(Y[:, 0, 1] - Y[:, 1, 1])
    p0, p1 = np.sign(P[:, 0, 0] - P[:, 1, 0]), np.sign(P[:, 0, 1] - P[:, 1, 1])
    c0, c1 = p0 == t0, p1 == t1
    best = Y.max(axis=1)  # (N,2) per world
    chosen = np.stack([np.where(p0 > 0, Y[:, 0, 0], Y[:, 1, 0]), np.where(p1 > 0, Y[:, 0, 1], Y[:, 1, 1])], axis=1)
    return {
        "both": (c0 & c1).astype(float),
        "acc": (c0.astype(float) + c1) / 2,
        "flip": (p0 != p1).astype(float),
        "regret": (best - chosen).mean(axis=1),
    }


def avg(grades):
    return {k: np.mean([g[k] for g in grades], axis=0) for k in grades[0]}


# ------------------------------------------------------------------ training arms


def train_arms(practice, cfg, n, inits, only=None, log=print):
    """Return {arm_name: [reader per init]} trained on the first n practice quads. Verified cost is 4n per data kind."""
    quads = practice[:n]
    models = {}
    for data in ("match", "random"):
        ws = worlds_of(quads, data)
        Y = oracle_cells(quads, ws)
        J, Wv = features.cell_tensors(quads, ws)
        for name, (d, obj, blind) in NEURAL_ARMS.items():
            if d != data or (only and f"neural/{name}" not in only):
                continue
            t = time.time()
            models[f"neural/{name}"] = [
                readers.fit_neural(J, Wv, Y, obj, s, int(cfg.neural.steps), float(cfg.neural.lr), blind=blind, wd=float(cfg.neural.wd))
                for s in range(inits)
            ]
            log(f"  trained neural/{name} n={n} x{inits} in {time.time() - t:.1f}s final loss {models[f'neural/{name}'][0].history[-1][1]:.4f}")
        for kind in LINEAR_KINDS:
            for name, (d, obj) in LINEAR_ARMS.items():
                if d != data or (only and f"{kind}/{name}" not in only):
                    continue
                models[f"{kind}/{name}"] = [readers.fit_linear(kind, J, Wv, Y, obj, float(cfg.alpha[kind]))]
    return models


def structural(practice, cfg, n):
    quads = practice[:n]
    rng = np.random.default_rng(int(cfg.seed))
    cells = []
    ws = worlds_of(quads, "match")
    Y = oracle_cells(quads, ws)
    pool = [(q.A if a == 0 else q.B, ws[i][k], Y[i, a, k]) for i, q in enumerate(quads) for a in (0, 1) for k in (0, 1)]
    pick = rng.choice(len(pool), size=min(int(cfg.structural_cells), len(pool)), replace=False)
    cells = [pool[i] for i in sorted(pick)]
    return readers.StructuralFit(cells)


def comparators(practice, cfg, n):
    comps = [readers.Oracle(), readers.PublicSimulator(), readers.PostedFormula(), readers.MaxValue(), readers.MinResourceTime()]
    comps.append(structural(practice, cfg, n))
    return comps


# ------------------------------------------------------------------ evaluation


def evaluate(models, comps, quads, ws):
    Y = oracle_cells(quads, ws)
    cls = classify(Y)
    out = {}
    for name, ms in models.items():
        grades = [grade(grid_predict(m, quads, ws), Y) for m in ms]
        out[name] = avg(grades)
        out[name]["init_both"] = [float(g["both"][cls == "reversal"].mean()) for g in grades]
    for c in comps:
        out[f"fixed/{c.name}"] = grade(comparator_predict(c, quads, ws), Y)
    return out, cls, Y


def rate(vals, mask):
    return float(vals[mask].mean()) if mask.any() else float("nan")


def summarize(out, cls, primary_seed=0):
    rows = {}
    for name, g in out.items():
        rows[name] = {
            "all_acc": rate(g["acc"], cls != "tied"),
            "reversal_both": rate(g["both"], cls == "reversal"),
            "stable_false_reversal": rate(g["flip"], cls == "stable"),
            "all_regret": rate(g["regret"], cls != "tied"),
        }
        if "init_both" in g:
            rows[name]["init_reversal_both"] = g["init_both"]
    return rows


def contrasts(out, cls, pairs, metric="both", klass="reversal", seed=0, draws=10000):
    mask = cls == klass if klass != "all" else cls != "tied"
    res = {}
    for a, b in pairs:
        res[f"{a} - {b}"] = stats.paired(out[a][metric][mask], out[b][metric][mask], seed=seed, draws=draws)
    return res


# ------------------------------------------------------------------ stages


def mem_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def stage_qualify(cfg):
    res = {}
    for split, fam in (("dev_in", W.PRACTICE_FAMILIES), ("dev_fresh", W.FRESH_FAMILIES)):
        quads = build(split, fam, cfg)
        ws = worlds_of(quads, "match")
        comps = [readers.PublicSimulator(), readers.PostedFormula(), readers.MaxValue(), readers.MinResourceTime()]
        out, cls, Y = evaluate({}, comps, quads, ws)
        res[split] = {
            "counts": {k: int((cls == k).sum()) for k in ("reversal", "stable", "tied")},
            "comparators": summarize(out, cls),
            "kinds": {f"{k[0]}{k[1]}": int(sum(1 for q in quads if q.kind == k)) for k in W.INTERVENTIONS},
            "reversal_by_kind": {
                f"{k[0]}{k[1]}": float(np.mean([c == "reversal" for q, c in zip(quads, cls) if q.kind == k])) for k in W.INTERVENTIONS
            },
        }
    return res


def main(argv=None):
    cfg = load_cfg(sys.argv[1:] if argv is None else argv)
    root = ROOT / str(cfg.root)
    root.mkdir(parents=True, exist_ok=True)
    mode = str(cfg.mode)
    if mode == "qualify":
        out = stage_qualify(cfg)
    else:
        from lab.neural_worlds import stages

        out = getattr(stages, mode)(cfg, root)
    (root / f"{mode}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:6000])
    print("peak MB", mem_mb())


if __name__ == "__main__":
    main()
