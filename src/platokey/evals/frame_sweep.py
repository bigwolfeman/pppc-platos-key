"""Frame sweep: map quality by layer pair, map family, anchor count, PCA dims and anchor domain. Cheap; runs before
the behavioral tasks and feeds the probe bank (lab/spikes/probe-bank/README.md).

Pseudocode:

    anchors = paired states over the anchor mix at every depth in the grid (one pass per model)
    held-out 10% of pairs
    for (ld, lh) in grid x grid:  r2 / centered cosine for rotation, ridge, random rotation, shuffled rotation
    at the matched-depth diagonal: anchor-count curve (N = 2^k pairs) and PCA curve (k = 16 .. d)
    domain transfer: fit on web only, score on code and agent held-out pairs (coverage law)
"""

from __future__ import annotations

import torch

from .. import align, data, extract
from ..runlog import Run
from .common import load_donors, load_host, short


def _split(X, Y, seed):
    n = X.shape[0]
    p = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return (X[p[n // 10:]], Y[p[n // 10:]]), (X[p[: n // 10]], Y[p[: n // 10]])


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    host = load_host(cfg)
    run.pin("host", host.pin())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    by_dom = {d: data.texts(cfg.data.corpora[d], int(n), seed=cfg.seed) for d, n in cfg.frame.anchor_mix.items() if n}
    out = {"grid": [], "anchor_curve": [], "pca_curve": [], "domain": []}
    lh_list = sorted({host.layer_at_depth(f) for f in t.depth_grid})
    for donor in load_donors(cfg):
        dn = short(donor.name)
        run.pin(f"donor/{dn}", donor.pin())
        ld_list = sorted({donor.layer_at_depth(f) for f in t.depth_grid})
        per = {d: extract.paired_anchors_multi(donor, ld_list, host, lh_list, txts, per_doc=cfg.frame.per_doc,
                                               max_len=cfg.frame.max_len, seed=cfg.seed) for d, txts in by_dom.items()}
        Xall = {l: torch.cat([per[d][0][l] for d in per]) for l in ld_list}
        Yall = {l: torch.cat([per[d][1][l] for d in per]) for l in lh_list}
        for ld in ld_list:
            for lh in lh_list:
                (Xt, Yt), (Xh, Yh) = _split(Xall[ld], Yall[lh], cfg.seed)
                row = {"donor": dn, "ld": ld, "lh": lh, "ld_frac": (ld + 1) / donor.n_layers,
                       "lh_frac": (lh + 1) / host.n_layers, "lh_type": host.layer_types()[lh]}
                for kind in ("rotation", "ridge", "random_rotation", "shuffled_rotation"):
                    m = align.fit(kind, Xt.to(dev), Yt.to(dev), scale=cfg.frame.scale, alpha=cfg.frame.ridge_alpha,
                                  seed=cfg.seed)
                    row[kind] = align.map_quality(m, Xh.to(dev), Yh.to(dev))
                out["grid"].append(row)
                run.log({f"r2/{dn}/ld{ld}_lh{lh}/{k}": row[k]["r2"] for k in ("rotation", "ridge", "random_rotation")})
        for f in t.depth_grid:
            ld, lh = donor.layer_at_depth(f), host.layer_at_depth(f)
            (Xt, Yt), (Xh, Yh) = _split(Xall[ld], Yall[lh], cfg.seed)
            for k in t.anchor_counts:
                if k > Xt.shape[0]:
                    continue
                m = align.fit_rotation(Xt[:k].to(dev), Yt[:k].to(dev), scale=cfg.frame.scale)
                out["anchor_curve"].append({"donor": dn, "depth": f, "n": k, **align.map_quality(m, Xh.to(dev), Yh.to(dev))})
            for k in t.pca_dims:
                if k >= min(Xt.shape[1], Yt.shape[1]):
                    continue
                m = align.fit_rotation(Xt.to(dev), Yt.to(dev), scale=cfg.frame.scale, pca_dims=k)
                out["pca_curve"].append({"donor": dn, "depth": f, "k": k, **align.map_quality(m, Xh.to(dev), Yh.to(dev))})
            if "web" in per:
                m = align.fit_rotation(per["web"][0][ld].to(dev), per["web"][1][lh].to(dev), scale=cfg.frame.scale)
                for d in per:
                    out["domain"].append({"donor": dn, "depth": f, "fit": "web", "eval": d,
                                          **align.map_quality(m, per[d][0][ld].to(dev), per[d][1][lh].to(dev))})
        del donor
    run.finish(out)
    return out
