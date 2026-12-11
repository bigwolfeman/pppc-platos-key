"""Frame sweep: map quality by layer pair, map family, anchor count, PCA dims and anchor domain. Cheap; runs before
the behavioral tasks and feeds the probe bank (lab/spikes/probe-bank/README.md).

Pseudocode:

    reserve 10% of documents per domain before extracting any pairs
    anchors = paired states over the anchor mix at every depth in the grid (one pass per model)
    for (ld, lh) in grid x grid:  r2 / centered cosine for rotation, ridge, random rotation, shuffled rotation
    at the matched-depth diagonal: anchor-count curve (N = 2^k pairs) and PCA curve (k = 16 .. d)
    domain transfer: fit on web only, score on code and agent held-out pairs (coverage law)
"""

from __future__ import annotations

import torch

from .. import align, data, extract
from ..runlog import Run
from .common import check_prefixes, load_donors, load_host, short


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    mix = {d: int(n) for d, n in cfg.frame.anchor_mix.items() if n}
    if any(n < 2 for n in mix.values()):
        raise ValueError("frame_sweep needs at least two documents per active domain")
    reserved = {d: max(1, n // 10) for d, n in mix.items()}
    train = {d: n - reserved[d] for d, n in mix.items()}
    fit, holdout, manifest = data.document_split(cfg.data.corpora, train, reserved, cfg.seed)
    host = load_host(cfg)
    check_prefixes(host, fit, holdout, cfg.frame.max_len)
    run.pin("host", host.pin())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"grid": [], "anchor_curve": [], "pca_curve": [], "domain": [], "document_split": manifest}
    lh_list = sorted({host.layer_at_depth(f) for f in t.depth_grid})
    for donor in load_donors(cfg):
        dn = short(donor.name)
        run.pin(f"donor/{dn}", donor.pin())
        ld_list = sorted({donor.layer_at_depth(f) for f in t.depth_grid})
        check_prefixes(donor, fit, holdout, cfg.frame.max_len)

        per, held = {}, {}
        for domains, pairs in ((fit, per), (holdout, held)):
            for d, docs in domains.items():
                pairs[d] = extract.paired_anchors_multi(donor, ld_list, host, lh_list, docs, per_doc=cfg.frame.per_doc,
                                                       max_len=cfg.frame.max_len, seed=cfg.seed)
        # Shuffle only the training pairs so small anchor curves mix the domains.
        n = sum(x[ld_list[0]].shape[0] for x, _ in per.values())
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed))
        Xtrain = {l: torch.cat([x[l] for x, _ in per.values()])[perm] for l in ld_list}
        Ytrain = {l: torch.cat([y[l] for _, y in per.values()])[perm] for l in lh_list}
        Xtest = {l: torch.cat([x[l] for x, _ in held.values()]) for l in ld_list}
        Ytest = {l: torch.cat([y[l] for _, y in held.values()]) for l in lh_list}
        for ld in ld_list:
            for lh in lh_list:
                Xt, Yt, Xh, Yh = Xtrain[ld], Ytrain[lh], Xtest[ld], Ytest[lh]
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
            Xt, Yt, Xh, Yh = Xtrain[ld], Ytrain[lh], Xtest[ld], Ytest[lh]
            for k in t.anchor_counts:
                if k > Xt.shape[0]:
                    continue
                m = align.fit_rotation(Xt[:k].to(dev), Yt[:k].to(dev), scale=cfg.frame.scale)
                quality = align.map_quality(m, Xh.to(dev), Yh.to(dev))
                quality["n_holdout"] = quality.pop("n")
                out["anchor_curve"].append({"donor": dn, "depth": f, "n": k, **quality})
            for k in t.pca_dims:
                if k >= min(Xt.shape[1], Yt.shape[1]):
                    continue
                m = align.fit_rotation(Xt.to(dev), Yt.to(dev), scale=cfg.frame.scale, pca_dims=k)
                out["pca_curve"].append({"donor": dn, "depth": f, "k": k, **align.map_quality(m, Xh.to(dev), Yh.to(dev))})
            if "web" in per:
                m = align.fit_rotation(per["web"][0][ld].to(dev), per["web"][1][lh].to(dev), scale=cfg.frame.scale)
                for d in held:
                    out["domain"].append({"donor": dn, "depth": f, "fit": "web", "eval": d,
                                          **align.map_quality(m, held[d][0][ld].to(dev), held[d][1][lh].to(dev))})
        del donor
    run.finish(out)
    return out
