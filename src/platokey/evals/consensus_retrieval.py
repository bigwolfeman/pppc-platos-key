"""Consensus keys: does averaging several models' frame-mapped states give a more concept-level key than any single
model? PAWS hard negatives share almost all words with their pair, so word matching fails there by construction.

Experiment: lab/experiments/planned/2026-12-10-consensus-keys-concept-matching.md

Pseudocode:

    for each model m and depth f:  k_m(s) = mean-pooled state_m(layer at f)(s)      # one vector per sentence
    map every k_m into the host frame with a rotation fitted on anchor token states   (host: identity)
    z_m(s) = normalize(map_m(k_m(s)) - mu_host)
    consensus(s) = mean_m z_m(s)                                    # a rotation alone cannot change cosine
    relative_m(s) = [cos(k_m(s) - mu_m, k_m(a) - mu_m) for a in anchor sentences]   # model-free coordinates
    rel_consensus(s) = mean_m normalize(relative_m(s))
    floor: bag of words = mean of host input embeddings (state(-1))
    metrics: PAWS AUROC of cos(a, b) for paraphrase vs hard non-paraphrase (anchor 0.5)
             retrieval hit@1 of b given a, gallery = every b                (anchor 1/gallery size)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .. import align, batching, data, extract, hooks, stats
from ..runlog import Run
from .common import anchor_texts, load_donors, load_host, short


@torch.no_grad()
def pooled_keys(m, sentences: list[str], layer: int, bs: int, max_len: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(sentences), bs):
        b = batching.make_batch(m.tok, sentences[i:i + bs], m.tok.pad_token_id, max_len=max_len)
        ids, mask = b.ids.to(m.device), b.mask.to(m.device)
        with hooks.capture(m.model, [layer], stop_after=None if layer == -1 else layer) as cap:
            try:
                m.model(input_ids=ids, attention_mask=mask, use_cache=False)
            except hooks.StopForward:
                pass
        h = cap[layer].float()
        w = mask[..., None].float()
        out.append(((h * w).sum(1) / w.sum(1)).cpu())
    return torch.cat(out)


def _metrics(Z: torch.Tensor, n_pairs: int, labels: np.ndarray, seed: int) -> dict:
    """Z: [2N, d] normalized keys, rows [0:N] = a sentences, [N:2N] = b sentences."""
    A, B = Z[:n_pairs], Z[n_pairs:]
    cos = (A * B).sum(1).numpy()
    au = stats.auroc(cos[labels == 1], cos[labels == 0])
    rng = np.random.default_rng(seed)
    boots = []
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    for _ in range(1000):
        boots.append(stats.auroc(cos[rng.choice(pos, pos.size)], cos[rng.choice(neg, neg.size)]))
    q = A[torch.from_numpy(pos)] @ B.T                     # gallery: every b
    hits = (q.argmax(1).numpy() == pos).astype(float)
    return {"auroc": au, "auroc_lo": float(np.quantile(boots, 0.025)), "auroc_hi": float(np.quantile(boots, 0.975)),
            "hit1": float(hits.mean()), "hits": hits, "cos": cos}


def _norm(x, mu):
    return F.normalize(x - mu, dim=-1)


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    prs = data.pairs(cfg.data.pairs, t.n_pairs)
    labels = np.array([p["label"] for p in prs])
    sents = [p["a"] for p in prs] + [p["b"] for p in prs]
    anchors_sent = [x[: t.anchor_chars] for x in data.texts(cfg.data.corpora.web, t.n_rel_anchors, seed=cfg.seed + 7)]
    texts = anchor_texts(cfg)
    host = load_host(cfg)
    run.pin("host", host.pin())
    H = short(host.name)
    lh_list = [host.layer_at_depth(f) for f in t.depths]

    z, rel = {}, {}                      # (model, depth_index) -> [2N, d] / [2N, K]
    hk = {}
    for di, lh in enumerate(lh_list):
        k = pooled_keys(host, sents, lh, t.batch_size)
        a = pooled_keys(host, anchors_sent, lh, t.batch_size)
        mu = k.mean(0)
        hk[di] = mu
        z[(H, di)] = _norm(k, mu)
        rel[(H, di)] = F.normalize(_norm(k, mu) @ _norm(a, mu).T, dim=-1)
    bow = F.normalize(pooled_keys(host, sents, -1, t.batch_size), dim=-1)
    results = {"bag_of_words_floor": {k: v for k, v in _metrics(bow, len(prs), labels, cfg.seed).items()
                                      if k not in ("hits", "cos")}}
    floor_hits = _metrics(bow, len(prs), labels, cfg.seed)["hits"]

    for donor in load_donors(cfg):
        dn = short(donor.name)
        run.pin(f"donor/{dn}", donor.pin())
        ld_list = [donor.layer_at_depth(f) for f in t.depths]
        Xw, Yw = extract.paired_anchors_multi(donor, sorted(set(ld_list)), host, sorted(set(lh_list)), texts,
                                              per_doc=cfg.frame.per_doc, max_len=cfg.frame.max_len, seed=cfg.seed)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for di, (ld, lh) in enumerate(zip(ld_list, lh_list)):
            m = align.fit_rotation(Xw[ld].to(dev), Yw[lh].to(dev), scale=cfg.frame.scale)
            k = pooled_keys(donor, sents, ld, t.batch_size)
            a = pooled_keys(donor, anchors_sent, ld, t.batch_size)
            z[(dn, di)] = _norm(m(k.to(dev)).cpu(), hk[di])
            mu_d = k.mean(0)
            rel[(dn, di)] = F.normalize(_norm(k, mu_d) @ _norm(a, mu_d).T, dim=-1)
        del donor

    models = sorted({mm for mm, _ in z})
    for di, f in enumerate(t.depths):
        res, hits = {}, {}
        for mm in models:
            r = _metrics(z[(mm, di)], len(prs), labels, cfg.seed)
            hits[mm] = r["hits"]
            res[f"single:{mm}"] = {k: v for k, v in r.items() if k not in ("hits", "cos")}
        cons = F.normalize(torch.stack([z[(mm, di)] for mm in models]).mean(0), dim=-1)
        r = _metrics(cons, len(prs), labels, cfg.seed)
        hits["consensus"] = r["hits"]
        res["consensus:all"] = {k: v for k, v in r.items() if k not in ("hits", "cos")}
        others = [mm for mm in models if mm != H]
        if others:
            c2 = F.normalize(torch.stack([z[(mm, di)] for mm in others]).mean(0), dim=-1)
            res["consensus:donors_only"] = {k: v for k, v in _metrics(c2, len(prs), labels, cfg.seed).items()
                                            if k not in ("hits", "cos")}
        for mm in models:
            res[f"relative:{mm}"] = {k: v for k, v in _metrics(rel[(mm, di)], len(prs), labels, cfg.seed).items()
                                     if k not in ("hits", "cos")}
        rc = F.normalize(torch.stack([rel[(mm, di)] for mm in models]).mean(0), dim=-1)
        res["relative_consensus:all"] = {k: v for k, v in _metrics(rc, len(prs), labels, cfg.seed).items()
                                         if k not in ("hits", "cos")}
        best = max(models, key=lambda mm: res[f"single:{mm}"]["auroc"])
        res["best_single"] = best
        res["consensus_vs_best_single_hit1"] = stats.paired_diff(hits["consensus"], hits[best])
        res["host_vs_bag_of_words_hit1"] = stats.paired_diff(hits[H], floor_hits)
        results[f"depth_{f}"] = res
        run.log({f"auroc/d{f}/{k}": v["auroc"] for k, v in res.items() if isinstance(v, dict) and "auroc" in v})
    run.finish(results)
    return results
