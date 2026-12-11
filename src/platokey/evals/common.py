"""Shared plumbing for eval tasks: model sets, anchor texts, layer pairs, frame maps with a disk cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .. import align, data, extract
from ..models import Loaded, load


def short(name: str) -> str:
    return name.rstrip("/").split("/")[-1]


def load_host(cfg) -> Loaded:
    return load(cfg.models.host)


def load_donors(cfg):
    """Yield donors one at a time; each is freed when the caller drops it (big donors do not share a GPU)."""
    for d in cfg.models.donors:
        m = load(d)
        yield m
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def anchor_texts(cfg) -> list[str]:
    """Anchor mix for frame fitting. Coverage law (Armstrong 2611.12675, TransLatent 2612.09098): a map carries only
    what its anchors cover, so the mix includes code and agent trajectories, not only web text."""
    out = []
    for src, n in cfg.frame.anchor_mix.items():
        if n:
            out += data.texts(cfg.data.corpora[src], int(n), seed=cfg.seed)
    return out


def check_prefixes(model: Loaded, fit: dict, holdout: dict, max_len: int) -> None:
    """Reject identical model inputs across partitions, including matches caused by token truncation."""
    def hashes(domains):
        for texts in domains.values():
            for text in texts:
                ids = model.tok(text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
                yield hashlib.sha256(json.dumps(ids).encode()).digest()

    overlap = set(hashes(fit)).intersection(hashes(holdout))
    if overlap:
        raise ValueError(f"{model.name}: {len(overlap)} duplicate token prefixes across fit and holdout")


def layer_pairs(cfg, a: Loaded, b: Loaded) -> list[tuple[int, int]]:
    """Explicit (la, lb) pairs, or matched relative depths from cfg.frame.depths."""
    if cfg.frame.get("layer_pairs"):
        return [tuple(p) for p in cfg.frame.layer_pairs]
    return [(a.layer_at_depth(f), b.layer_at_depth(f)) for f in cfg.frame.depths]


def _cache_key(a: Loaded, la: int, b: Loaded, lb: int, kind: str, cfg) -> str:
    blob = json.dumps({"a": a.pin(), "la": la, "b": b.pin(), "lb": lb, "kind": kind,
                       "frame": OmegaConf.to_container(cfg.frame, resolve=True), "seed": cfg.seed}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def frame_map(cfg, a: Loaded, la: int, b: Loaded, lb: int, kind: str = "rotation",
              anchors: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[align.LinearMap, dict]:
    """Fit (or load from cfg.frame.cache_dir) a map from a's state(la) to b's state(lb).
    Returns a position-level diagnostic on 10% of anchor pairs, not a document holdout."""
    cache = Path(cfg.frame.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    key = _cache_key(a, la, b, lb, kind, cfg)
    p = cache / f"{short(a.name)}_L{la}__{short(b.name)}_L{lb}__{kind}__{key}.pt"
    if p.exists():
        d = torch.load(p, map_location="cpu", weights_only=False)
        return align.LinearMap.from_state_dict(d["map"]), d["quality"]
    if anchors is None:
        X, Y = extract.paired_anchors(a, la, b, lb, anchor_texts(cfg), per_doc=cfg.frame.per_doc,
                                      max_len=cfg.frame.max_len, seed=cfg.seed)
    else:
        X, Y = anchors
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed))
    ho, tr = perm[: n // 10], perm[n // 10:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt, Yt = X[tr].to(dev), Y[tr].to(dev)
    m = align.fit(kind, Xt, Yt, scale=cfg.frame.scale, alpha=cfg.frame.ridge_alpha, seed=cfg.seed,
                  pca_dims=cfg.frame.get("pca_dims"))
    q = align.map_quality(m, X[ho].to(dev), Y[ho].to(dev))
    m.W, m.mu_src, m.mu_tgt = m.W.cpu(), m.mu_src.cpu(), m.mu_tgt.cpu()
    torch.save({"map": m.state_dict(), "quality": q}, p)
    return m, q


def stack_result(rows: list[dict], keys: list[str]) -> dict[str, list]:
    return {k: [r[k] for r in rows] for k in keys}
