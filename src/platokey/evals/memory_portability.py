"""Memory portability: move memory tokens fitted on host A into host B with a closed-form map of the input-embedding
spaces. This is the "months of memory survive a model upgrade" test.

Experiment: lab/experiments/planned/2026-12-10-memory-portability-across-versions.md

Pseudocode:

    shared = token strings in both vocabularies (all ids when the tokenizers are the same)
    X = E_A[shared], Y = E_B[shared]                       # input embedding rows, free paired anchors
    map = rotation+scale (and ridge) fitted on X -> Y; optional chain A -> C -> B
    for each document memory M_A (from a memory_tokens run on A):
        arms on B: none | map(M_A own doc) | map(M_A other doc) | random at map(M_A) norms |
                   native M_B (memory_tokens run on B, if given) | full article in context
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .. import align, data, memtok, stats
from ..models import load
from ..runlog import Run
from .common import load_host, short
from .memory_tokens import docs_from_items
from .reader_transfer import build_prompt


def _shared_rows(a, b, n: int, seed: int):
    va, vb = a.tok.get_vocab(), b.tok.get_vocab()
    common = sorted(set(va) & set(vb))
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(len(common), generator=g)[:n].tolist()
    ia = torch.tensor([va[common[i]] for i in pick])
    ib = torch.tensor([vb[common[i]] for i in pick])
    Ea = a.model.get_input_embeddings().weight
    Eb = b.model.get_input_embeddings().weight
    return Ea[ia.to(Ea.device)].float().cpu(), Eb[ib.to(Eb.device)].float().cpu(), len(common)


def _load_mems(d: str, teacher: str) -> dict[str, torch.Tensor]:
    out = {}
    for p in sorted(Path(d).glob(f"*__{teacher}.pt")):
        rec = torch.load(p, map_location="cpu", weights_only=False)
        out[rec["doc"]] = rec["M"]
    if not out:
        raise FileNotFoundError(f"no memories for teacher {teacher!r} in {d}")
    return out


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    B = load_host(cfg)                       # target host
    A = load(t.source)                       # host the memories were fitted on
    run.pin("target", B.pin())
    run.pin("source", A.pin())
    X, Y, n_common = _shared_rows(A, B, t.n_anchor_tokens, cfg.seed)
    run.pin("shared_vocab", n_common)
    maps = {"rotation": align.fit_rotation(X, Y, scale=cfg.frame.scale),
            "ridge": align.fit_ridge(X, Y, alpha=cfg.frame.ridge_alpha)}
    if t.get("via"):
        C = load(t.via)
        X1, Y1, _ = _shared_rows(A, C, t.n_anchor_tokens, cfg.seed)
        X2, Y2, _ = _shared_rows(C, B, t.n_anchor_tokens, cfg.seed)
        maps["chain_rotation"] = align.fit_rotation(X1, Y1, scale=cfg.frame.scale).then(
            align.fit_rotation(X2, Y2, scale=cfg.frame.scale))
        run.pin("via", C.pin())
        del C
    del A
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mems = _load_mems(t.memories_dir, t.teacher)
    native = _load_mems(t.target_memories_dir, t.teacher) if t.get("target_memories_dir") else {}
    docs = [d for d in docs_from_items(data.qa_items(cfg.data.qa[t.dataset], None), t.n_docs) if d["id"] in mems]
    ids = [d["id"] for d in docs]
    rows = []
    for di, d in enumerate(docs):
        other = ids[(di + 1) % len(ids)]
        for it in d["items"]:
            p, _ = build_prompt(it, None)
            pf, _ = build_prompt(it, d["text"])
            n = len(it["options"])

            def hit(M, prompt=p, n=n, gold=it["answer_index"]):
                return float(memtok.mcq_with_memory(B, M, prompt, n) == gold)

            row = {"doc": d["id"], "none": hit(None), "full_context": hit(None, pf)}
            for k, m in maps.items():
                Mo = m(mems[d["id"]])
                row[f"mapped_own:{k}"] = hit(Mo)
                row[f"mapped_other:{k}"] = hit(m(mems[other]))
                row[f"random:{k}"] = hit(memtok.random_like(Mo, cfg.seed))
            if d["id"] in native:
                row["native_target"] = hit(native[d["id"]])
            rows.append(row)
    (Path(run.out) / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    arms = sorted({k for r in rows for k in r} - {"doc"})
    summ = {k: sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows)) for k in arms}
    cl = [r["doc"] for r in rows]
    for k in maps:
        summ[f"mapped_own_vs_other:{k}"] = stats.paired_diff([r[f"mapped_own:{k}"] for r in rows],
                                                             [r[f"mapped_other:{k}"] for r in rows], clusters=cl)
    run.log({k: v for k, v in summ.items() if isinstance(v, float)})
    run.finish({"summary": summ, "source": short(t.source.name), "n_questions": len(rows)})
    return summ
