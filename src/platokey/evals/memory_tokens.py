"""Memory tokens on public long documents, with a host teacher and a stronger teacher.

Experiment: lab/experiments/planned/2026-12-10-stronger-teacher-memory-tokens.md

Pseudocode:

    for each document (QuALITY article; its own MCQ questions are the test and never reach a fit):
        chunks = split(article)
        questions = writer(chunk) for each chunk            # writer = host or donor (config)
        for teacher in [host, donor]:                       # donor must share the host vocabulary
            targets = teacher([chunk; q]) top-K + tail      # self-study targets
            M[doc, teacher] = fit(host frozen, targets)
    eval each document's MCQ questions on the host (anchor: 1 / n_options):
        none | own memory (host teacher) | own memory (donor teacher) | other document's memory (rolled) |
        random memory at fitted norms | full article in context (ceiling)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch

from .. import data, memtok, stats
from ..models import same_vocab
from ..runlog import Run
from .common import load_donors, load_host, short
from .reader_transfer import build_prompt


def chunks(text: str, size: int) -> list[str]:
    paras, out, cur = text.split("\n"), [], ""
    for p in paras:
        if len(cur) + len(p) > size and cur:
            out.append(cur)
            cur = ""
        cur += p + "\n"
    if cur.strip():
        out.append(cur)
    return out


def docs_from_items(items: list[dict], n_docs: int) -> list[dict]:
    by = defaultdict(list)
    for it in items:
        by[it["evidence"]].append(it)
    docs = [{"id": f"doc{i:04d}", "text": ev, "items": its} for i, (ev, its) in enumerate(by.items())]
    return docs[:n_docs]


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    host = load_host(cfg)
    run.pin("host", host.pin())
    donor = next(load_donors(cfg)) if t.teachers != ["host"] or t.writer == "donor" else None
    if donor is not None:
        run.pin("donor", donor.pin())
        if "donor" in t.teachers and not same_vocab(host, donor):
            raise ValueError("donor teacher needs the host vocabulary (bucket KL over shared token ids)")
    docs = docs_from_items(data.qa_items(cfg.data.qa[t.dataset], None), t.n_docs)
    writer = donor if t.writer == "donor" else host
    out = Path(run.out) / "memories"
    out.mkdir(parents=True, exist_ok=True)

    mems: dict[tuple[str, str], torch.Tensor] = {}
    for d in docs:
        qs = []
        for ch in chunks(d["text"], t.chunk_chars):
            qs += [(ch, q) for q in memtok.write_questions(writer, ch, t.q_per_chunk)]
        for teacher_name in t.teachers:
            teacher = host if teacher_name == "host" else donor
            tg = [x for x in (memtok.teacher_target(teacher, ch, q, t.topk, t.max_answer) for ch, q in qs) if x]
            M, curve = memtok.fit(host, tg, t.m, t.steps, t.lr, t.batch, seed=cfg.seed,
                                  log=lambda m, s, dn=d["id"], tn=teacher_name: run.log({f"{dn}/{tn}/kl": m["memtok/kl"]}))
            mems[(d["id"], teacher_name)] = M
            torch.save({"M": M, "doc": d["id"], "teacher": teacher_name, "host": host.pin(), "curve": curve,
                        "n_targets": len(tg)}, out / f"{d['id']}__{teacher_name}.pt")
            run.log({f"fit/{teacher_name}/kl_first": curve[0], f"fit/{teacher_name}/kl_last": curve[-1]})

    rows = []
    ids = [d["id"] for d in docs]
    for di, d in enumerate(docs):
        other = ids[(di + 1) % len(ids)]
        for it in d["items"]:
            p_none, _ = build_prompt(it, None)
            p_full, _ = build_prompt(it, d["text"])
            n = len(it["options"])
            row = {"doc": d["id"], "q": it["question"][:80],
                   "none": float(memtok.mcq_with_memory(host, None, p_none, n) == it["answer_index"]),
                   "full_context": float(memtok.mcq_with_memory(host, None, p_full, n) == it["answer_index"])}
            for tn in t.teachers:
                M = mems[(d["id"], tn)]
                row[f"own:{tn}"] = float(memtok.mcq_with_memory(host, M, p_none, n) == it["answer_index"])
                row[f"other:{tn}"] = float(memtok.mcq_with_memory(host, mems[(other, tn)], p_none, n) == it["answer_index"])
                row[f"random:{tn}"] = float(memtok.mcq_with_memory(host, memtok.random_like(M, cfg.seed), p_none, n)
                                            == it["answer_index"])
            rows.append(row)
    (Path(run.out) / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    arms = [k for k in rows[0] if k not in ("doc", "q")]
    summ = {k: sum(r[k] for r in rows) / len(rows) for k in arms}
    cl = [r["doc"] for r in rows]
    for tn in t.teachers:
        summ[f"own:{tn}_vs_other"] = stats.paired_diff([r[f"own:{tn}"] for r in rows], [r[f"other:{tn}"] for r in rows],
                                                       clusters=cl)
    if "donor" in t.teachers and "host" in t.teachers:
        summ["donor_teacher_vs_host_teacher"] = stats.paired_diff([r["own:donor"] for r in rows],
                                                                  [r["own:host"] for r in rows], clusters=cl)
    run.log({k: v for k, v in summ.items() if isinstance(v, float)})
    run.finish({"summary": summ, "n_docs": len(docs), "n_questions": len(rows),
                "donor": short(donor.name) if donor else None})
    return summ
