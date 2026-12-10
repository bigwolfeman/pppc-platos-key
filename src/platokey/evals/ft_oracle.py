"""Fine-tune oracle imitation: "as if fine-tuned on the project, without weight updates".

A LoRA fine-tune of the host on the project corpus is the ORACLE: it defines the target behavior and is used only as
a teacher and a ceiling. It is never the deployed memory (the host stays frozen). Owner decision recorded in
docs/start-here.md: this use is allowed as a measuring stick.

Experiment: lab/experiments/planned/2026-12-10-fine-tune-oracle-imitation.md

Pseudocode:

    corpus = n project documents (QuALITY articles); test = their MCQ questions, closed book (no document)
    oracle = LoRA(host) trained on the corpus text                     gate: oracle beats base, closed book
    arms on the frozen base host, closed book:
        base                      nothing
        mean_delta(alpha)         state(l) += alpha * mean_corpus(h_oracle(l) - h_base(l)) at chosen layers
        memory_oracle_teacher     one M for the corpus, self-study with the ORACLE (no context) as teacher
        memory_host_teacher       one M for the corpus, self-study with host-with-chunk as teacher (current PPPC)
        oracle                    the fine-tune itself (ceiling)
    recovered(arm) = (arm - base) / (oracle - base)
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch

from .. import hooks, memtok, scoring, stats
from ..models import load
from ..positions import encode
from ..runlog import Run
from .common import load_host
from .memory_tokens import chunks, docs_from_items
from .reader_transfer import LETTERS, build_prompt


def train_lora(cfg, corpus: list[str], log):
    from peft import LoraConfig, get_peft_model
    t = cfg.task
    m = load(cfg.models.host)
    for p in m.model.parameters():
        p.requires_grad_(False)
    pm = get_peft_model(m.model, LoraConfig(r=t.lora_r, lora_alpha=2 * t.lora_r, target_modules="all-linear",
                                            lora_dropout=0.0))
    pm.train()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=t.lora_lr)
    seqs = []
    for doc in corpus:
        ids = encode(m.tok, doc).input_ids
        seqs += [ids[i:i + t.lora_seq] for i in range(0, len(ids), t.lora_seq) if len(ids[i:i + t.lora_seq]) > 32]
    step = 0
    for ep in range(t.lora_epochs):
        g = torch.Generator().manual_seed(cfg.seed + ep)
        for i in torch.randperm(len(seqs), generator=g).tolist():
            x = seqs[i].to(m.device)[None]
            loss = pm(input_ids=x, labels=x).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 20 == 0:
                log({"lora/loss": float(loss)}, step)
            step += 1
    pm.eval()
    for p in pm.parameters():
        p.requires_grad_(False)
    m.model = pm
    return m


@torch.no_grad()
def _mcq(m, prompt, n, deltas=None, M=None):
    if M is not None:
        return memtok.mcq_with_memory(m, M, prompt, n)
    ids = encode(m.tok, prompt).input_ids
    opt = scoring.single_token_ids(m.tok, [" " + LETTERS[i] for i in range(n)])
    with contextlib.ExitStack() as st:
        for l, d in (deltas or {}).items():
            st.enter_context(hooks.patch(m.model, l, hooks.add_at(d)))
        logits = m.model(input_ids=ids.to(m.device)[None], use_cache=False, logits_to_keep=1).logits[0, -1].float()
    return int(logits[opt].argmax())


@torch.no_grad()
def mean_deltas(base, oracle, corpus, layers, max_len):
    acc = {l: None for l in layers}
    n = 0
    for doc in corpus:
        ids = encode(base.tok, doc, max_len=max_len).input_ids[None]
        hb = hooks.run_capture(base.model, ids.to(base.device), layers)
        ho = hooks.run_capture(oracle.model, ids.to(oracle.device), layers, early_exit=False)
        for l in layers:
            d = (ho[l][0].float() - hb[l][0].float().to(ho[l].device)).sum(0)
            acc[l] = d if acc[l] is None else acc[l] + d
        n += ids.shape[1]
    return {l: (v / n).cpu() for l, v in acc.items()}


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    from .. import data
    docs = docs_from_items(data.qa_items(cfg.data.qa[t.dataset], None), t.n_docs)
    corpus = [d["text"] for d in docs]
    items = [(d, it) for d in docs for it in d["items"]]
    base = load_host(cfg)
    run.pin("host", base.pin())
    oracle = train_lora(cfg, corpus, run.log)
    rows = []
    for d, it in items:
        p, _ = build_prompt(it, None)
        n = len(it["options"])
        rows.append({"doc": d["id"], "base": float(_mcq(base, p, n) == it["answer_index"]),
                     "oracle": float(_mcq(oracle, p, n) == it["answer_index"])})
    gate = stats.paired_diff([r["oracle"] for r in rows], [r["base"] for r in rows], clusters=[r["doc"] for r in rows])
    run.log({"gate/oracle_minus_base": gate["mean"]})
    if not gate["above_zero"]:
        run.finish({"gate_failed": "oracle does not beat base closed-book", "gate": gate})
        raise RuntimeError(f"GATE: oracle - base = {gate}; raise lora_epochs or add paraphrased corpus copies")

    layers = sorted({base.layer_at_depth(f) for f in t.delta_depths})
    deltas = mean_deltas(base, oracle, corpus, layers, t.max_len)
    qs = []
    for d in docs:
        for ch in chunks(d["text"], t.chunk_chars):
            qs += [(ch, q) for q in memtok.write_questions(base, ch, t.q_per_chunk)]
    tg_or = [x for x in (memtok.teacher_target(oracle, None, q, t.topk, t.max_answer) for _, q in qs) if x]
    tg_host = [x for x in (memtok.teacher_target(base, ch, q, t.topk, t.max_answer) for ch, q in qs) if x]
    M_or, _ = memtok.fit(base, tg_or, t.m, t.steps, t.lr, t.batch, cfg.seed)
    M_host, _ = memtok.fit(base, tg_host, t.m, t.steps, t.lr, t.batch, cfg.seed)
    torch.save({"M_oracle_teacher": M_or, "M_host_teacher": M_host, "deltas": deltas}, Path(run.out) / "carriers.pt")

    for (d, it), r in zip(items, rows):
        p, _ = build_prompt(it, None)
        n = len(it["options"])
        for a in t.delta_alphas:
            r[f"mean_delta:{a}"] = float(_mcq(base, p, n, {l: a * v for l, v in deltas.items()}) == it["answer_index"])
        r["memory_oracle_teacher"] = float(_mcq(base, p, n, M=M_or) == it["answer_index"])
        r["memory_host_teacher"] = float(_mcq(base, p, n, M=M_host) == it["answer_index"])
    (Path(run.out) / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    arms = [k for k in rows[0] if k != "doc"]
    acc = {k: sum(r[k] for r in rows) / len(rows) for k in arms}
    span = max(1e-6, acc["oracle"] - acc["base"])
    summ = {"accuracy": acc, "recovered": {k: (acc[k] - acc["base"]) / span for k in arms}, "gate": gate}
    best_delta = max((k for k in arms if k.startswith("mean_delta")), key=lambda k: acc[k])
    cl = [r["doc"] for r in rows]
    summ["memory_oracle_vs_best_delta"] = stats.paired_diff([r["memory_oracle_teacher"] for r in rows],
                                                            [r[best_delta] for r in rows], clusters=cl)
    summ["memory_oracle_vs_memory_host"] = stats.paired_diff([r["memory_oracle_teacher"] for r in rows],
                                                             [r["memory_host_teacher"] for r in rows], clusters=cl)
    run.log({f"acc/{k}": v for k, v in acc.items()})
    run.finish({"summary": summ, "n_questions": len(rows)})
    return summ
