"""Memory tokens: m vectors in the host's input-embedding space, fitted by self-study (the current PPPC carrier).

Pseudocode (self-study, tail-bucket KL):

    writer reads each chunk and writes k questions
    teacher (with the document or chunk in context, or a fine-tuned oracle with no context) answers each question;
        keep its top-K log-probs per answer token plus one tail bucket (the rest of the mass)
    student = frozen host reading [M; question; teacher answer]  (M trainable, host frozen)
    loss = KL(teacher || student) over K+1 buckets per answer token
    M initialised from random vocabulary embedding rows; Adam on M only (fp32 master, bf16 forward)

The teacher and student must share a vocabulary (same tokenizer). Qwen3.5 and Qwen3.6 sizes do; check with
models.same_vocab before you mix them.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import scoring
from .models import Loaded
from .positions import encode


@dataclass
class Target:
    prompt_ids: torch.Tensor      # [P] question prompt (student side, after M)
    answer_ids: torch.Tensor      # [A]
    topk_idx: torch.Tensor        # [A, K]
    topk_logp: torch.Tensor       # [A, K] teacher log-probs (fp32)


def write_questions(writer: Loaded, chunk: str, k: int, max_new: int = 256) -> list[str]:
    p = (f"Passage:\n{chunk}\n\nWrite {k} different questions that test understanding of this passage. "
         "Mix detail questions and questions about the gist. One question per line, no numbering.\nQuestions:\n")
    out = _strip_think(scoring.greedy(writer, encode(writer.tok, p).input_ids, max_new))
    qs = [q.strip(" -*0123456789.").strip() for q in out.split("\n")]
    return [q for q in qs if q.endswith("?") and len(q) > 10][:k]


def _strip_think(text: str) -> str:
    """Qwen3.5/3.6 may open with an (often empty) <think> block, or a leading blank line, even in raw-text prompts.
    Drop a closed block, and cut at an unclosed one. Found on the H100 smoke: the 27B teacher answered
    '\\n\\n<think>\\n\\n</think>\\n\\n...' so the first line was empty and every target was dropped."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.split("<think>")[0]


def _first_line(text: str) -> str:
    """First non-empty line of the answer after removing think blocks."""
    for line in _strip_think(text).split("\n"):
        if line.strip():
            return line.strip()
    return ""


def q_prompt(q: str) -> str:
    return f"Question: {q}\nAnswer:"


@torch.no_grad()
def teacher_target(teacher: Loaded, context: str | None, q: str, topk: int, max_answer: int) -> Target | None:
    """Teacher answers q (greedy), then its per-token distributions over that answer are recorded."""
    pre = (f"Document:\n{context}\n\n" if context else "") + q_prompt(q)
    pre_ids = encode(teacher.tok, pre).input_ids
    ans = _first_line(scoring.greedy(teacher, pre_ids, max_answer))
    if not ans:
        return None
    ans_ids = encode(teacher.tok, " " + ans).input_ids
    ids = torch.cat([pre_ids, ans_ids]).to(teacher.device)[None]
    logits = teacher.model(input_ids=ids, use_cache=False).logits[0, len(pre_ids) - 1:-1].float()
    lp = F.log_softmax(logits, -1)
    v, i = lp.topk(topk, -1)
    return Target(encode(teacher.tok, q_prompt(q)).input_ids, ans_ids, i.cpu(), v.cpu())


def bucket_kl(student_logits: torch.Tensor, tgt_idx: torch.Tensor, tgt_logp: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) over K kept tokens plus one tail bucket. student_logits [A, V], tgt [A, K]."""
    slp = F.log_softmax(student_logits.float(), -1)
    s_k = slp.gather(1, tgt_idx)
    s_tail = torch.log1p(-s_k.exp().sum(1).clamp(max=1 - 1e-6))
    t_tail = torch.log1p(-tgt_logp.exp().sum(1).clamp(max=1 - 1e-6))
    t = torch.cat([tgt_logp, t_tail[:, None]], 1)
    s = torch.cat([s_k, s_tail[:, None]], 1)
    return (t.exp() * (t - s)).sum(1).mean()


class Memory(torch.nn.Module):
    def __init__(self, host: Loaded, m: int, seed: int = 0):
        super().__init__()
        E = host.model.get_input_embeddings().weight
        g = torch.Generator().manual_seed(seed)
        rows = torch.randint(0, E.shape[0], (m,), generator=g)
        self.M = torch.nn.Parameter(E[rows.to(E.device)].detach().float().clone())

    def forward(self) -> torch.Tensor:
        return self.M


def student_logits(host: Loaded, M: torch.Tensor, prompt_ids: torch.Tensor, answer_ids: torch.Tensor) -> torch.Tensor:
    """Logits at the answer positions for [M; prompt; answer]."""
    emb = host.model.get_input_embeddings()
    ids = torch.cat([prompt_ids, answer_ids]).to(host.device)
    x = torch.cat([M.to(emb.weight.dtype), emb(ids)], 0)[None]
    logits = host.model(inputs_embeds=x, use_cache=False).logits[0]
    start = M.shape[0] + len(prompt_ids) - 1
    return logits[start:start + len(answer_ids)]


def fit(host: Loaded, targets: list[Target], m: int, steps: int, lr: float, batch: int, seed: int = 0,
        log=None) -> tuple[torch.Tensor, list[float]]:
    if not targets:
        raise ValueError("no self-study targets")
    mem = Memory(host, m, seed)
    opt = torch.optim.Adam(mem.parameters(), lr=lr)
    rng = random.Random(seed)
    curve = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for tg in rng.sample(targets, min(batch, len(targets))):
            sl = student_logits(host, mem(), tg.prompt_ids, tg.answer_ids)
            loss = bucket_kl(sl, tg.topk_idx.to(sl.device), tg.topk_logp.to(sl.device)) / batch
            loss.backward()
            tot += float(loss.detach())
        opt.step()
        curve.append(tot)
        if log and step % 10 == 0:
            log({"memtok/kl": tot}, step)
    return mem.M.detach().cpu(), curve


def random_like(M: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Control: random directions with the fitted memory's per-row norms."""
    g = torch.Generator().manual_seed(seed)
    R = torch.randn(M.shape, generator=g)
    return R / R.norm(dim=1, keepdim=True) * M.norm(dim=1, keepdim=True)


@torch.no_grad()
def mcq_with_memory(host: Loaded, M: torch.Tensor | None, prompt: str, n_options: int) -> int:
    emb = host.model.get_input_embeddings()
    ids = encode(host.tok, prompt).input_ids.to(host.device)
    x = emb(ids)
    if M is not None:
        x = torch.cat([M.to(host.device, emb.weight.dtype), x], 0)
    logits = host.model(inputs_embeds=x[None], use_cache=False, logits_to_keep=1).logits[0, -1].float()
    opt = scoring.single_token_ids(host.tok, [" " + scoring.LETTERS[i] for i in range(n_options)])
    return int(logits[opt].argmax())
