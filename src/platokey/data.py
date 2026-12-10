"""Public dataset loaders. Dataset ids and field names live in configs/data/*.yaml, not here.

Run `python scripts/verify_datasets.py` once on a new machine: it loads a few rows of every configured dataset and
fails loud on a wrong id or field. Ids in configs were written from memory and MUST be checked (see docs/start-here.md).

Every loader returns plain dicts with fixed keys, so evals never touch raw dataset fields.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from datasets import load_dataset


def _load(spec, streaming: bool | None = None):
    kw = {"split": spec.split}
    if spec.get("config"):
        kw["name"] = spec.config
    if spec.get("data_dir"):
        kw["data_dir"] = spec.data_dir
    if streaming if streaming is not None else spec.get("streaming", False):
        kw["streaming"] = True
    return load_dataset(spec.id, **kw)


def texts(spec, n: int, min_chars: int = 400, max_chars: int = 12000, seed: int = 0) -> list[str]:
    """n documents from a text corpus (web, code or agent trajectories). spec.text_field names the field;
    spec.join_field joins a list of messages (agent trajectories) into one string."""
    ds = _load(spec, streaming=True)
    out = []
    for row in ds:
        if spec.get("join_field"):
            msgs = row[spec.join_field]
            mf = spec.get("message_field", "content")
            t = "\n\n".join(f"{m.get('role', '')}: {m[mf]}" for m in msgs if m.get(mf))
        else:
            t = row[spec.text_field]
        if t and len(t) >= min_chars:
            out.append(t[:max_chars])
        if len(out) >= n:
            break
    if len(out) < n:
        raise RuntimeError(f"{spec.id}: wanted {n} texts, got {len(out)}")
    random.Random(seed).shuffle(out)
    return out


def facts(spec, n: int | None = None) -> list[dict]:
    """Single-hop facts: {prompt, subject, target, relation}. The prompt ends right before the answer and contains
    the subject string verbatim."""
    ds = _load(spec)
    f = spec.fields
    out = []
    for row in ds:
        rec = {"prompt": row[f.prompt], "subject": row[f.subject].strip(), "target": row[f.target],
               "relation": str(row[f.relation]) if f.get("relation") else "all"}
        if isinstance(rec["target"], dict):  # CounterFact style {'str': ...}
            rec["target"] = rec["target"]["str"]
        rec["target"] = rec["target"].strip()
        if "{}" in rec["prompt"]:
            rec["prompt"] = rec["prompt"].format(rec["subject"])
        if rec["subject"] not in rec["prompt"]:
            continue
        out.append(rec)
        if n and len(out) >= n:
            break
    return out


def pairs(spec, n: int | None = None) -> list[dict]:
    """Sentence pairs with a binary label: {a, b, label}. PAWS: label 1 = paraphrase, 0 = high-overlap non-paraphrase."""
    ds = _load(spec)
    f = spec.fields
    out = [{"a": r[f.a], "b": r[f.b], "label": int(r[f.label])} for r in ds]
    return out[:n] if n else out


def qa_items(spec, n: int | None = None) -> list[dict]:
    """Evidence QA: {id, evidence, question, answer, options|None, answer_index|None}.
    spec.kind selects the parser: babilong, hotpot, mcq."""
    ds = _load(spec)
    f = spec.fields
    out = []
    for i, r in enumerate(ds):
        if spec.kind == "mcq":
            opts = list(r[f.options])
            out.append({"id": str(r.get(f.get("id", "_"), i)), "evidence": r[f.evidence], "question": r[f.question],
                        "options": opts, "answer_index": int(r[f.answer_index]) - int(spec.get("answer_base", 0)),
                        "answer": None, "group": str(r.get(f.get("group", "_"), i))})
        elif spec.kind == "hotpot":
            ctx = r[f.context]
            paras = ["".join(s) for s in ctx["sentences"]]
            titles = ctx["title"]
            ev = "\n\n".join(f"{t}: {p}" for t, p in zip(titles, paras))
            out.append({"id": r[f.id], "evidence": ev, "question": r[f.question], "answer": r[f.answer],
                        "options": None, "answer_index": None, "group": r[f.id]})
        elif spec.kind == "babilong":
            out.append({"id": f"{spec.split}-{i}", "evidence": r[f.evidence], "question": r[f.question],
                        "answer": r[f.answer], "options": None, "answer_index": None, "group": f"{spec.split}-{i}"})
        else:
            raise ValueError(f"unknown qa kind {spec.kind!r}")
        if n and len(out) >= n:
            break
    return out


def batched(xs: list, n: int) -> Iterator[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]
