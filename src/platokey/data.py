"""Public dataset loaders. Dataset ids and field names live in configs/data/*.yaml, not here.

Run `python scripts/verify_datasets.py` once on a new machine: it loads a few rows of every configured dataset and
fails loud on a wrong id or field. Ids in configs were written from memory and MUST be checked (see docs/start-here.md).

Every loader returns plain dicts with fixed keys, so evals never touch raw dataset fields.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator

from datasets import load_dataset


def _load(spec, streaming: bool | None = None):
    kw = {"split": spec.split}
    if spec.get("revision"):
        kw["revision"] = spec.revision
    if spec.get("config"):
        kw["name"] = spec.config
    if spec.get("data_dir"):
        kw["data_dir"] = spec.data_dir
    if streaming if streaming is not None else spec.get("streaming", False):
        kw["streaming"] = True
    return load_dataset(spec.id, **kw)


def _text(spec, row):
    if spec.get("join_field"):
        msgs = row[spec.join_field]
        mf = spec.get("message_field", "content")
        return "\n\n".join(f"{m.get('role', '')}: {m[mf]}" for m in msgs if m.get(mf))
    return row[spec.text_field]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _group_field(spec, row):
    if spec.get("group_field"):
        return spec.group_field
    if spec.get("join_field"):
        for key in ("source_issue_id", "source_issue", "issue_url", "issue_id", "instance_id", "problem_statement",
                    "issue_number", "issue"):
            if key in row:
                return key
        if spec.id == "nebius/SWE-agent-trajectories":
            raise ValueError(f"{spec.id}: unknown issue schema; configure group_field")
    return None


def document_split(corpora, fit_counts, holdout_counts, seed: int, min_chars: int = 400, max_chars: int = 12000):
    """Assign each issue (otherwise each clipped document) to a fixed hash bucket before applying quotas.

    Take at most one document per issue. Never reuse identical clipped text, even across corpora.
    Seed affects order, not membership. Manifest order matches document indices in the evaluator.
    """
    fit, holdout = {}, {}
    manifest = {"rule": "sha256(group) mod 3 == 0 for holdout", "min_chars": min_chars,
                "max_chars": max_chars, "seed": seed, "domains": {}}
    seen_text, seen_group = set(), set()
    for domain in dict.fromkeys([*fit_counts, *holdout_counts]):
        counts = [int(fit_counts.get(domain, 0)), int(holdout_counts.get(domain, 0))]
        if min(counts) < 0:
            raise ValueError(f"{domain}: negative document quota")
        if not any(counts):
            continue
        spec = corpora[domain]
        selected = [[], []]
        info = {"dataset": spec.id, "revision": spec.get("revision"), "split": spec.split,
                "duplicates": 0, "rows_read": 0}
        for row in _load(spec, streaming=True):
            info["rows_read"] += 1
            text = _text(spec, row)
            if not text or len(text) < min_chars:
                continue
            text = text[:max_chars]
            doc = _digest(text)
            field = _group_field(spec, row)
            if field != info.setdefault("group_field", field):
                raise ValueError(f"{domain}: inconsistent issue schema")
            group = doc
            if field:
                value = row.get(field)
                if value is None or not str(value).strip():
                    raise ValueError(f"{domain}: missing {field}")
                group = _digest(str(value).strip())
            side = 1 if int(group, 16) % 3 == 0 else 0
            if doc in seen_text or group in seen_group:
                info["duplicates"] += 1
                continue
            # Reserve before quotas: a duplicate under a different issue must not fill the opposite bucket.
            seen_text.add(doc)
            seen_group.add(group)
            if len(selected[side]) == counts[side]:
                continue
            selected[side].append((text, doc, group))
            if list(map(len, selected)) == counts:
                break
        else:
            raise RuntimeError(f"{domain}: wanted fit/holdout {counts}, got {list(map(len, selected))}")
        for name, dest, rows in zip(("fit", "holdout"), (fit, holdout), selected):
            random.Random(seed).shuffle(rows)
            if rows:
                dest[domain] = [t for t, _, _ in rows]
            info[name] = {"n_docs": len(rows), "document_sha256": [d for _, d, _ in rows],
                          "group_sha256": [g for _, _, g in rows]}
        manifest["domains"][domain] = info
    if not fit or not holdout:
        raise ValueError("need both fit and holdout documents")
    return fit, holdout, manifest


def texts(spec, n: int, min_chars: int = 400, max_chars: int = 12000, seed: int = 0) -> list[str]:
    """First n eligible texts in seeded order. NOT a split: use document_split for held-out evaluation."""
    ds = _load(spec, streaming=True)
    out = []
    for row in ds:
        t = _text(spec, row)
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
