"""Generate public practice, held-back questions, text comparators and local-only answer key."""

from __future__ import annotations

import json
from pathlib import Path

from lab.decision_replay.scorer import digest, write_json

LABELS = ("North", "East")
HERE = Path(__file__).parent


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def split(plan):
    def select(rows, fields):
        return [{k: r[k] for k in fields} for r in rows]

    return {
        "practice": select(plan["practice"], ("id", "family", "project", "prompt", "swapped", "gold")),
        "questions": select(plan["audit"], ("id", "family", "prompt", "swapped")),
        "context": select(plan["audit"], ("id", "family", "note", "history")),
        "truth": plan["truth"],
    }


def material():
    from .cases import build, validate

    def checked(small):
        created = build(seed=0, smoke=small)
        validate(created, smoke=small)
        return split(created)

    audit = checked(False)
    smoke = checked(True)
    for n, data in [(32, audit), (4, smoke)]:
        p = data["practice"]
        q = data["questions"]
        t = data["truth"]
        require(len(p) == 16 * n and len(q) == len(t) == 10 * n, "cohort size")
        require({r["id"] for r in t} == {r["id"] for r in q} and len({r["id"] for r in p + q}) == 26 * n, "IDs")
        require(len({r["prompt"] for r in p + q}) == 26 * n, "duplicate")
        require({r["swapped"] for r in p}.isdisjoint({r["prompt"] for r in q}), "shuffled overlap")
        require({r["swapped"] for r in q} == {r["prompt"] for r in q}, "missing matched swaps")

    def alltext(data):
        return {
            v
            for name, rows in data.items()
            for row in rows
            for k, v in row.items()
            if k in ("prompt", "swapped", "note", "history")
        }

    require(alltext(audit).isdisjoint(alltext(smoke)), "smoke exposure")
    return {
        "smoke": smoke,
        "practice": audit["practice"],
        "questions": audit["questions"],
        "context": audit["context"],
        "truth": audit["truth"],
    }


def render(tok, text):
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def tokens(tok, obj, limit):
    words = [tok.encode(w, add_special_tokens=False) for w in LABELS]
    require(len({z[0] for z in words if len(z) == 1}) == 2, "need two single-token choices")

    def texts(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("prompt", "swapped", "history", "note"):
                    yield v
                else:
                    yield from texts(v)
        elif isinstance(o, list):
            for row in o:
                yield from texts(row)

    # Verify the actual rendered sequence and its boundary, not just a label in isolation.
    corpus = sorted(set(texts(obj)))
    size = 0
    total = 0
    seen = set()
    for i in range(0, len(corpus), 64):
        batch = [render(tok, x) for x in corpus[i : i + 64]]
        ids = tok(batch, add_special_tokens=False)["input_ids"]
        size = max(size, max(map(len, ids)))
        total += sum(map(len, ids))
        seen.update(tuple(x) for x in ids)
        for w, suffix in zip(LABELS, words, strict=True):
            joined = tok([x + w for x in batch], add_special_tokens=False)["input_ids"]
            require(all(x + suffix == y for x, y in zip(ids, joined, strict=True)), "broken label boundary")
    require(size <= limit and len(seen) == len(corpus), "truncation or equivalent encodings")
    return {"labels": [z[0] for z in words], "maximum": size, "distinct": len(seen), "tokens": total}


def prepare(root, tok, limit):
    data = material()
    lock = {"digests": {k: digest(v) for k, v in data.items()}, "tokenization": tokens(tok, data, limit)}
    root.mkdir(exist_ok=True, parents=True)
    for k, v in {**data, "lock": lock}.items():
        file = root / f"{k}.json"
        if file.exists():
            require(read(file) == v, "refusing changed cohort")
        else:
            write_json(file, v)
    return lock
