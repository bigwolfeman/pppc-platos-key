"""Separate the learning data and references from the reader's bare questions; see PROTOCOL.md."""

from __future__ import annotations

import re
from pathlib import Path

from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, render, require, tokens

HERE = Path(__file__).parent
PAD = 192


def arrange(rows, phase, fields):
    order = {"conflict": 0, "agree": 1, "unrelated": 2}
    part = sorted(
        [r for r in rows if r["phase"] == phase],
        key=lambda r: (r["family"], order[r["kind"]], r["group"], r["variant"], r["project"]),
    )
    return [{k: r[k] for k in fields} for r in part]


def materials():
    from .cases import build, validate

    all_text = set()
    all_names = set()
    data = {}
    for group in ("audit", "warm", "smoke"):
        rows = build(group)
        validate(rows, group)
        texts = {r["prompt"] for r in rows}
        names = {r["prompt"].split(":", 1)[0] for r in rows}
        require(len(texts) == len(rows) and not (all_text & texts) and not (all_names & names), "overlapping inputs")
        all_names.update(names)
        all_text.update(texts)
        given = ("id", "family", "prompt", "gold")
        p = arrange(rows, "practice", given)
        q = arrange(rows, "test", given)
        if group == "audit":
            data["practice"] = p
            # No test pairing, labels or criterion reach the model; preserve a stable order for batching.
            data["questions"] = sorted(
                [{k: r[k] for k in ("id", "family", "prompt")} for r in q],
                key=lambda r: (r["family"], digest(r["id"])),
            )
            data["context"] = arrange(rows, "test", ("id", "family", "note"))
            data["truth"] = arrange(rows, "test", ("id", "family", "kind", "group", "variant", "project", "gold"))
        else:
            data[group] = {"practice": p, "questions": q}
            if group == "smoke":
                data[group]["context"] = arrange(rows, "test", ("id", "family", "note"))
    return data


def spans(text):
    lines = text.splitlines()
    require(len(lines) == 4, "unexpected input format")
    head = re.match(r"^Project (.+?): ", text)
    require(head is not None, "missing project")
    parts = {m[1]: m.span(2) for m in re.finditer(r"^(North|East): (.+)$", text, flags=re.MULTILINE)}
    require(set(parts) == {"North", "East"}, "missing choices")
    return [head.span(1), parts["North"], parts["East"]]


def encode(tok, body, extract):
    rendered = render(tok, body)
    start = rendered.index(body)
    t = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = t["input_ids"]
    require(0 < len(ids) <= PAD, "input length")
    pools = []
    for left, right in spans(body) if extract else []:
        which = [i for i, (a, b) in enumerate(t["offset_mapping"]) if a < start + right and b > start + left and a < b]
        require(
            which
            and t["offset_mapping"][which[0]][0] <= start + left
            and t["offset_mapping"][which[-1]][1] >= start + right,
            "incomplete span",
        )
        pools.append(which)
    return ids, pools


def prepare(root, tok):
    data = materials()
    base = tokens(tok, data, PAD)
    items = []
    for part in data.values():
        for seq in part.values() if isinstance(part, dict) else [part]:
            for row in seq:
                if "prompt" in row:
                    items.append(encode(tok, row["prompt"], True))
                if "note" in row:
                    items.append(encode(tok, row["note"], False))
    lock = {"inputs": {k: digest(v) for k, v in data.items()}, "tokenizer": base, "offsets": digest(items)}
    root.mkdir(parents=True, exist_ok=True)
    for k, obj in {**data, "lock": lock}.items():
        p = root / f"{k}.json"
        if p.exists():
            require(read(p) == obj, "stale inputs")
        else:
            write_json(p, obj)
    return lock
