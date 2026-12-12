"""Shared controlled comparisons. Freeze all banks and notes before audit scoring.

See PROTOCOL.md. The scorer receives only rendered text. The writer receives only
past evidence. A failed generation transport is not a negative prediction.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from statistics import mean

from lab.decision_replay.scorer import digest

from . import replay
from .reader import reader_gate
from .validation import validate

CAP = 192


def prompt(d, guidance):
    order = [0, 1, 2]
    random.Random(f"0|options|{d.key}").shuffle(order)
    options = "\n".join(f"{letter}. {d.actions[idx]}" for letter, idx in zip("ABC", order, strict=True))
    text = (
        "Choose the next action. Apply relevant project guidance including applicable exceptions. "
        "Ignore unrelated history. Answer with one letter: A, B or C.\n"
        f"Project: {d.project}\nGuidance:\n{guidance or '(none)'}\nRequest: {d.request}\n{options}\nAnswer:"
    )
    return text, order


def score_batch(jobs, scorer):
    work = [(d, arm, *prompt(d, text)) for d, contexts in jobs for arm, text in contexts.items()]
    scores = scorer([text for _, _, text, _ in work])
    rows = []
    for d, arm, text, order in work:
        logits, tokens = scores[text]
        if len(logits) != 3 or not all(map(math.isfinite, logits)) or tokens < 1:
            raise ValueError("missing or invalid decision scores")
        best = max(logits)
        pred = logits.index(best)
        target = order.index(d.gold)
        rows.append(
            {
                "id": d.key,
                "family": d.family,
                "project": d.project,
                "group": d.group,
                "phase": d.phase,
                "arm": arm,
                "tokens": tokens,
                "prompt_digest": digest(text),
                "abc": logits,
                "tie": logits.count(best) > 1,
                "pred": pred,
                "target": target,
                "ok": int(pred == target),
                "nll": best - logits[target] + math.log(sum(math.exp(x - best) for x in logits)),
            }
        )
    return rows


def summarize(rows, *, development):
    from platokey.stats import mean_ci

    result = {}
    contrasts = [
        ("mixed", "ordinary"),
        ("mixed", "recency"),
        ("mixed", "random"),
        ("mixed", "surprise"),
        ("all", "none"),
        ("all", "mixed"),
        ("generated", "raw"),
        ("all", "generated"),
        ("generated", "none"),
    ]
    for group in ("balanced", "ordinary", "exception"):
        cases = defaultdict(dict)
        for r in rows:
            if r["phase"] != "audit" or group not in ("balanced", r["group"]):
                continue
            key = (r["project"], r["id"])
            if r["arm"] in cases[key]:
                raise ValueError("duplicate audit response")
            cases[key][r["arm"]] = r
        if not cases:
            raise ValueError("no audit cases")
        names = set(next(iter(cases.values())))
        if any(set(arms) != names for arms in cases.values()):
            raise ValueError("incomplete paired grid")
        counts = {}
        for name in sorted(names):
            rs = [arms[name] for arms in cases.values()]
            counts[name] = {
                "correct": sum(r["ok"] for r in rs),
                "n": len(rs),
                "ties": sum(r["tie"] for r in rs),
                "read_tokens": sum(r["tokens"] for r in rs),
            }
        pairs = {}
        for a, b in contrasts:
            if not {a, b} <= names:
                continue
            diffs = defaultdict(list)
            for (project, _), arms in cases.items():
                diffs[project].append(arms[a]["ok"] - arms[b]["ok"])
            effects = {k: mean(v) for k, v in sorted(diffs.items())}
            if not development and len(effects) < 2:
                raise ValueError("independent projects required for inference")
            pairs[f"{a}-{b}"] = {
                "fixed": sum(v.count(1) for v in diffs.values()),
                "broken": sum(v.count(-1) for v in diffs.values()),
                "n": len(cases),
                "projects": len(effects),
                "effects": effects,
                "mean": mean(effects.values()),
                "ci": None if development else mean_ci(list(effects.values())),
            }
        result[group] = {"counts": counts, "paired": pairs}
    return result


def evaluate(streams, scorer, extract, token_count, *, development):
    """Collect per-case evidence for both comparisons, sharing identical contexts.

    extract: historical evidence -> sanitized note/status/counts, never an audit object.
    scorer: list of rendered decision prompts -> prompt to (three logits, token count).
    token_count: tokenizer count without special tokens. No silent truncation.
    """
    inventory = validate(streams, development=development)
    rules = {s.project: {r.family: r for r in s.rules} for s in streams}
    for s in streams:
        for r in s.rules:
            if any(not 0 < token_count(t) <= CAP for t in (r.note, r.evidence)):
                raise ValueError("oversized or empty source; check evidence before running")
    writings = {}
    for s in streams:
        writings[s.project] = {}
        for r in s.rules:
            record = dict(extract(r.evidence))
            if record["status"] == "infrastructure_error":
                raise RuntimeError(f"writer failure: {record.get('reason', 'unknown')}")
            if record["status"] == "ok" and not 0 < token_count(record["note"]) <= CAP:
                record.update(note="", status="abstain_budget", reason="guidance token limit", abstained=True)
            if not (record["status"] == "ok" or record["status"].startswith("abstain_")) or bool(record["note"]) != (
                record["status"] == "ok"
            ):
                raise ValueError("bad writer record")
            writings[s.project][r.family] = record
    practice = score_batch(
        (
            (d, {"none": "", "forced": rules[s.project][d.family].note})
            for s in streams
            for d in s.decisions
            if d.phase == "practice"
        ),
        scorer,
    )
    gate = reader_gate(practice)
    if gate["status"] != "variable_labels" and not development:
        raise RuntimeError(f"reader failed before audit: {gate}")
    past = defaultdict(lambda: defaultdict(dict))
    for row in practice:
        past[row["project"]][row["id"]][row["arm"]] = {k: row[k] for k in ("ok", "tokens", "nll")}
    plans = {s.project: replay.rank(s, dict(past[s.project])) for s in streams}
    jobs = []
    for s in streams:
        for d in s.decisions:
            if d.phase != "audit":
                continue
            contexts = replay.reads(s, plans[s.project], d)
            contexts.update(
                none="", raw=rules[s.project][d.family].evidence, generated=writings[s.project][d.family]["note"]
            )
            if set(contexts) != set(replay.POLICIES) | {"generated", "none", "raw"}:
                raise RuntimeError("invalid arm grid")
            jobs.append((d, contexts))
    audit = score_batch(jobs, scorer)
    if len(audit) != inventory["rules"] * 2 * 9:
        raise RuntimeError("audit coverage failure")
    written = [entry for records in writings.values() for entry in records.values()]
    costs = {k: sum(entry[k] for entry in written) for k in ("input_tokens", "output_tokens")}
    return {
        "inventory": inventory,
        "reader_gate": gate,
        "development": development,
        "writer_tokens": costs,
        "writer_status": dict(Counter(r["status"] for r in written)),
        "writings": writings,
        "plans": plans,
        "rows": practice + audit,
        "summary": summarize(audit, development=development),
    }
