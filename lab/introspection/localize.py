"""A weakly supervised, prefix-only review selector for Banking. See PROTOCOL.md.

These are scores under a reconstructed transcript, not the benchmark API's original logits.
The key has one vote per prior episode. No action from the current block trains its own selector.
"""

from __future__ import annotations

import json

import torch

from .signals import chat, fit_key, key_scores, measure, unit


def replay_inputs(tok, episode):
    past = []
    result = []
    for step in episode.steps:
        view = json.dumps({"task": episode.instruction, "past": past}, ensure_ascii=False)
        prefix = chat(tok, view + "\nState the next action.")
        result.append((prefix, step.action))
        past.append({"action": step.action, "observation": step.observation})
    return result


class SpanSelector:
    def __init__(self, host, method, limit=4096):
        if method not in ("surprise", "key", "last"):
            raise ValueError("unknown selector")
        self.host = host
        self.method = method
        self.limit = limit
        self.centers = []
        self.errors = []
        self.tokens = 0
        self.records = []

    def select(self, block):
        key = fit_key(self.centers, self.errors) if self.centers and self.method == "key" else None
        records = []
        pending = []
        for ep in block:
            if ep.reward not in (0, 1):
                raise ValueError("requires binary serving outcomes")
            choices = [j for j, s in enumerate(ep.steps) if s.action.strip() != "action: finish({})"]
            if not choices:
                records.append(None)
                continue
            if self.method == "last":
                records.append(choices[-1] + 1)
                continue
            jobs = replay_inputs(self.host.tok, ep)
            signals = []
            for j in choices:
                signals.extend(measure(self.host, [jobs[j]], self.host.n_layers // 2 - 1, self.limit))
                self.tokens += len(self.host.tok.encode("".join(jobs[j]), add_special_tokens=False)) - 1
            states = [s.state for s in signals]
            scores = key_scores(key, states) if key is not None else [s.nll for s in signals]
            records.append(choices[scores.index(max(scores))] + 1)
            if self.method == "key":
                pending.append((unit(torch.stack(states)).mean(0), ep.reward == 0))
        for state, error in pending:
            self.centers.append(state)
            self.errors.append(error)
        self.records.extend(records)
        return records
