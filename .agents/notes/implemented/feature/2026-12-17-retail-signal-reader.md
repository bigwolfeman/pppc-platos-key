# Agent Note: Retail signal reader harness

Status: implemented

## Problem

The owner wants evidence that a small learner fitted on verified public outcomes of real tool actions can improve a fixed useful agent on natural user requests, and a replayable archive of public pre-action views, chosen actions and paid serving rewards that a later language-model activation reader can train on. Earlier work used tiny fixed SQL tasks or Banking numeric cases. Nothing yet ran the pinned public Retail L1 stream with the official runner, on CPU, with no model provider.

## Decision

`lab/retail_signal/` holds a scripted Retail agent, documented decision gates, an online pointwise reader, a method bridge, a synthetic fixture, a paired analysis and a Hydra entry (`configs/retail_signal.yaml`). The pinned public runner is used unmodified; the scripted agent enters through its `model=` argument. The reader reaches the agent only as text in the documented `context()` hook, so every decision is a pure function of the message history and can be replayed from a record. The learner rebuilds its training example from the public record, not from the agent's intent. Experiment, predictions and stop rule: [experiment](../../../../lab/experiments/refuted/2026-12-17-retail-signal-reader.md). Method, boundary and declared adaptations: `lab/retail_signal/PROTOCOL.md`.

Raw episodes, the public view archive and the run directory live under ignored `ignored/retail-signal/`. Only a compact report (aggregates and per-task rewards under hashed ids) is committed.

## Alternatives considered

- Retrieval of past cases as the memory (RAG-style). Rejected: the question is decision-local credit from one scalar, not addressing; retention at read time would hide the signal.
- A language model as the agent. Rejected: needs an API or a model download and mixes instruction following with learning. The scripted agent factors that out and is free.
- Learning from a counterfactual (running the alternative action). Rejected: the protocol gives one outcome per task; a fake counterfactual would invent supervision.
- Phase-dependent exploration (explore in serving only). Rejected: the public interface forbids phase-dependent context; optimism that fades with evidence is phase blind.
- A custom local runner. Rejected: the official `Runner` accepts a model object, so the schedule stays unmodified.

## Consequences

- Results are for Retail L1 with a scripted agent. They are not leaderboard scores and say nothing about the language-model agents or other settings.
- Held-out tests use the same optimistic rule as serving, so uncertain contexts can deviate at test time. The study reports that rate.
- Tests: `tests/unit/test_retail_signal_*.py`. The upstream checks skip when the pinned public copy or its dependencies are absent.
