# Experiment: Discounting under policy drift

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · controlled CPU actor

## Question

Does gradually discounting old observations improve hidden decisions when a simulated policy is revised or reversed without announcement?

## Hypothesis

When a previously trusted rule changes, accumulated successes can prevent a correction. Decay should release stale evidence, but may also forget rare rules that remain valid.

## Predictions

Main prediction: the discounted learner beats the identical cumulative learner on the equally weighted mean of Banking L2 and L3 Hidden scores, paired window interval above zero.

Other predictions: the advantage is larger on L3 than L2; fully specified performance is lower with discounting than accumulation.

If supported, test a change-triggered update against passive forgetting. If not, keep cumulative evidence as the default pending explicit supersession. If inconclusive, test on additional independently generated drift streams. Do not tune the half-life on these tasks.

## Method

```
start each arm and tier with no history, use the same documented policy and rule space
fit from allowed single-case records, keep the same procedure for multi-part decisions
compare unit weights to time discounting with no knowledge of boundaries
score both categories per tier and per window, bootstrap paired windows within each tier
```

[Methods and constraints](../../score_memory/PROTOCOL.md). Measure the complete controlled streams without an LLM, not a claim of general agency or a substitute for the language-agent benchmark.
