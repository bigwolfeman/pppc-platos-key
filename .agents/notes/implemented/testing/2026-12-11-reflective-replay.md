# Agent Note: Isolate learner-specific rehearsal

Status: implemented

## Problem

Task variants alone cannot show whether an agent identified a systematic bias in its own predictions. A plausible internal simulation can also be wrong in exactly the same way as the acting model. The [decision pilot](../../../../lab/decision_replay/PILOT.md) measured decisions, not predictions of the action's consequences.

## Decision

Test a tiny explicit dynamical model with a controlled prior error, not human experience or a paid LLM study. The [protocol](../../../../lab/reflective_replay/PROTOCOL.md) pairs learners in the same world. At night the only new computations use old observations and internal hypotheses. The learner, its error estimator and the imagined environment are functions of shared evidence. Swap only the part of the curriculum that depends on the learner's own predictions. Evaluate after rehearsal on all available interventions, with inaccessible world parameters, before interpreting choices.

## Alternatives considered

A second model's opinion cannot establish a causal fault. Reward maximization alone misses correct actions with incorrect predictions. An unrestricted simulator as a nightly verifier would allow the learner to acquire new evidence during rehearsal. Instead, keep the future simulator outside the night function. Compare to fitting the entire waking log; a compressed replay method should not earn credit for information already extractable from the log.

## Consequences

A null result can separate diagnosis from the ability to act on it. A positive result establishes at most an effect inside this known family with observable intermediate states, not evidence that LLMs introspect or that dreams work this way. It does not authorize a new training run. Offline logging only, synthetic data, no GPUs.
