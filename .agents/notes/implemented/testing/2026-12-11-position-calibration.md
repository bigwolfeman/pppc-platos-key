# Agent Note: Separate action identity from answer order

Status: implemented

## Problem

The [self-cue results](../../../../lab/experiments/results/2026-12-11-self-cued-rule-application/summary.md) suggest large order effects. A post hoc subset does not establish that three reads help under matched compute or that a correction from yesterday works on new content.

## Decision

Use [two locked tests on one synthetic grid](../../../../lab/invariance/PROTOCOL.md). Explicit integer and string computations give auditable answers under three outcomes. Reuse a single first order in both candidate triplets, with the sixth order held back as a separate diagnostic, never a member of a scored triplet. Freeze an unlabeled historical correction before scoring. The actor receives only prompt text, not the checked integer or outcome. Fingerprint the cases, source, historical logits file and phase scores. Verification reconstructs the same ordering and metrics off GPU.

## Alternatives considered

A text cue could shift the task instead of canceling label bias. Fitting a calibration layer on the evaluation distribution would not establish cross-task transport. More paraphrases of the original 48 families cannot establish an independent comparison. This probe does not require a second model, judge, adapter or private history.

## Consequences

Both tests examine constrained output competition, not arbitrary generation. Effects can change with the task, prompt, answer alphabet, family correlation or tokenizer. Stronger sensitivity to a changed input and stability under harmless reordering are different outcomes. A consistent but wrong answer is still wrong. Never reuse the new diagnostic prompts for confirmation.
