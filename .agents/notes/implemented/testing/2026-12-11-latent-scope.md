# Agent Note: Test a correction before answer letters exist

Status: implemented

## Problem

The [readout spike](../../../../lab/spikes/decision-tug/NOTES.md) shows that a constant last-state edit can change option preference without teaching the model when to apply a rule. An answer-letter change is not sufficient evidence for a repaired belief.

## Decision

Use [paired conditional requests](../../../../lab/latent_scope/PROTOCOL.md) on a frozen model with original and reversed action bindings. Compute a one-dimensional affine displacement on four neutral token positions before any choices. Give the automatic policy only historical states and the new free state. Keep an explicit same-information cue and a same-item state replacement separate from the historical transfer arm. Count all six letter permutations as repeated observations within one request. Assert identical pre-choice states, exact full-vocabulary replay, one write per model invocation, and an independent smoke.

## Alternatives considered

Patching the last position after options admits direct steering of letter identities. Changing weights adds persistence but confounds this short-term test. A project trial would mix retrieval errors with a question about transport. This synthetic instrument is not the independent-project study.

## Consequences

An intervention can be correctly executed yet irrelevant to the downstream readout. Only a prospective accuracy comparison informs the prediction. No deployment, hypothesis expansion, persistent tuning or implicit claim about subjective experience follows from this instrument.

The same archived rows produced a one-ULP discrepancy in one descriptive softmax average on a different CPU. The [portable verifier](../../../../scripts/verify_scope_result.py) logs and bounds only that class of diagnostic differences. Require identical input hashes and exact primary metrics. The original same-machine reconstruction remains strict.
