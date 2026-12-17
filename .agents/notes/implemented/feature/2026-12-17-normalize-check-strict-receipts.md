# Agent Note: Normalize check, strict receipts and matched random-feedback twin

Status: implemented

## Problem

The [original normalize trial](../../../../lab/spikes/normalize-invalid/NOTES.md) failed gate 5 (a random-receipt learner beat frozen E0), its log builders could execute the rest of the last record beyond the receipt budget, and hidden fields shared objects with public ones.

## Decision

New package `lab/normalize_check/` reusing the unchanged world and learners. A `ReceiptProvider` is the only holder of digests and raises beyond budget; decision objects are `PublicRec` built from text only; the null is the identical architecture fitted on a `RandomReceiptProvider` log (no digests). Gate 5 now tests independence from hidden outcomes (poison sentinels, positive control that real logs respond), and `null − frozen E0` is reported, not gated. Design and gates: [PROTOCOL.md](../../../../lab/normalize_check/PROTOCOL.md). Verdict: [all-fail residual at equal receipts](../../../../lab/experiments/successes/2026-12-17-normalize-check-all-fail-residual.md).

## Alternatives considered

- Keeping gate 5 as `null <= E0`: rejected, it assumes chance behaviour that a menu-constrained learner need not have.
- Slicing a longer log to the budget: rejected, it hides execution beyond the budget.

## Consequences

- At 512 receipts in the novel regime the residual beat gate-only by 7.4 points and its random-feedback twin by 26.9 (32/32 streams); the twin was not reliably above E0 (+1.7 [−0.4, +3.9]). In the inherited regime the arms were identical by construction.
- Value learners and a typed table scored higher than the gated residual in point estimate; do not read the result as "best method".
- Reproduce: `python -m lab.normalize_check.run --config-name normalize_check_trial out=<new dir>`; tests `tests/unit/test_normalize_check*.py`.
