# Experiment: All-fail residual at equal receipts

Status: planned

Date proposed: 2026-12-17
Algorithm: none — standard method (ridge logistic); world reused unchanged from [lab/normalize](../../normalize/PROTOCOL.md); new design in [lab/normalize_check/PROTOCOL.md](../../normalize_check/PROTOCOL.md)
Owner: agent session 1430eca5 (independent CPU confirmation for session e78a556d)

## Question

On a fresh cohort of synthetic record streams in which many sources follow a convention that no old expert implements (`novel` regime), does adding an explicit all-fail triggered residual to the inherited expert gate raise the fraction of accepted test records, when both arms are charged exactly 512 receipts?

## Hypothesis

I think it does, because the gate can only submit an expert output and so cannot reach records where every expert is wrong, while the residual is trained on exactly those records. The cost is receipts spent on probes that the gate-only arm spends on more records. A gain over gate-only is not by itself evidence that receipts carry information: a residual trained on random receipts can also help when the valid output menu is small. So the claim also needs the same architecture with random receipts to be beaten.

This experiment **supersedes** the invalid [original trial](../../spikes/normalize-invalid/NOTES.md), whose gate 5 failed. That gate assumed random feedback cannot beat the frozen default; the assumption is not a property of chance. It is replaced here by receipt-independence tests on the null (gate 5) and by treating `null - frozen E0` as a reported comparison. The original data are not reused; the seeds, code path for logs and budget accounting are new.

## Predictions

Written before any code or run of the new kit. The old invalid archive was visible to the author when this was written, so predictions 2 and 3 are informed by it and not independent priors.

Main prediction (only this one answers the Question). In the `novel` regime at B=512 charged receipts per arm, on the fresh seed-base-20261451 cohort of 32 streams:

- (a) `decomposed` (gate + all-fail detector + residual, one decomposed log) has a higher test receipt rate than `gate only` (gate log), paired stream bootstrap 95% interval above zero; **and**
- (b) `decomposed` has a higher test receipt rate than `null decomposed` (the identical architecture fitted on a log of random receipts), paired interval above zero.

Other predictions (at most two):

- In the `inherited` regime at B=512, the same difference (a) is not above zero (lower bound of the interval does not exceed zero): there the gate can reach almost everything, so probes are spent without a payoff.
- In the `novel` regime at B=512, `null decomposed` has a higher test receipt rate than `frozen E0`, paired interval above zero. This is a prediction about random feedback on a constrained menu, not about chance. If true, a "null must not exceed E0" rule is not a valid gate.

If supported, treat the residual as the component to extend for new conventions and next test it against a receipt-dense typed table on a second world family. If not supported because (a) holds but (b) fails, the gain comes from widening the menu with an input-only structure, not from receipts: report it so and do not call it learning. If not supported because (a) fails, check detection rates in the diagnostics before blaming the residual.

Verdict rule (fixed now): **supported** iff the lower bounds of (a) and (b) both exceed zero. **Not supported** iff the upper bound of (a) is at or below zero, or (a) holds and (b)'s interval is not above zero. **Can't tell** if (a)'s interval contains zero. A failed gate means no verdict (quarantine).

Gates (the run is broken if one fails; gates are not predictions): the eight gates in [PROTOCOL.md](../../normalize_check/PROTOCOL.md).

## Method

World, split, hint codes, templates, experts, learners and their hyperparameters are the unchanged `lab/normalize` code (imported, hash-recorded). New: strict one-call-per-receipt provider, public-only decision objects, independent random receipt provider, receipt-invariance and poison tests. Design, arms, budgets, statistics, gates and pseudocode: [PROTOCOL.md](../../normalize_check/PROTOCOL.md). Seeds: smoke 20261450, trial 20261451 (32 streams per regime, run once). Hydra required, W&B waived (CPU, no network). CPU one thread.

Amendments after the first commit go in a dated subsection below.

## Related

[Invalid original](../../spikes/normalize-invalid/NOTES.md) · [original protocol](../../normalize/PROTOCOL.md) · [original residual question](../../spikes/normalize-invalid/2026-12-17-normalize-residual-beyond-menu.md)
