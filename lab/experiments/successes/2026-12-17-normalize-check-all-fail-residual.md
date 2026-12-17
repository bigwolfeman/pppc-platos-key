# Experiment: All-fail residual at equal receipts

Status: success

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

### Amendment 2026-12-17 (documentation only, after the verdict; no change to design, predictions or numbers)

The template check wants the pseudocode in this file; it is copied from PROTOCOL.md.

```
for regime in {inherited, novel}, stream s in 0..31:
    stream = make_stream(20261451, s, regime)
    P, T = publicize(text) for practice and test            # public fields only
    for B in {128, 256, 512, 1024}:
        gate_log = run_gate(P, ReceiptProvider(B, digests))  # exactly B calls, may stop mid-record
        dec_log  = run_dec(P, ReceiptProvider(B, digests))   # gate + up to 3 probes on all-fail records
        null_log = run_dec(P, RandomReceiptProvider(B))      # no digests, accept w.p. 0.3
        gate_only = Decomposed(P, gate_log, residual=False); decomposed = Decomposed(P, dec_log)
        null_decomposed = Decomposed(P, null_log)
        scorer counts accepted test records
paired stream bootstrap: decomposed - gate_only, decomposed - null_decomposed at B=512
```

## Related

[Invalid original](../../spikes/normalize-invalid/NOTES.md) · [original protocol](../../normalize/PROTOCOL.md) · [original residual question](../../spikes/normalize-invalid/2026-12-17-normalize-residual-beyond-menu.md)

## Results

Fresh cohort, seed base 20261451, 32 streams per regime, code commit `9799d6e` (clean tree), [raw output](../results/2026-12-17-normalize-check-trial/summary.md) (1.2 MB). All eight gates passed on all 64 streams ([gates.json](../results/2026-12-17-normalize-check-trial/gates.json)). Rates are test receipt rates over 384 records per stream; intervals are paired stream bootstrap 95%.

| contrast at B=512 | difference | positive streams |
|---|---|---|
| (a) novel: `decomposed` − `gate only` (0.847 vs 0.773) | +0.074 [+0.065, +0.083] | 32/32 |
| (b) novel: `decomposed` − `null decomposed` (random-receipt twin, 0.578) | +0.269 [+0.246, +0.292] | 32/32 |
| inherited: `decomposed` − `gate only` (0.900 vs 0.900) | exactly 0.000 | 0/32, none negative |
| novel: `null decomposed` − `frozen E0` (0.578 vs 0.560) | +0.017 [−0.004, +0.039] | 19/32 (13 negative) |

- Budget curve, novel, `decomposed` − `gate only`: +0.038 (B=128), +0.061 (256), +0.074 (512), +0.086 (1024); positive in 28/32, 31/32, 32/32, 32/32 streams.
- Coverage of the old experts, counted from the world: inherited has 0 of 12,288 test records with no correct expert (E0 correct 7,898; address 4,390). Novel has 1,636 of 12,288 (13.3%) with no correct expert (E0 correct 6,886; address 3,766). The inherited regime did partition perfectly in this cohort; that was observed, not assumed.
- All-fail records in the novel decomposed log at B=512: 1,200 over 32 streams; inherited: 0. Because inherited has no all-fail practice record, the decomposed log equals the gate log there and the two arms are identical by construction. That secondary test could not have failed.
- Novel, B=512, pooled: `decomposed` is right on 1,040 of 1,636 no-expert-correct test records (`gate only`: 0 by construction). Off-menu writes: 1,202, of which 1,040 accepted. False changes (E0 correct, arm changed to a rejected output): 553 vs 470 for `gate only`. Gain by kind (decomposed minus gate only, accepted of 3,072): count +605, date +143, amount +133, week +30.
- Same-log `decomposed no residual` is at or below `gate only` (−0.003 [−0.006, +0.000] at 512), so probes alone cost a little and the residual produced the gain.
- Other arms, novel B=512 (means; descriptive, not formally compared with `decomposed`): `value all` 0.868, `direct full` 0.893, `direct bandit` 0.892, `typed table` 0.898, `kind table` 0.694, `source-id table` 0.560 (= E0, as it must), `random expert` 0.566, `random valid` 0.580, `menu oracle` 0.867 (privileged), `best constant` 0.617 (privileged). Every learner fitted on real receipts except the kind table beats `gate only` by 7 to 13 points; `decomposed` was lower than `value all`, `direct full` and `typed table` in point estimate.
- Inherited, B=512: `value all` 0.898, `direct full` 0.904, `typed table` 0.894 vs `gate only` 0.900 (all within about 1 point); `null decomposed` 0.555, far below E0 (0.643). In inherited the random-feedback learner is clearly worse than E0, so no "null does not beat E0" rule holds there either.

## Verdict

**Supported**, by the rule fixed before the run: (a) +7.4 points [+6.5, +8.3] over `gate only` and (b) +26.9 points [+24.6, +29.2] over the same architecture on random receipts, both positive in 32/32 streams at equal charged receipts (512). The other prediction about the inherited regime held only vacuously (identical logs). The third prediction did **not** hold: the random-receipt twin was +1.7 points above frozen E0 with an interval that includes zero, so this cohort does not show the random-feedback learner beating the old default (the original, invalid trial had seen +3.0 [0.7, 5.2]). Under the original gate 5 rule (lower bound not above zero) this cohort would have passed; the lesson is that gate was never a property of chance, and the new gate 5 tests independence instead.

Limits: synthetic hint-lookup world with outcome-only supervision and a visible hint token; the same author wrote experts, featurizer and world; a typed table and value learners reach higher rates than the gated residual at 512, so this supports the residual as an improvement on the gate, not as the best use of receipts. One cohort, one seed base. Not shown: transfer to natural records, long-run forgetting, or any model-based learner.

## Updated hypothesis

At equal receipts, widening an expert gate by an all-fail triggered residual raises accepted records in a regime with uncovered conventions, and the gain depends on receipt content (random receipts lose 27 points). It is probably dominated by learners that value every action from the start. Next planned test (separate file): hold the receipt budget and compare the residual against `value all` and a typed table directly with paired intervals, on a second world family with a weaker hint cue, to see whether the gating idea earns anything beyond safer false changes.
