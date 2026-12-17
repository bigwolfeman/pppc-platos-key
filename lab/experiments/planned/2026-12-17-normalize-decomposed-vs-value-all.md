# Experiment: Decomposed write versus value-all

Status: planned

Date proposed: 2026-12-17
Algorithm: none — standard method (ridge logistic); world and arms in [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md)
Owner: agent session 8279723e (normalize study)

## Question

On the identical receipt log, does confining the learned write to the failing component (address on disagreements, residual on all-fail cases) cause fewer false changes of correct old-expert behaviour than training one action-value model on every labelled case?

## Hypothesis

I think the decomposed write defaults to the old expert wherever the detector does not fire and the gate has no evidence, so it changes fewer E0-correct records into wrong ones than a value model that scores every action everywhere. Whether it also scores higher overall is open: the value model uses more of the same labels per fit and has no detector to get wrong.

## Predictions

Main prediction (only this one answers the Question). In the `novel` regime at B=512 receipts, on test records where the old expert E0 is correct, `decomposed` has a lower false-change rate than `value all` (both trained on the same decomposed receipt log), paired 95% interval over the 32 streams below zero.

Other predictions:

- At the same budget and regime, `decomposed` has a higher overall test receipt rate than `value all`, paired interval above zero.
- With accept flags permuted across the log, neither shuffled arm is above `frozen E0` (leak check; this is also a protocol gate).

If supported, prefer confined writes where unchanged-behaviour guarantees matter. If not supported, a single value model on the same receipts is simpler and as safe; drop the decomposition.

Gates (broken run, not predictions): the six gates in the protocol.

## Method

```
for each stream in regimes {novel (primary), inherited (reported)}:
    dec_log = expert outputs of each record, then up to 3 probes when every expert output failed  (prefix B)
    decomposed  = gate + all-fail detector + residual, all fitted on dec_log[:B]
    value_all   = per-action logistic on every labelled (record, action) pair of the same dec_log[:B]
    false_change(arm) = fraction of test records with E0 accepted where arm submitted a different, rejected output
    shuffled controls: permute accept flags across dec_log events, refit both
paired difference per stream, bootstrap over 32 streams; k/n streams negative (false change) or positive (receipts)
```

Protocol and controls: [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md). Reported next to these: `gate only`, `direct full`, `typed table`, `direct bandit`, flips, hint-shuffle drop.

### Amendment 2026-12-17 (after smoke, before trial)

The permuted-flag control leaked through log structure in the smoke run (see protocol amendment 5). The leak check in the second other prediction and gate 5 uses the random-receipt null arms (`null decomposed`, `null value all`) instead; the claim (neither is above `frozen E0`) is unchanged. No main prediction changed.

## Related

[Protocol](../../normalize/PROTOCOL.md) · sibling experiments `2026-12-17-normalize-address-learning`, `2026-12-17-normalize-residual-beyond-menu`.
