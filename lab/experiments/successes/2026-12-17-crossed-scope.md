# Experiment: Crossed correction scope

Status: success

Date proposed: 2026-12-17 UTC
Owner: PPPC · conditions of use

## Question

Can a two-domain linear support classifier improve over globally replacing the original gate when wording and layout vary independently on identical physical workloads?

## Hypothesis

[The admission replay](../../spikes/return-admission/NOTES.md) found a benefit on two familiar presentations. If the learned operating region mainly detects a particular layout, small syntax edits could make the new gate inapplicable or misaddress the original one. Compare a support classifier with fixed and matched lexical alternatives.

## Predictions

Main prediction: activation-domain support reduces mean excess work vs global replacement across an equally weighted cross of familiar and alternate expressions, with and without a layout change, paired interval above zero.

Other predictions: the benefit remains on changed layout alone; the same classifier also improves over never activating the new policy on the full cross.

If supported, compare input-domain similarity with estimated conditional utility before adopting it. If not, determine whether the gate, the value functions, or the small compatibility model broke. If inconclusive, report how many address decisions and actions changed before scaling.

## Method

```
freeze the two prior gate readers and the admission projections learned on prior public practice only
cross expression identity, layout and polarity within the same unseen workloads
compare nested activation gate to global deployment, no deployment, inexpensive lexical checks and supplied domain
seal every action before the independent in-memory query evaluator
estimate cost on repeated presentations with original policy stream as resampling unit
```

[Protocol and budget](../../scope_grid/PROTOCOL.md). New forecast after earlier public outcomes, distinct holdout.

## Results

[Counts, bounds, receipts](../results/2026-12-17-crossed-scope/summary.md). 3,243 of 4,608 optimal choices with conditional activation vs 3,062 global update, 2,998 original and 3,255 lexical control. Same layouts: +4.96 pp [3.95,6.07] saved vs global. Reordered: −0.89 pp [−2.32,0.58], not confirmed. The original comparison never updating lost overall by 2.66 pp [2.00,3.33].

## Verdict

supported — domain classification reduced mean excess work 2.03 pp [1.02,3.07] vs global replacement, improving 508 and worsening 327 presentations (25 of 32 streams up). The benefit on reordered text alone was not established, and there was no advantage over the exact-phrase control. Not a deployment result.

## Updated hypothesis

Domain discrimination can preserve useful alternate policies, but a domain is not a stable unit of meaning. Hard-coded recognition or a competent operational rule remains competitive. Test in conditions with many naturally occurring expressions and real uncertainty over which state matters.
