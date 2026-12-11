# Experiment: Counterfactual write selection

Status: planned

Date proposed: 2026-12-11
Owner: home learning handoff

## Question

Does measured benefit on historical decision replays choose a better bounded lesson bank than recency?

## Hypothesis

A verified correction is useful only if it changes subsequent behavior. Past rescues minus regressions should identify useful rules more often than a clock does.

## Predictions

Main prediction: at equal lesson capacity, replay-selected lessons give more correct ordinary first audit decisions than most-recent lessons, with a paired family interval above zero.

Other prediction: replay selection beats uniformly sampled credible lessons.

If supported, test the selection rule in a new stream with real costs. If not, keep the simpler baseline and check whether replay had any discriminating information. If inconclusive, repeat on independent projects with more separate past examples.

## Method

```
use the same fixed history, host, seed, choices and checker as Project decision transfer
before audit, compare each past replay item with its scoped note vs without it
rank records by mean paired correctness lift, ties resolved by recency
keep four per project; compare most recent, seeded random and surprise × credibility
read one by the same lexical rule from each bank; do not use audit scores to update
pair by item on the entire first ordinary audit; resample whole families, 95% interval
```

Surprise is negative log probability of the verified action under no-memory label scoring, averaged over earlier replay cases. Credibility is binary in this controlled test: only adjudicated records are eligible. This is a controlled special case, not a full utility model. Match slots, text format, history, read and inference budget; reuse paired past scores for all selectors and report their acquisition cost separately. Record selected IDs, ties, overlap, rescues, regressions, and exception harm. Gates: distinct replay vs audit prefixes, no access to future checks, equal capacity, complete grid. Banks compete across families so the family interval is conditional on the realized bank; it does not estimate variation over new banks. See [test register](../../decision_replay/DESIGN.md).

### Method amendment 2026-12-11 · before registered outcomes

The main comparison still uses lexical reads, four slots per project, seed 0. Add the following **diagnostics** to distinguish writing from finding, following independent review. No new model calls. No change to Predictions or stopping rules.

```
for each frozen bank and ordinary or exception case:
    use the existing forced result if its exact scoped rule was kept, else use none
    compare ideal_uplift with ideal_recency, ideal_random and ideal_surprise
    compare each ideal read with the actual lexical read (gains and losses)
for each project, enumerate the 495 four-slot subsets of its 12 rules
    count net flips vs none using forced-minus-none outcomes for kept rules only
combine the two independent histograms (245025 bank pairs); locate the locked uplift bank
```

This isolates retention under perfect family addressing, not perfect task performance. Include every case, not just hits. The histogram is an exact finite reference for uniform random banks **under this reader on this audit**, not a significance test, a new sample or an optimization target. Use one fixed bank across ordinary and exception cases. Never use this diagnostic to tune policy or choose the reported comparison. Report ties as well as strict wins. It does not replace the registered seeded random arm or imply independent outcomes across templates.
