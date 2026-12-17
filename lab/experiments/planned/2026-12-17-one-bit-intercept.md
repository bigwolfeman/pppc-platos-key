# Experiment: One-bit intercept pressure

Status: planned

Date proposed: 2026-12-17 UTC
Owner: PPPC · one local response

## Question

Does suppressing the global action-bias update improve a one-pass activation learner when each incoming request yields only one binary response?

## Hypothesis

In the [streaming pilot](../../spikes/one-pass-public/NOTES.md) epsilon-greedy beat sampling, but the learning rates also differed. Each incoming vector has unit norm; the intercept coordinate of one has the same magnitude as **the entire vector** and moves every future choice regardless of similarity. A single rejection can move all requests too far toward other actions. This is distinct from the ability of the hidden state to represent intent. Removing that coordinate may help when policy assignments are nearly balanced. On a skewed queue it could erase a useful prior.

## Predictions

Main prediction: removing the intercept update improves final fresh-request accuracy for failure-aware epsilon-greedy at matched step size 1, paired interval above zero under the balanced convention schedule.

Other predictions: the no-intercept variant improves acceptance during learning as well as after; the improvement shrinks under strongly skewed deadlines.

If supported, prefer input-dependent writes unless a demonstrably useful base rate exists. If not, identify whether suppressing the bias interferes with exploration. If inconclusive, check the size of global changes, decision switches and sign of early estimates rather than tuning on the holdout.

## Method

```
freeze new one-pass public practice and test sets excluding every previously embedded request, verify no collisions
run all learners on identical chronological observations in each workspace, using only earlier normalization state
charge exactly the action chosen at each step; learner sees one bit only, never a true class, other choice or repeated check
cross sampling and epsilon-greedy at matched rates, and include no-update, success-only, context-free and full-label references
save and reopen weights, seal forecasts before audit rewards, compare both prequential and test acceptance
```

Design sketch only. Before acquiring features, specify the precise splits, balanced/skewed mappings, receipt corruption sensitivity, estimator, seeds, available reward policies, matched-log replay control, call limits, compliance, and gates. This is a new held-out cohort, not permission to repeat the previous score. A bias ablation is not a claim to solve arbitrary language.

### Execution lock · 2026-12-17 UTC

[Full lock](../../bias_stream/PROTOCOL.md). The new tests use previously unembedded, disjoint texts of all 77 categories from the public train release; no published test utterance can enter this run. The loader checked availability, not outcomes, before this amendment. One previous diagnostic benefited from a different combination of exploration rule and learning rate. Test matched cells and fixed logs. The prospective prediction is about the bias update with the entire rest of the learner held fixed. Do not silently reinterpret the previous reported learning rates as equivalent.
