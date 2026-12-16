# Experiment: Close calls versus committees

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC home · cost of acquisition

## Question

Does disagreement between nine readers offer more than a single reader choosing a close call when both see the same eight candidate comparisons?

## Hypothesis

[Situation-only disagreement](../successes/2026-12-16-disagreement-guided-practice.md) performed almost as well as joint search on d5. It might find uncertain decision boundaries rather than merely small predicted reward differences. An ensemble should then beat absolute margin even with uniform rivals. Short feature vectors, rather than disagreement, might also drive the result.

## Predictions

Main prediction: the nine-reader voting policy improves mean d5 relative score over minimum absolute predicted gap after 32 verified comparisons, paired stream interval above zero.

Other predictions: voting again beats uniform after 32 verified comparisons on d5; it also beats picking the shortest feature difference without consulting predictions.

If supported, port situation-only disagreement to a frozen language representation. If not, prefer the cheaper of the supported methods before testing a high-dimensional encoder. If inconclusive, do not infer equivalence; compare acquisition cost and verify the signal on independent tasks, not more seeds on these same outcomes.

## Method

```
draw fresh disjoint streams, choose one random rival per task without looking at rewards
form eight nominated action differences before consulting any model
select a task by vote split, minimum predicted absolute gap, or a matched control
verify only the two complete proposals for that task and update the method's own reader
publish only the full non-ensemble weights, not votes or training history
seal all new choices and compare held-out action returns by stream; measure acquisition and update time
```

[Protocol and gates](../../close_call/PROTOCOL.md). This numerical CPU test measures learning, not long-term retention, official RSI, language-model training or unrestricted planning.
