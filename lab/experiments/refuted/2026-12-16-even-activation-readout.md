# Experiment: Even activation readout

Status: refuted

Date proposed: 2026-12-16 UTC
Owner: PPPC home · sign-independent features

## Question

Does adding a component that reads magnitude independently of sign improve a frozen Qwen activation reader with only eight verified comparisons?

## Hypothesis

In a [small recurrent positive control](../../spikes/recurrent-rule-axis/NOTES.md), the magnitude of a centered coordinate, not its sign, causally separated two prior instructions in one of three runs. A purely linear readout may overlook such distinctions. The result was synthetic, not a prediction of the cited paper or evidence about Qwen. With a small feedback budget a quadratic term may amplify irrelevant variation instead.

## Predictions

Main prediction: a fixed equal-weight sum of linear and quadratic kernels beats the matched linear kernel on mean executed d5 relative score after eight uniformly acquired comparisons, paired whole-stream interval above zero.

Other predictions: the same change improves over the original unnormalized linear reader; the pure quadratic kernel beats the matched linear kernel.

If supported, test causal coordinate interventions, not just decoding. If not, do not add quadratic capacity on the strength of a toy code. If inconclusive, inspect changed actions and opportunity before adding higher degrees.

## Method

```
reuse only the locked uniform training choices from the 32-stream Qwen experiment
per stream center activation vectors on its 16 selected endpoints and unit normalize
fit the same pairwise profit-gap ridge on a linear, quadratic or equally mixed feature kernel
compile the quadratic component to an eigensystem in the training span; discard raw pairs
restart and require exact agreement with a direct kernel readout on practice
freeze terminal choices before either study may grade test interventions
report paired empirical intervals over whole streams, not independent claims on previously known outcomes
```

Locked during activation extraction and **before any practice or audit outcomes from these streams**. This is a separate question on the [same original prompts, simulator, extractor, budget and split](../../active_voice/PROTOCOL.md), not an independent replication. Seed 0, all 32 streams, eight uniform pairs per stream, same 512 held-out decisions and score. No more GPU or test executions. Center only at the training endpoint mean within stream; no other anchor. Zero-length centered rows remain zero. For unit vectors u and v use L = u dot v, Q = L², H = (L+Q)/2. Train on the difference feature Gram, ridge penalty its trace divided by eight, exactly as in the first linear fit. Full rank within that span in FP64, no thresholding. Ties first alphabetic. Include an original raw-linear replay gate before grading; require equality of all unnormalized choices against the parent study. 10,000 percentile resamples of entire stream means, NumPy default_rng(0). Positive 95% interval supports, negative contrary, overlap inconclusive. CPU, at most five minutes, disjoint smoke first. No evidence of temporal dynamics follows from a kernel gain alone. This is task scoring, not a new class of long-term memory.

## Results

[Complete second-order comparison](../results/2026-12-16-even-activation-readout/summary.md). The mixed readout reached reference profit on 29/512 tasks, vs 26/512 centered linear and 23/512 raw linear. Mixed minus raw was +0.00753 [−0.00111, +0.01702]. Quadratic alone versus centered linear was −0.00030 [−0.01266, +0.01216]. No comparison rules out zero.

## Verdict

can't tell: mixed minus centered linear gave +0.00742 [−0.00018, +0.01538] mean d5 relative score. 101 tasks improved, 80 worsened and 331 tied. An interval narrowly crossing zero is still inconclusive under the locked rule.

## Updated hypothesis

For **Structured versus latent readouts**, test a compact task-relevant nonlinear map before paying for a full polynomial lift. A causal synthetic example of a sign-invariant representation does not imply the same encoding in a frozen language model.
