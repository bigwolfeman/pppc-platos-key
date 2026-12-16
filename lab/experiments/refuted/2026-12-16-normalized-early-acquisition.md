# Experiment: Normalized early acquisition

Status: refuted

Date proposed: 2026-12-16 UTC
Owner: PPPC home · representation crossover

## Question

Does selecting a near-boundary practice situation transfer from typed numerical state to a frozen 9B language representation at a budget of eight verified comparisons?

## Hypothesis

In the [close-call study](../refuted/2026-12-16-close-calls-versus-committees.md) normalized margins looked best at eight comparisons on harder tasks. The direction may transfer if activation space captures the uncertainty that matters. Alternatively, the activation readout may prefer crop identity over the public state as in the earlier frozen study.

## Predictions

Main prediction: normalized-margin acquisition on Qwen features improves mean executed d5 score after eight comparisons over uniformly chosen situations with the same Qwen readout, paired whole-stream interval above zero.

Other predictions: the same comparison is positive using numerical features throughout; nine voting readers on Qwen features beat uniform acquisition with the Qwen readout.

If supported, test the policy in a different task before deployment. If not, use crossed labels to distinguish selection from the reader, and prefer verified structured state if it works. If inconclusive, inspect stream variance and do not change depth or budget to rescue the result.

## Method

```
lock 32 independent fresh streams, each with 64 practice opportunities and 16 harder test farms
freeze the same proposed comparisons for both feature spaces before generating any feedback
extract one causal activation per candidate with frozen Qwen; withhold all grades from the GPU
select one situation in each eight-task block using previous outcomes only, and verify exactly one pair
for each policy train both readouts on those same earned labels; publish and restart
freeze predictions for all crossed policies before collecting any audit scores
compare full-plan outcomes using paired stream resampling at eight comparisons
```

[Shared protocol](../../active_voice/PROTOCOL.md). Independent of the recurrent learning test. One bounded activation capture; no language-model update, official RSI claim, or forgetting objective.

## Results

[All 22 selector-reader pairings plus unchanged and hindsight controls](../results/2026-12-16-normalized-early-acquisition/summary.md). After eight comparisons, Qwen normalized acquisition and Qwen scoring reached the reference on 25/512 tasks vs 23 for uniform with the same scoring. With numerical acquisition and numerical scoring the normalized-minus-uniform change was +0.02212 [−0.00297, 0.04667], 151 better and 93 worse. Qwen voting versus uniform acquisition with Qwen scoring was +0.00006 [−0.01351, 0.01226], 171 better and 163 worse. Neither secondary interval excludes zero.

## Verdict

can't tell: normalized Qwen versus uniform acquisition with a Qwen reader was +0.00363 [−0.01142, +0.01886] in mean d5 relative score, 196 better, 191 worse, 125 tied. There is no demonstrated improvement at this verification budget, and no proof of equivalence.

## Updated hypothesis

Use **Structured versus latent readouts** to test a compact representation of the operational facts alongside the activation readout. In the uniform comparison with labels exactly matched, the numerical reader beat Qwen by +0.06036 [0.04004, 0.08076], 275 improvements and 121 losses. Qwen was not shown to lack information: pooling, feature engineering, dimensionality, amount of experience and the learning rule can all matter.
