# Experiment: Normalized early acquisition

Status: planned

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
