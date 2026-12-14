# Direction before threshold

Exploratory only. After seeing that both warmed heads got zero complete paraphrased conflicts, ask whether the scalar bridge signal itself is absent, misdirected or failing to cross the host's pre-existing decision threshold. Use only sealed outputs; no refit or GPU. This is not a new accuracy claim on these examined tests.

```
for each project twin, orient the difference in corrections toward the project that requires East
separately check the sign of each correction, the host margin, and their observed combined action
for conflict quartets test whether any single positive weight on the correction could satisfy all four decisions
measure a prespecified diagnostic sweep of scalar weights on ideal logits, also report agreement and unrelated losses
compare warmed with cold and swapped, split repeated vs paraphrased expressions; use whole-family intervals for direction
```

The reader at inference is the actual BF16 head; these algebraic diagnostics use logged ideal FP32 increments. An oracle choosing a scale per group is not a deployable method. A side signal used alone discards the host, which may sacrifice agreement and unrelated behavior.

## Follow-up diagnostic: let the practice data select a mixing rule

Design after the preceding output analysis, **before** fitting a gate. Not a prospective test or a claim of additional model performance. For the warmed contrastive branch and, separately, warmed ordinary:

```
for each held-out stream, use only the practice scores of the other 31 streams
compare absolute correction and absolute host margin as candidate confidence cues
fit one threshold: follow the correction above its magnitude cutoff OR below a host-magnitude cutoff
allow extreme cutoffs including always host or always correction
maximize correct practice choices; ties prefer fewer interventions, then correction-magnitude cue
separately fit the best fixed scale on the registered diagnostic grid, ties prefer smaller scale
freeze each before evaluating the omitted stream; no test labels, group types or paired inputs in prediction
report all 512 decisions and complete groups in each category for both readers
```

The underlying corrections used their own stream's practice labels. A gate fit on such in-sample effects can be overoptimistic. The held-out predictions come from the previously opened archive, so entirely fresh replication is required. Compare to the original actual BF16 read and ideal FP32 sum. A hard decision based on a sign is an ordinary-output diagnostic, not a live intervention.

## Results

**The effect is not just amplitude.** For a matched twin define the correction as pointing the right way when it raises the margin *more* for the project that needs East than for the one that needs North. On familiar wording the warmed contrastive branch ordered all 64/64 twins correctly before summing with the host. On paraphrases it ordered 38/64 correctly [45.3%, 73.4%] over 32 paired families. The exchanged-label control got 0/64 and 23/64. This comparison uses both twins for analysis; the actors did not see their twin at inference.

| Readout | Familiar decisions / 128 | Familiar groups / 32 | Reworded decisions / 128 | Reworded groups / 32 | Agreement / 128 | Unrelated / 128 |
|---|---:|---:|---:|---:|---:|---:|
| Native margin | 64 | 0 | 62 | 0 | 124 | 128 |
| Warmed contrastive correction alone | 125 | 29 | 75 | 10 | 82 | 56 |
| Actual BF16 branch + parent | 101 | 10 | 72 | 0 | 127 | 128 |
| Ideal additive margin | 102 | 11 | 70 | 0 | 126 | 128 |
| Practice-selected 4× gain | 121 | 26 | 74 | 6 | 114 | 125 |
| Practice-selected switch | 117 | 23 | 67 | 2 | 111 | 119 |

The correction in isolation is a diagnostic scalar sign, not an independent model run. The median absolute correction fell from 2.56 on familiar wordings to 0.66 on rewordings. Median native absolute margins were 2.3125 in both. Even using a different hypothetical positive scalar gain per group, only 12/32 reworded groups could be solved by the resulting affine choices. This last bound uses the labels and is not a candidate algorithm.

Calibrating on the *other* 31 streams' practice decisions selected gain 4 in all 32 folds for warmed contrastive, 1 for ordinary. The warmed contrastive fixed scale recovered 32/64 conflict groups vs 10/64 actual, but broke 13 agreement decisions and three unrelated ones that the actual branch had right. All categories: 434/512 vs 428/512. The learned binary switch did worse overall (414/512). These are retrospective calculations on previously viewed outputs; **do not deploy, do not re-label the registered trial, and do not assume 4× is a good operating point**. For ordinary, counts were 432/512 for the ideal scale-1, 428/512 actual and 413/512 for the switch. BF16 head projection makes a small number of choices differ from ideal arithmetic.

Run from repository root with `PYTHONPATH=.:src` and `D=lab/experiments/results/2026-12-14-contrastive-project-writes`. `python lab/spikes/binding-direction/check.py "$D"` reconstructs [signal and scale curves](result.json); `python lab/spikes/binding-direction/gate.py "$D"` reconstructs [cross-stream fits](gate.json). No call to an LLM or access to saved model weights is needed.
