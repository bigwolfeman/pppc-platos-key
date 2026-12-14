# Meaning before binding

**Inconclusive, wrong sign.** Given a clause in isolation, does asking the model to prepare to reword it move the answer in a more useful direction than asking it to prepare to copy it? We did not generate tokens. Both prompts ended at the same native chat decision position. They used the same number of distinct clauses and equal padded compute. Layer-15 states for all three clauses were averaged per option, with no oracle identification of the relevant clause. The resulting evidence difference goes through the same bridge as in the original contextual arm. No test partner enters the decision.

| Evidence readout | Directed / 128 | Direction ties | Both projects / 128 | All four / 64 | New decisions / 256 | Familiar / 128 | Agree / 128 | Unrelated / 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prepare paraphrase | 58 | 5 | 16 | 2 | 132 | 116 | 119 | 124 |
| Prepare exact copy | 70 | 5 | 11 | 1 | 127 | 117 | 119 | 126 |
| Original contextual read | 87 | 2 | 27 | 4 | 149 | 114 | 119 | 125 |

Direction means the correction to the East-minus-North margin is larger for the project needing East; tie is a miss. The paired difference for meaning vs literal was −9.38 points [−25.00, +5.47] across 32 independent streams: eight improved, 14 tied, ten declined. The secondary all-four difference +1.56 [0, 4.69] was also inconclusive. Direction vs ordinary context was −22.66 [−40.63, −4.69]. This does not rule out other layers, actual paraphrase generation or training a projection on isolated representations. It does not show the raw host lacks semantic information.

Use the [shared reproducible report](../2026-12-14-new-wording-consolidation/summary.md#audit-and-reconstruction) and [full results](../2026-12-14-new-wording-consolidation/result.json) for all metrics and timing. These are the same held-out cases, calibration and machine as the third-wording test. No extra rental. The [postscore geometry](../../../spikes/meaning-geometry/NOTES.md) is exploratory.
