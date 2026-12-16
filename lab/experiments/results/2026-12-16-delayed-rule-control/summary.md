# When the current row cannot tell you what to do

A deliberately simple diagnostic. An instruction specifies one of two signs. After unrelated distractors choose between candidates tagged with opposite signs. The distractors and terminal observations are identical in both members of a pair, and the rule flips. A deterministic history-blind learner thus gets one right per pair by construction. This is a test of whether learning alters useful within-sequence computation, **not** a claim of transferable persistent knowledge or a language-model benchmark.

[Precommitment](../../successes/2026-12-16-delayed-rule-control.md) · [all counts and intervals](result.json) · [loss curves](curves.json) · [receipt](receipt.json) · [scoring states](models.pt) · [sealed predictions](scores.npz). Predictions `4e21b29`; implementation `cd0bdf4`. Each cell reports complete pairs for seeds 0, 1, 2 in order. Training covers 1–8 distractors; only 4–8 is primary. Longer delays are a separate diagnostic. No averaging of partner decisions in the model.

| Arm | 1–3 /192 | 4–8 /320 | 9–12 /256 |
|---|---|---|---|
| All hidden and output weights trained | 192,192,192 | 320,320,320 | 256,256,256 |
| Random hidden, fit only output | 80,2,19 | 69,0,0 | 6,1,0 |
| Train recurrent factors and output | 192,192,192 | 320,320,320 | 253,256,254 |
| Train input and output, freeze recurrence | 192,192,192 | 320,320,316 | 256,256,27 |
| Current only, no rule | 0,0,0 | 0,0,0 | 0,0,0 |
| Current only, explicit rule | 192,192,192 | 320,320,320 | 256,256,256 |
| Full model after history reset | 0,0,0 | 0,0,0 | 0,0,0 |
| Full model after history exchange | 0,0,0 | 0,0,0 | 0,0,0 |

On the main 640 single decisions per seed, zeroing history yields **320** right; exchanging histories yields **zero**, vs **640** intact. Direct rule access solves every pair without recurrence. Importantly, changing only the input transform and output while keeping a random recurrent matrix nearly solved the main problem, but that recipe broke at longer delays in one seed. The proper inference is that representation adaptation helped relative to output alone, not that learning every recurrent parameter was necessary.

Paired percentile 95% interval over 320 unseen pairs after averaging three seeds. Not 960 independent pairs. One CPU training run, 83.8 seconds, no paid resources. Same model function as [the harder Farm transfer test](../2026-12-16-recurrent-history-sidecar/summary.md) but controlled sign observations instead of real game states. See [one-axis interventions](../../../spikes/recurrent-rule-axis/NOTES.md) for a separate analysis of learned trajectories.
