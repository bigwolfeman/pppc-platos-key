# Align at input or output?

Descriptive comparisons specified while the registered reader is running, before inspecting outcomes. No second model pass or fitting. The four balanced margins were recorded at input. Check if one noisy label/position coordinate is dominating the parent prior, and whether it masks the fast signal. Never use a paired test counterpart as input.

```
recover signed scores from the original, relisted, relabeled, both, in canonical coordinates
count sign disagreement on novel inputs and compare mean absolute parent margin before/after averaging
evaluate the isolated signed increments and matched ideal 1×, 2× and 4× corrections on the original input
also apply the same mean parent margin to every evidence writer in an offline control
report complete novel conflict groups, single choices and guardrails for each, without postselection
```

Aggregated parent scores can be near zero simply by suppressing a label preference. A scalar sign by itself is not a deployed reader and need not preserve agreement. Additional comparisons are not the registered semantic-transfer tests. Gain recombinations are ideal arithmetic, not BF16 inference.

## Retrospective check on the averaged prior

The registered combined diagnostic solved 32 groups where the same fused branch on the original prior solved 15 and the output vote alone solved zero. This invites a challenge: perhaps it merely weakened the parent. Recombine only released logits with the measured BF16 effect, never give an arm new evidence. Treat this as retrospective; no threshold is eligible for adoption.

```
use fixed project-blind shrinkage from calibration scores only (least-squares scalar mapping native margin to four-view mean)
compare each of the three two-view corrections to the base margin and the joint four-view average
keep the same balanced activation correction across comparisons, no extra inference or retraining
measure common (shared project shift) vs opposed (project-dependent) energy of each writer on conflict twins
```

A two-view *output* check continues to use four views in the writer and reader. It does not demonstrate that a two-view model suffices. The native-to-mean scalar fits all calibration tasks, not separate task types. Analyze all groups and guardrails; these are opportunity diagnostics only.

## Results

Only 43/256 new conflict answers were unanimous across all four parent views, 20 of those correct. Median absolute preference dropped from 1.50 to 0.9375 under signed averaging. In the normalized 2×2 Hadamard decomposition of signed margins, 47.6% of squared magnitude was common across views, 0.8% varied with relisting, 39.9% with name binding and 11.6% with their interaction. These are descriptive squares of scores, not shares of all latent information or causal explanations.

For the balanced full branch the measured placement of the correction moved toward opposing choices on 99/128 new twins vs 40/128 for single-view full and 43/128 for the equal-compute clause control. The common share of squared score movement was 19.8%, 64.6% and 63.0% respectively. Wrong project associations also produced opposite shifts on 99/128; correctness needs independent measurement. The isolated sign of the ideal balanced increment got 218/256, 44/64 complete groups, but only 88/128 agreement and 65/128 unrelated: not a substitute for the parent.

Holding the realized balanced branch correction fixed: the original prior solved 15/64 novel quartets, the calibrated scalar shrinkage (0.79156 × original) 21/64 and all four averaged priors 32/64. Average of original and relisted alone: 12. Average of original and binding-flipped alone: 34. Average of original and both transforms together: 24. A two-view **output** average looks interesting, but still used the four-view memory. It was found after looking, and the scalar control does not exclude every scale-only alternative. Do not claim the two passing rows identify a cheaper system until both writing and reading actually use that budget on fresh inputs.

Replay `PYTHONPATH=.:src python lab/spikes/aligned-vote/check.py "$D"` for [ideal strengths](result.json), `decompose.py` with the same argument for [realized correction and controls](decomposition.json), with `D=lab/experiments/results/2026-12-14-evidence-width-transfer`.
