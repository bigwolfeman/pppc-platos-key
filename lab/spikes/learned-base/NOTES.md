# Learn the base rate without seeing every label

Retrospective CPU analysis after [global rate sensitivity](../slow-prior/NOTES.md). Same situation schedule and noise, archived states. No fresh claim. The reference dominant action is not available to a local learner. Compare a cheap per-action success estimate from its own one-bit log vs an intentionally separated contextual correction.

```
start each actor by choosing actions 0,1,2,3 in that order on the first four distinct requests
then explore on 10% using the common randomized assignment, otherwise choose argmax
prior-only: maximize (successes+1)/(attempts+4), separately for each action, every selected bit counts
local-only: zero intercept, same past-mean normalized activation vector and failure-aware SGD step 1 as before
separate: use global log smoothed rates as fixed offsets when scoring, update only the input-dependent weight matrix
    collect global counts only from forced warmup and randomized choices to avoid conditional-selection distortion
    also test counting every self-selected action, with selection bias, as a diagnostic
compare 0.5 and 1 times log prior strength, fixed before running; no momentary confidence threshold
```

One own action and one bit at each step per arm, never another plan. Four balanced and four skewed rotations × clean/10% flipped replicas per stream. Prior-only uses all outcomes because its own decisions do not depend on the input; the deliberately biased all-data hybrid does. Report true cumulative hits including exploration, final test hits and frequent vs infrequent counts, no cost assumptions beyond the one-bit contract. Include noisy skewed behavior; no minority denominator for balanced cells in claims. No privileged state in training; derive the frequent **evaluation** label from the simulated rotations. Matrix shrinks to zero for the context-free arm. Attribution, archive, labels and inference scope inherited from the [registered trial](../../bias_stream/PROTOCOL.md). Run `PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lab/spikes/learned-base/check.py ROOT OUTPUT` from the repo with the archived bias-stream root. No additional monetary cost. The goal is to understand limitations, not select or install a universal setting.
