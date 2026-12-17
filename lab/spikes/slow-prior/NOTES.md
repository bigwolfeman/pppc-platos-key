# Does global evidence need a slower write?

Post hoc on the [closed intercept cohort](../../experiments/successes/2026-12-17-one-bit-intercept.md), no fresh verdict. Fixed before remeasurement. With unit local inputs, an intercept update contributes a constant to every future request while the data-dependent update scales by their cosine. That can swamp conditional decisions; a genuine base rate still matters. Can a small global term capture the frequent action without the variance of SGD at unit global step? Use already observed pre-head vectors, no additional GPU. No user data or deployment.

```
reproduce the archived actors for 32 mapping blocks, all rotations, clean and noisy, balanced and skewed
freeze local step 1, greedy with epsilon=.1, failure-aware rule, strict single outcome, same schedules and shared randomness
for global step gamma = 0, 1/256, 1/64, 1/16, 1/4, 1 and inverse-square-root step 1/sqrt(t) (one-based):
    simulate the actor's own actions and bits, train W with step 1, update b with step gamma
    score real practice choices and terminal greedy held-out predictions; report modal vs non-modal separately on skewed
require endpoint parity with the archived matched controllers before interpreting this sensitivity curve
```

Use the same FP32 GEMV and arrays as `lab.bias_stream.core` for exact endpoint checks, including softmax and noise. Theories about conditioning are exploratory. Report **all** settings and raw counts, not a primary winner, and do not claim independent evidence for a best setting after observing results. This does not change the deployed default. Inspect whether results rely only on the dominant label. If promising, freeze a single low-cost rule and assess independent tasks before promoting it.
