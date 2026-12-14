# Where did the update go?

Retrospective diagnostic after reading the registered scores. No new model inference, fitting, tuning or change to the registered outcome. The controlled pair success rate did not increase. Determine whether the action margins changed differently when two projects required opposite decisions, or changed the same way across the two. Distinguish immediate A transfer from later forgetting and measure sensitivity to batching.

```
for each exact matched report with a different project name:
    compute change in East minus North margin from native to each checkpoint
    split the two changes into a common and an opposing component, report squared shares
    compare the sign of the opposing component against the required change
    compare exact same prompts on the swapped pass for a measure of numerical instability
compare retained project A decisions before and after B vs native and print gains and harms
measure how often a purported text intervention changes unrelated identical prompt scores
```

Each pair of margins gives two orthogonal components. Summed squares are descriptive, not calibrated probabilities or new independent replicates. This tests output behavior, not the localization of information inside the host. A common shift can be meaningful elsewhere. Opposing effects could be tiny compared with rounding. Preserve both the same-name and swapped-name measurements, no replacing predictions with a more favorable read.

## Observed

The two conditions in each comparison here are **the same report shown to two different projects**; the main study's switch/stay pairs instead change report evidence *within* one project. Those two counts have the same denominator but answer different questions.

Protected after B vs native: the change in East minus North margin moved the same way in 125/128 project twins, opposite ways in 0/128, and had a zero in at least one project on the other three. A perfectly general common shift can benefit one project when it harms the other. Of the sum of squared changes, 99.85% was the common component. The signed project-specific difference pointed correctly on 50, incorrectly on 49, and tied on 29. It is not a measure of the percentage of model knowledge shared. The separate after-A checkpoint was already dominated by common shifts (99.82%).

As a numerical check, looking up the paired task's protected result instead of the explicit swap pass changed 1/256 answers and 30 margins. The same unrelated prompts in the explicit-note vs native batches differed in 1/64 decisions, full-history vs native 0/64. Different batch lengths and BF16 arithmetic are plausible, not proven, causes. Native vs disabled within the same batch was exact. Don't attribute small differences across batching conditions to learning alone.

Replay from the repo with `PYTHONPATH=.:src python lab/spikes/voice-interference/check.py lab/experiments/results/2026-12-13-persistent-activation-corrections`. The [archived output](result.json) is exploratory, not an independent test of a new method.

**Concrete example** (selected after measurement, family 16, pair 0). The two choices were the same in both projects. East ran on a draft build in production; North ran on the shipped build in staging. Project Pebble's artificial convention selects the draft build (East), while Project Heron's selects staging (North). East minus North went from −6.75 to −2.25 on Pebble and from −6.75 to −2.25 on Heron. Both changed +4.50 toward East, preserving the same final North selection. History plus the verified rule got both right. These conventions were randomized test labels, not software advice.

The [next proposal](../../experiments/planned/2026-12-14-contrastive-project-writes.md) targets the *difference* between project responses. A loss on the difference is insensitive to adding the same scalar to both margins. That alone cannot guarantee correct actions or eliminate a common effect of parameter updates on unseen examples.
