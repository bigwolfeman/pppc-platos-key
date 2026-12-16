# Experiment: Supervision versus context features

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC home · decision boundaries

## Question

When a reader learns from matched starting-cash worlds, does the gain over a closed-form scripted estimate come from the **outcome supervision**, or only from having a cash-per-plot feature in the reader?

## Hypothesis

[World-paired decision learning](2026-12-16-world-paired-learning.md) compares matched and independent sampling with the same reader. It cannot say whether the learned correction is needed once a scripted fluid estimate of final cash exists, nor whether supervision or the cash feature carries the effect. The scripted heads already encode compounding and plot limits, so a learned correction helps only where they are mis-specified. Real outcomes should repair those errors; a fit to scrambled outcomes or to a meaningless context column should not.

Filed while the first study's trial ran, before its grade stage was read.

## Predictions

Main prediction: adding a matched-world centered correction (fit on practice outcomes) to the best scripted expert head raises the fraction of both decisions correct on held-out verified reversals above that scripted head alone, in fresh streams.

Other predictions: the matched centered reader fit to real outcomes beats the same reader fit to outcomes shuffled across practice slots, and beats the same reader given a random per-world number instead of cash per plot. The correction added to an expert head is not larger when its practice worlds are independent rather than matched.

If supported, the scripted estimate is not enough and paired supervision earns its cost; test on a task whose scripted estimate does not exist. If not supported, ship the scripted estimate and report the learned reader as unneeded here. If inconclusive, count how often scripted and corrected decisions differ on reversals before enlarging the test.

## Method

```
reuse the world, fork, executor, design.json and stream builder of the first study with a fresh seed namespace
for each stream and primary size 24 fit on practice outcomes only:
    best_expert = expert head (0..3) with most correct practice forks, ties to lower index   # scripted, selected on practice
    residual target = log(final cash) - expert score(option, world)      # expert score is log of its final-cash estimate
    matched correction   = centered reader fit to the residual on matched rows
    independent correction = the same fit on independent-world rows (same action triples, equal cost)
    shuffled supervision = matched centered reader whose outcomes are permuted among practice slots
    random context       = matched centered reader whose cash feature is replaced by one fixed random number per world
    corrected score = expert score + correction(option, world)
predict every test world from public numbers; seal; then play both options in lo, hi and hip
report both-correct on verified reversals, false reversals, regret, per-world accuracy; interval over whole streams
```

No spend. CPU, one thread. Same gates, split sealing, smoke and clean-git rules as the first study. Outcomes of the first study stay untouched; only fresh streams are used.
