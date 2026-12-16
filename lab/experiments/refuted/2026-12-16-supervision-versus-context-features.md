# Experiment: Supervision versus context features

Status: refuted

Date proposed: 2026-12-16 UTC
Date run: 2026-12-16 UTC
Artifacts: [results/2026-12-16-supervision-versus-context-features](../results/2026-12-16-supervision-versus-context-features/tables.md)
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

## Results

[Counts and contrasts](../results/2026-12-16-supervision-versus-context-features/tables.md), [result.json](../results/2026-12-16-supervision-versus-context-features/result.json), [pair rows](../results/2026-12-16-supervision-versus-context-features/rows.jsonl.gz), [practice plays](../results/2026-12-16-supervision-versus-context-features/practice_outcomes.jsonl.gz), receipts. Code commit `dc16940` (follow-up code and fixtures committed, digests sealed, disjoint smoke passed before the trial), 32 fresh streams, 8,293 test pairs, official executor on every play. The first study's design file is reused unchanged. The expert head chosen on practice was expert0 in 17 streams, expert2 in 9, expert1 in 4, expert3 in 2. The planned file was written before the first study's grade stage was read; the first study's result was known before the follow-up ran.

Synthetic fresh families, 1,002 verified reversals, 3,657 stable pairs, 24 practice slots:

| reader | both right on reversals | both right on all verified | false reversals (stable) | regret |
|---|---|---|---|---|
| best expert head (chosen on practice, no learning) | 512 / 1002 | 3,301 / 4,659 | 630 | 0.0739 |
| expert head plus matched correction | 382 / 1002 | 3,235 / 4,659 | 602 | 0.0628 |
| expert head plus independent-worlds correction | 386 / 1002 | 3,260 / 4,659 | 588 | 0.0615 |
| matched centered reader, no script | 283 / 1002 | 3,333 / 4,659 | 429 | 0.0546 |
| same reader, outcomes shuffled across slots | 127 / 1002 | 860 / 4,659 | 2,294 | 0.3026 |
| same reader, random number in place of cash | 138 / 1002 | 2,917 / 4,659 | 620 | 0.0886 |

Main contrast: corrected minus best expert head alone, both right on reversals: 382/1002 vs 512/1002, **-0.130 [-0.168, -0.092]** over 32 streams (tally: 57 only corrected, 187 only expert, 325 both, 433 neither). Matched minus independent correction: -0.004 [-0.042, +0.033]. Matched centered minus shuffled: +0.156 [+0.101, +0.212]; minus random context: +0.145 [+0.097, +0.192]. The correction did help the unscripted reader (+0.099 [+0.063, +0.136] corrected vs plain matched centered). Official crop table (1,228 reversals): corrected 603 vs expert 959; larger farm (306): 108 vs 134.

## Verdict

**not supported**: a matched-world correction on the best scripted expert head lowered the fraction with both decisions right on verified reversals, 382/1002 vs 512/1002 (-0.130, 95% paired stream interval -0.168 to -0.092, 32 streams). Both extra expectations about the learned reader held: real outcomes and a real cash feature are each needed (the shuffled and random-context readers collapse), and matched worlds did not make the correction larger than independent worlds. Mixed: the corrected score has lower mean regret than the expert alone (0.0628 vs 0.0739, descriptive) because it makes fewer costly mistakes on stable pairs, but it gets fewer reversals right. The learned model is needed only if the scripted estimate is unavailable; where it exists, a fixed expert head was better on reversals in every stratum. Limits: one game and design (selected to avoid scripted ceilings), linear ridge correction fit to 24 slots, a single continuation rule, residual defined on the practice-selected head, no tuning of correction strength.

## Updated hypothesis

Learned correction to a scripted estimate does not pay at 24 practice slots with a ridge on a linear cash term. The learned reader is a floor that works only with real outcomes and real cash, not a competitor to the scripted estimate. Test a bigger practice budget (in the first study the matched reader's both-right on reversals rose from 0.20 to 0.33 between 6 and 48 slots) before concluding the correction cannot help, and use a regret-weighted objective since reversals-only scoring penalizes the learned reader more than profit does.
