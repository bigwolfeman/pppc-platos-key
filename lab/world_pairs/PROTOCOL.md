# World-paired learning protocol (Farm, CPU only)

Experiment: [World-paired decision learning](../experiments/refuted/2026-12-16-world-paired-learning.md). Code: `worlds.py` (worlds, forks, official executor), `readers.py` (fits, scripted controls), `study.py` (build, practice, read, grade), `stats.py` (counts, bootstrap), `run.py` (Hydra stages). Config: [configs/world_pairs.yaml](../../configs/world_pairs.yaml). Not an official SelfImprove-Bench score: only the pinned Farm generator and executor are reused.

## Task

Official Farm game from SelfImprove-Bench `569438708d3de1989ba9cbcd0667bf79d2cc5d30` (`ignored/bench/rsi`, checked clean and pinned by `lab.field_views.farm`). The decision is the **first planting** on day 1. A fork forces one of two crops at decision 0; every later decision follows one fixed continuation rule (`lab.farm_search.engine`, head from `design.json`). The plan goes to the unmodified `FarmBenchmark.play`; reward is the executor's `raw_score` (profit in cash). The engine forecast must equal the executor profit, and the executor must report the altered starting cash, or the run stops.

**World change.** One physical edit: `initial_money`. Same family means same catalog, plots, horizon, rules. Task id and `reference_profit` (official `calculate_reference_profit`) are recomputed so the task stays valid. Profit is never divided by a stale reference. Three worlds per family: `lo` (lean cash), `hi` (ample cash), `hip` (`hi` plus 25 percent, a small change used to measure false changes). Cash per plot is fixed by `design.json` and scaled by plots (16 plots small, 24 large).

**Families.** `small`: official difficulty 3 shape (16 plots, 16 days, 8 crops); `large`: difficulty 5 shape (24, 24, 12). *Synthetic* families come from the official `generate_task` over a crop file of freshly drawn numeric crops (log-uniform seed price 10..450, ROI 1.25..4, maturity 4..13, yield from {1,2,3,5,8,10,13,20}). *Official-catalog* families come from `FarmBenchmark.construct` (real crop table) with fresh seeds.

**Action identity** is the public triple (seed price, maturity, gross). Within one stream a triple never appears in both practice and test, and none equals an official table triple in practice or synthetic test.

**Fork pairs** are drawn before outcomes: a uniform unordered pair of crops eligible at lean cash (net positive, `1 + maturity <= horizon`, seed price `<=` cash), random order. Eligible at lean cash implies eligible in the richer worlds. No selection on gain.

## Design selection (outcome-bearing, own seeds)

`stage=calibrate` plays 150 families times 4 pairs (role `calibration`, used by no other stage) for six pre-named candidates (cash per plot lo/hi and continuation head, listed in the config). Rule: a candidate is eligible if verified reversals are at least `min_reversal_rate` of verified pairs. Among eligible, take the candidate whose best scripted control (eight scripts below) has both-correct on reversals closest to 0.5; ties go to the lower index. If none is eligible, take the highest reversal rate. This avoids a ceiling (scripts solve everything) and a floor. It makes the regime a selected one; report it as such. `design.json` is written once, committed, and never edited.

## Streams, split and budget

32 independent streams. Per stream: a pool of 48 practice slots, nested prefixes of 6, 12, 24, 48 (primary 24); test families 40 synthetic small, 12 synthetic large, 16 official-catalog small, up to 4 distinct pairs per family. Each test pair plays two crops in three worlds (12 official plays). Practice slot: one family and one fork pair; matched practice plays the pair in `lo` and `hi` of the same family; independent-worlds practice plays the same pair in the same `lo` and in the `hi` world of a **different fresh family that contains the same two action triples**. Both cost four plays per slot (checked). Streams share no families. Seeds come from `SeedSequence([20261216, role, ...])`; smoke uses namespace 20261223. `split.json` holds sha256 digests of the built study; prepare must reproduce them.

## Readers (public numbers only; no outcome of any paired world or option at read time)

Features per option: 7 action numbers `a` and `z = log(cash / (plots * 50))`. Target `y = log(final cash)`. Pseudocode in `readers.py`.

| Arm | Practice rows | Fit |
|---|---|---|
| matched centered (**paired learning**) | lo + hi of one family | within-action centered ridge on `a x z` plus mean term from group means |
| independent centered (**main control**) | lo + hi of a different family, same triples | identical fit |
| matched / independent ordinary | same rows | ordinary ridge on the same columns |
| matched / independent action-only | same rows | ridge on `a`; cannot reverse by construction |
| scripted: `expert0..3` | none | `lab.farm_challenge.expert` closed-form fluid estimate, one per head |
| scripted: `prior0..3` | none | the continuation priors, blind to cash |
| scripted best | selected on practice | scripted head with most correct practice forks at the same size |
| oracle ceiling | n/a | privileged better crop; not an arm |

Ridge strength from {0.01, 0.1, 1, 10} by leave-one-slot-out squared error of within-world option gaps on practice rows only.

## Measures and statistics

Per pair: winner of each world is the crop with strictly higher official profit. **Verified reversal**: `lo` and `hi` both have a winner and the winners differ. **Stable**: same winner. Report per arm: both-correct on verified reversals (**main**), per-world accuracy, false reversals (predicts different crops on a stable pair), small-change false flips (hi vs hip stable pairs), normalized regret `(best - chosen) / best`, ties. Context swap (matched centered, P=24): rank each reversal pair with the partner world's cash; counts how often the swap yields the partner winner.

Main contrast: both-correct on verified reversals, synthetic small test stratum, size 24, matched centered minus independent centered, pooled over streams as `sum correct / sum reversals`. Interval: 10,000 resamples of whole streams, `default_rng(0)`, percentile 95 percent; draws with no reversals omitted and counted. Independent unit is the **stream** (its practice and test families are disjoint from every other stream). Secondary: the same contrast at sizes 6, 12, 24, 48; the 2 x 2 of sampling by fit; matched centered vs best scripted control and each script; official-catalog and large strata; swap; false changes; regret. Secondary contrasts are descriptive. Whole-pair tallies (only-A, only-B, both, neither) accompany the main contrast.

## Gates (a failure is a broken run; fix and rerun)

Engine forecast equals executor profit on every play; executor sees altered cash; reference profit valid; role disjointness; matched vs independent budgets equal; pair-eligibility in all worlds; deterministic rebuild equals `split.json`; checkpoint round trip; predictions sealed before any test play; smoke (disjoint seeds, 2 streams) passes all stages before the trial; clean git for every stage; single thread; no GPU.

## Costs

CPU only, one thread, no network. Expect a few minutes to under an hour. No spend.
