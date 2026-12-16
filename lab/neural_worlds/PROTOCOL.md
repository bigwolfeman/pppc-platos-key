# Matched-world reversal protocol

Locked before any measurement. [Experiment](../experiments/successes/2026-12-16-neural-worlds-matched-reversals.md). Synthetic CPU study, not an official benchmark, no language model, no GPU, W&B waived; Hydra omitted (deviation, not waived) (plain OmegaConf in `configs/neural_worlds.yaml`, outputs under ignored `ignored/neural_worlds/`).

## Environment (public descriptors vs hidden mechanics)

A **case** is two candidate job batches A and B (5 jobs each, a dependency DAG) and a **world** (constraints). The agent executes one batch. Profit = value earned by deadline (linear decay to zero over 3 late time units) minus resource cost. Execution is a discrete-event, EDF list scheduler with backfilling under per-resource capacity ([world.py](world.py)).

- Public job descriptors: duration, demand on three resources (cpu, memory, io, 0..3 units), value, nominal deadline, predecessors.
- Public world: posted price per resource unit-time (0.6..3.0), capacity per resource (3,4,5), deadline scale tau (0.8..1.4).
- Hidden mechanics, identical in every world and never stated in a descriptor: a per-resource surcharge on posted prices h=(+0.20,-0.10,+0.15) and a 1.5x duration overrun for jobs with io demand >= 3 (values per the amendment below). The strongest scripted control (public simulator) is the same executor without them. Practice outcomes are the only route to this information.
- A **matched world** differs from the base world in exactly one of seven constraints (3 prices by factor >=1.7, 3 capacities, deadline scale by >=0.25). A **random world** is an independent draw.
- A **reversal pair** is a case whose verified winner differs between the base and matched world. A **stable pair** keeps the winner. Ties (|diff|<1e-9) are excluded and counted.

Verification: every executed schedule is a ledger; `verify_ledger` re-derives capacity, dependency, duration and profit by time-grid accounting. Gate checks on samples at every stage.

## Roles and split ([split.json](split.json))

| Role | Families | Quads | Purpose |
|---|---|---:|---|
| dev (in, fresh) | practice / fresh | 800 + 800 | environment qualification with comparators only |
| smoke practice, in, fresh | practice / practice / fresh | 200, 300, 300 | training gates; LR and ridge-alpha choice; no hypothesis measurement |
| practice | cpu, mem, io, balanced | first 1000 primary (2000 for curve) | practice with verified outcomes |
| test in-family | same four families | 3000 | fresh actions, familiar families (secondary) |
| test fresh-family | cpu_mem, mem_io, cpu_io, pipeline | 6000 | **primary**: fresh families and fresh actions |

Every quad draws two batches from two different families of its pool, so batches are fresh identities; `identity_disjoint_all_splits` hashes every batch and requires no reuse across all roles. Seeds are per-role `SeedSequence([role_seed, index])`. A quad has base world, matched world and random world from separate streams.

## Pseudocode

```
practice budget n quads, matched or random second world -> 4n verified cells either way (equal cost)
for each architecture and objective and initialization seed s:    # same seed = identical starting weights across arms
    train f(batch, world) -> profit on the 4n verified cells
for each test quad, per cell independently (no paired world or other cell visible):
    decide A if f(A,w) > f(B,w) else B
grade against verified outcomes; whole-case paired bootstrap

objectives:  ordinary  = mean (f-y)^2                       # = mean-term + centered-term, equal weights
             mean_dod  = ordinary + 4 * mean (I_f - I_y)^2   # I = (g(A,w)-g(B,w)) - (g(A,w')-g(B,w'))
             shuffled  = mean_dod with the w' half of I taken from another quad
```

## Arms

Learned readers (raw posted descriptors only, no formula features):

- Neural interaction reader: DeepSets, job rows concatenated with world, 32 hidden, 2 layers, mean pool, head sees world again. Five matched initializations.
- Main-effect linear: ridge on summed job descriptors + world. Bilinear linear: plus every job-feature x world-feature product. Cubic ridge: all monomials up to degree three of per-job descriptors and world, summed over jobs (generic expansion; it contains the cost monomial among 815 terms; reported as a strong generic control, labeled as such). Linear arms are exact closed-form minimizers of the same objectives.
- Data x objective grid: matched/ordinary, matched/mean_dod, matched/shuffled, random/ordinary, random/mean_dod. Neural also: world-blind reader trained on matched/mean_dod (negative control; cannot reverse).

Fixed comparators (never trained, or fitted only as stated): oracle (true executor), public simulator (executor on posted rules: strongest public-information script), posted formula (value minus posted price x demand x duration), maximum-value routine, minimum-resource-time routine, **structural fit** (executor with hidden h and overrun fitted by coordinate search on 800 matched practice cells: an informed upper reference that assumes the true mechanism class).

## Metrics

On fresh-family and in-family test cases, primary budget 1000: both-decisions-correct fraction on reversal pairs; per-cell accuracy on all non-tied cases; mean profit regret versus the oracle's choice; false-reversal rate on stable pairs; counts better/worse/tied per case. Per case the five initializations are averaged first. Interval: 10,000 whole-case resamples, percentile 95%, `default_rng(0)`; test cases are the independent unit (fresh batches, worlds drawn independently). Initialization spread reported separately. Whole curve: budgets 250, 500, 1000, 2000.

## Decision rules

- A contrast is positive/negative if its interval excludes zero, otherwise "can't tell".
- The learned reader is **needed** only if its best prespecified arm beats the public simulator on reversal both-correct with a positive interval. Whether it adds anything over the structural fit is reported separately.
- Operational check: per intervention kind (price/capacity/deadline), both-correct for learned arms against positive controls (oracle, structural fit) and negative controls (world-blind, fixed routines, shuffled pairing).

## Gates (a failed gate is a broken run)

Environment (dev, comparators only): oracle reversal share of non-tied quads in [5%,40%] in both dev sets and every intervention kind produces at least one reversal; public simulator reversal both-correct in [0.50,0.97] (headroom both ways); fixed routines exactly 0 on reversals; posted formula less accurate than the public simulator.

Training (smoke, disjoint): all arm losses fall below half of their first value; LR grid {1e-3,3e-3,1e-2,3e-2}, choose the lowest final ordinary loss, and no tested arm diverges; interrupted-and-resumed training equals uninterrupted (max parameter difference <1e-6); saved reader reloads to identical predictions; per-cell prediction ignores the paired world; peak RSS <2048 MB; ridge alpha from {1e-4,1e-3,1e-2,1e-1} by smoke validation MSE (ordinary, matched data). Controls: oracle 1.0, routines and blind reader 0 on reversals.

Trial: identity disjointness, ledger recheck on samples, reload-versus-retrain prediction match, memory.

Stop rule: any gate failure aborts the trial; fix, document an amendment, rerun smoke. The trial runs once; no seeds or arms are added after test outcomes. Smoke and dev never touch test roles.

## Amendment 1 · 2026-12-16 · environment hidden strength (before any learned-reader measurement)

First dev qualification (comparators only, no learned reader, test roles untouched) failed the headroom gate: with h=(+0.50,-0.20,+0.35) and overrun at io demand >= 2 the public simulator got reversal both-correct 0.143 (in-family dev) and 0.328 (fresh dev), accuracy about 0.66, below the 0.50 floor and too weak to be called a strong scripted control. Changed only the hidden mechanics, tried three candidates in a fixed order on the dev split, kept the first meeting all gates: h=(+0.20,-0.10,+0.15), kappa 1.5, overrun at io demand >= 3. Candidate 1 (+0.25,-0.10,+0.15) gave 0.477 on dev-in, so was rejected; candidate 2 gave 0.523 dev-in and 0.560 dev-fresh. Predictions are unaffected. Environment constants in `world.py` (`TRUE`) and this file are the locked values; the test fixtures and golden profit were updated in the same commit.

Dev re-qualification with the amended mechanics (comparators only): reversal share of non-tied quads 88/800 in-family and 75/800 fresh-family, every intervention kind has reversals (capacity 2-9%, price 11-22%, deadline 10%); public simulator reversal both-correct 0.523 / 0.560, accuracy 0.809 / 0.818; posted formula 0.273 / 0.333 reversal both-correct; both fixed routines exactly 0. All environment gates pass. Also fixed in the same commit: the structural-fit comparator now carries the true overrun threshold (it previously defaulted to the old one, a bug caught by its constructed-fixture test).

## Amendment 2 · 2026-12-16 · training constants from the disjoint smoke split (before any trial measurement)

First smoke (200 practice quads, disjoint seeds) showed: every world-aware arm's loss fell to 0.09-0.13 of its first value, restart difference 0.0, reload difference 0.0, per-cell independence passed, oracle 1.0, routines and blind reader exactly 0 on reversals, peak RSS 727 MB. The gate as worded ("all arms below half") also counted the world-blind negative control, which cannot fit world-dependent outcomes (ratio 0.76, tail flat). Gate corrected: world-aware arms below half, blind arm only has to decrease; this is a wording error in the gate, not a change of arms. Applying the precommitted choice rules: learning rate = lowest final ordinary train loss among {1e-3,3e-3,1e-2,3e-2} = **0.03** (no divergence; max loss after step 10 stayed below the first loss), ridge alpha by smoke validation MSE on smoke in-family cells = **0.01 main, 0.01 bilinear, 0.1 cubic** (cubic's best value sits at the grid edge; not extended). These are locked in `configs/neural_worlds.yaml`. The smoke is rerun with them before the trial.

**Execution note · 2026-12-16 after trials.** The original implementation misread the brief: the owner waived W&B, not Hydra. Both synthetic studies used the checked-in OmegaConf driver with explicit overrides instead of a Hydra launcher. No retroactive rewrite of the measurement or reruns. The comment in the config is clarified; use the original study commits for the measured version. Intervals conditional on five initializations and the simulated environment. Do not read the result as a gain on aggregate regret, natural decisions or a claim that an exact structural model was unavailable.
