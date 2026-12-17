# PPPC research continuation log

Read latest dated entries first, then [the technical handoff](docs/reference/continual-learning-handoff.md). This is the decision trail, not a list of every run. The experiment records are authoritative for predictions and results.

## 2026-12-17 · Design decision after the failed null

Next candidate [local deadline conventions](lab/experiments/planned/2026-12-17-local-deadline-conventions.md): assign arbitrary local policies to meaningful kinds of work. Keep the same observable work and all candidate dates while changing the local preference between workspaces. Do not give the actual classifier an intent field. Four valid choices, two outside the old menu. Require zero-data policies to be uninformative by balancing the data-generating mechanism rather than by comparing to a weak default. The main new distinction is between learning what a request means and learning what this user wants done with it. Only the latter varies by workspace in this test. Controlled simulation, not permission to observe actual user activity.

## 2026-12-17 · Withdrawing the first normalization study

[Full audit and evidence](lab/spikes/normalize-invalid/NOTES.md). Do not count the first three normalization findings. Gate 5 failed. Public-only reproduction of a random-receipt control explained the flaw in the expected baseline: 3,977 records had a valid proposed output outside the inherited menu, **all 3,977 had exactly one**. No training was needed to pick it. Simply choose that output when available, otherwise E0: 7,617/12,288 vs 6,907 for E0. This is a retrospective construction, not a fresh win. A separate independent trial will check strict receipt accounting, sealed public views and matched random controls. Its result can inform whether a detector should leave the menu, but this generator cannot establish learning to choose between genuinely different new outputs. That requires a different challenge with multiple valid non-expert options.

## 2026-12-17 · Rebuild a learned gate on another machine

Run `python -m lab.portable_learn.demo` in a fresh clone with NumPy. [Extraction and replay directions](lab/portable_learn/README.md). This goes beyond replaying predictions: the one-stream demonstration executes SQLite, reconstructs the weight update from observed outcomes, restarts with only an inference file and frozen public test features, then checks against the measured margins. Stream zero was fixed before export, not selected for a good result. Local SQLite 3.45.1 and archived receipts reproduced 20 → 26 optimal out of 32 with six real regressions. Test this first if migrating without model access. Do not treat it as fresh evidence or represent it as a deployed agent.

## 2026-12-17 · Scope succeeded in aggregate, failed the harder generality check

[Prospective crossing](lab/experiments/results/2026-12-17-crossed-scope/summary.md): 384 new families, 768 actual worlds in 4,608 presentations. The frozen activation-based domain classifier saved 2.03 pp mean excess cost vs global replacement. No clear advantage over a two-phrase rule; the reordering-only contrast did not establish savings. The [conditional value check](lab/experiments/results/2026-12-17-policy-value-gate/summary.md) saved a further 0.24 pp but made 20 more errors. Its extra practice evidence would cost far more than the savings at that horizon. The fixed typed rule is perfect here. **Stop optimizing this SQL generator as a product.** What it taught us: initial solutions can be reused and sometimes get a better address from another plan's payoff. Addressing, whether to intervene, and decision severity must be measured separately. Confidence in a known layout is not a guarantee of utility.

Next work: public Retail as an interface check, and an independent executable language task where the old actions can be wrong together. Require an explicit comparison to just fitting a direct learner. Track how many cases no gate can fix and whether a small value update helps there. Carry forward fresh tests with multiple renderings, expose verification economics, and keep deployable CPU checks portable. No deployment or permission to monitor personal work.

## 2026-12-17 · A correction needs an operating region

[Exploratory admission replay](lab/spikes/return-admission/NOTES.md) combined the old and newly learned gates. A single linear separator trained only to distinguish their practice state distributions selected between them without a template ID at inference. On the three fixed presentation groups that gave 2,425/3,072 optimal choices, 5.62% excess. Unconditional replacement gave 2,188 and 9.48%, the original gave 2,186 and 8.80%. The earlier radius did poorly. This is not a fresh trial. It might detect template tokens or numeric distributions instead of useful case-dependent differences. [Portable replay tests](tests/unit/test_return_gate_records.py) now cover the sealed curves and the new exploratory counts.

Before trusting an address detector, deny it the easy domain token: mix similar and dissimilar wordings and test whether the supplied old/new choice really tracks a useful change. A separate public Retail benchmark track is testing whether credible score-only work is feasible without hidden policy access.

## 2026-12-17 · Returns can teach a local gate

[New acquisition](lab/experiments/results/2026-12-17-return-trained-switch/summary.md): 16 comparisons per stream, no new sign labels. 639 → 816/1,024 optimal, 23 → 173/314 reversal pairs, 6.86 pp less mean excess work. Against the same action menu on original wording the unconditionally substituted gate cost 12.85 pp more. Against an explicitly hand-specified rule this entire task is already solved. Don't advocate the learned system for it. [Actionable disagreements](lab/experiments/results/2026-12-17-disagreement-budget/summary.md) supply more labels at eight comparisons but reward advantage is inconclusive. [A single observed plan](lab/experiments/results/2026-12-17-one-observed-plan/summary.md) helped slightly if randomized and centered; 16 complete comparisons beat 32 single outcomes. These are three readings of one study. The local gain did not repay the full rival cost over a short evaluation.

Next investigate conditional activation of a learned gate. Can a controller choose old vs updated gate using only information available before acting? Compare against leaving the old gate alone, global replacement and a direct action learner. Check both errors a gate can fix and errors that no existing branch could fix. Move next to an executable task with more than a few fixed templates; controlled SQL is useful for identification, not evidence of open-ended coding skill.

## 2026-12-17 · Retrospective negative transfer control

[Cross-fitting on an old SQL cohort](lab/spikes/outcome-only-address/NOTES.md) used price differences on **match/violate** during training, then measured **satisfy/do not match**. A cost-weighted mean contrast gave 9.46% excess vs frozen 10.17% and fixed positive 8.79%, no clear gain. The true sign would have achieved 1.62%. This is a closed-cohort analysis, not confirmation. Don't conflate it with the independent prospective trial that directly practices the two troublesome expressions. It is possible to acquire a local correction and still not transfer it to an unseen expression.

## 2026-12-17 · First portable checkpoint

`967cedc` adds [a NumPy-only deployment replay](lab/portable_route/README.md). Exported into a new directory, ran without repository or model dependencies on the import path and checked against earlier sealed outputs. Treat these five chosen families as mechanism illustrations, not new trials. Copy this before leaving the original platform. Raw state coverage is a subset, but the archived predictions include the entire previous evaluation.

Next independent questions locked `2e6d134`, `c57a809`: can return differences supervise a gate without fresh meaning tags; do verified disagreements buy more than uniform labels; and can randomized one-plan logging replace executing a rival? The tiny rehearsal caught an axis bug before main measurement; `deb0b7b` fixed and tested it. No new outcome claims in this entry.

## 2026-12-17 · Next question: can feedback teach addressing?

At `1e296e5` we had a compact gate and two value functions. The gate needs a direction for expressing the current condition. Routing by closeness of whole states is too coarse; supplying the correct branch produced a large gain on the same state. That suggests **freeze both value functions first**. For each independently executed comparison, evaluate which branch would have reduced cost. Train the gate only where it could matter; count uninformative agreements, ties, and both-wrong cases. Do not train with the true sense, counterpart query or a preferred answer unless marked as a privileged comparator. Require a direct policy trained on exactly the same outcomes, an always-one-branch baseline and an oracle ceiling.

Decision sequence: (1) cheap engineering and retrospective learning curves on the archived bank, (2) independent fresh-family test with new calibration and audit examples, (3) transfer to unseen expressions and a domain without a complete handwritten expert, (4) test branch selection vs updating values on cases where existing options are insufficient, (5) measure verification economics and rejection. Change course if a simple rule wins, a gate has little leverage, or an apparent benefit depends on a repeated phrase. A meaningful result is a deployable small mechanism with measured boundaries, not a requirement that our preferred neural design win.
