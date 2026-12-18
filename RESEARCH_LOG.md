# PPPC research continuation log

## 2026-12-18 · Learn where to write?

[SCoL design review](docs/reference/self-consolidation.md): first separate experience-dependent write placement from a fixed learned preference. Proposed only, no new run.

## 2026-12-18 · Literature review and two adversarial controls

[Nine sources and a proposed one-outcome switch](docs/reference/pppc-nine-sources.md). [Lexical](lab/spikes/lexical-rehearsal/NOTES.md) narrowly won final balanced clean 228,299 vs 225,491. [Policy-dependent reflection](lab/spikes/decision-reflection/NOTES.md) preserves distances yet flips every decision. No actual host transfer inferred.

## 2026-12-18 · Spacing confirmed on the other public request bank

[Registered transfer](lab/experiments/results/2026-12-18-rehearsal-transfer/summary.md): +6.00 pp vs once and +8.34 pp vs equal-count immediate repetition on nearly balanced clean tasks. Frequency alone wins on skew. [Local workflow](lab/portable_rehearsal/WORKSPACE.md) and offline reports replace dependence on the original machine. Full pilot replay matched in a fresh NumPy-only environment.

Read latest dated entries first, then [the technical handoff](docs/reference/continual-learning-handoff.md). This is the decision trail, not a list of every run. The experiment records are authoritative for predictions and results.

## 2026-12-17 · Let the updated policy choose the next action

[Own-policy simulator](lab/spikes/matched-bit-refit/NOTES.md#own-policy-rehearsal--closed-simulation). With a maximum 256-row buffer and one received bit per arrival, the changing policy got 29,237/78,848 practice decisions right vs 27,204 once, and 37,922 held out vs 34,740. Immediate repetition hurt. Full-buffer consolidation reached 42,124 but could not affect the practice stream. On skewed noisy jobs, 256 lost 388 held actions. This is a closed-data diagnostic; the next meaningful test is **prospective**, not another selection from these runs. Lock 256 vs once and immediate with balanced and skewed/noisy controls on another task, measure total work during learning and after separately, and charge verifier calls, compute and temporary memory. See the [restart checkpoint](docs/reference/transfer-checkpoint.md).

## 2026-12-17 · Immediate repetition was worse than a single update

[Matched 4,928-update control](lab/spikes/matched-bit-refit/NOTES.md#bounded-rehearsal-vs-immediate-repetition) held causal feature normalization, action logs and step sizes constant. Balanced held-out hits: 34,740 once, 32,872 eight times immediately, 35,319 in chunks of 64, 37,720 at 256 and 42,124 at 616. This rules out *simply increasing the update count* as a sufficient explanation on that log. Full FP32 state storage here means about 9.6 MiB for the workspace; the raw data require consent if extended beyond this public experiment. Next: test whether changing the learner's own future exploration preserves the benefit. No claim of a live always-on agent.

## 2026-12-17 · Rehearsal alone recovered most of the balanced gain

[Repeat the same gradient](lab/spikes/matched-bit-refit/NOTES.md#repeating-the-exact-same-update), same logged actions and outcomes, hold the final training mean fixed: 34,781 → 38,107 → 40,595 → 42,258 optimal out of 78,848 after 1/2/4/8 passes. Shuffled replay reached 42,283. Changing to ridge was not required to recover most of the gain on balanced assignments, but the same conclusion fails under skew. No new labels, yet additional compute and temporarily stored activation rows. This is retrospective evidence for **offline replay**, not evidence of autonomous introspection, imagined counterfactual correctness, or an independent confirmation. Next test a fixed-budget replay buffer and compare with an equal number of updates concentrated on current examples. A fresh confirmation should fix the replay schedule before any scores are opened.

## 2026-12-17 · The one-bit history contains more than the online weights

[Offline refit](lab/spikes/matched-bit-refit/NOTES.md), **exploratory**. Keep the actions, bits and states of the bias-off actor. No extra labels or alternate executions. A batch uniform-partial-label fit gained 7,780/78,848 decisions over its online actor on balanced tasks; recentering alone gained 41. Separate chosen-action regressions on the same skewed log reached 55,022, beating the learned mode's 51,200 while recovering 8,013 rare actions. This is the clearest rationale yet for offline consolidation. Do not call it live improvement or tune new thresholds on the same outcomes. Next test whether repeating the *same* SGD update on the paid log or changing the estimator explains the gains, and whether serving can be compiled to fixed weights without carrying the archive.

## 2026-12-17 · A verifier has to be cheap and trustworthy

[Analytic replay](lab/spikes/exception-coverage/prices.json), not measured prices. On the skewed queue with 10% of mistakes falsely accepted and a retry costing one quarter of a successful outcome, the verifier could wrongly refuse at most 11.22% of correct decisions to break even. Charging 0.05 per initial check reduces that tolerance to 5.06%. A retry can undo a correct answer. **Do not enable automatic intervention** based on these simulated costs. Prioritize deployable one-pass behavior and make the cost assumptions visible.

## 2026-12-17 · A retry changes the question

[Closed rank diagnostic](lab/spikes/exception-coverage/NOTES.md): on the 27,648 cases a learned frequent-choice prior missed, the local top choice repeated the same bad answer 10,075 times. Excluding it **after** a reliable refusal and trying one additional option could rescue 14,894 vs 9,216 expected at random. This is not a one-bit, one-action improvement; it adds verification and another attempt. A better next decomposition is to study whether the **ranking excluding the prior** carries useful information independent of the initial decision, then quantify reliable vs mistaken feedback before recommending any retry.

## 2026-12-17 · Only some mistakes are addressable

[Opportunity bounds from the previous replay](lab/spikes/exception-coverage/bounds.json). Even a perfect switch between the learned prior and the current local policy could repair only 10,066 of 27,648 errors on skewed jobs; 17,582 cannot be corrected by switching those two outputs. The clean skewed guard must keep fewer than 0.444 times as large a fraction of harmful changes as useful ones to break even. The confidence threshold exceeded that cost. This motivates a comparison to **expanding the set of proposals**, not merely fitting a better switch. Next measure how many correct rare actions were second- or third-ranked, before designing further supervision.

## 2026-12-17 · Confidence is not override value

[Fixed thresholds, retrospective](lab/spikes/exception-coverage/NOTES.md): using the local actor's own randomized probes, the independent rate estimate found the common choice in every clean skewed workspace. The high-confidence tail still hurt: at gap >4 it fixed 1,427 cases and spoiled 2,612. At gap >2 on balanced jobs it fixed 3,402 and spoiled 355. The threshold improved selection relative to equal-count random intervention, but none of the six cuts made a net gain under clean skew. Don't confuse a better ranking with a positive expected return. Next bound the opportunity for a decision-aware guard under a one-receipt budget.

## 2026-12-17 · Retail L2: measure action coverage first

[Conservative correction trial](lab/experiments/refuted/2026-12-17-retail-conservative-guard.md), full unmodified public Runner and scripted support actor. Reversing the exploration term yielded 506/3,825 accepted presentations vs 488 optimistic, +0.47 pp [−0.19,+1.14] by window, **inconclusive**. A smaller typed model with the same pessimistic rule got 679. This is one schedule with five learner seeds, not 3,825 independent observations. Only 262/765 distinct jobs fit the available action scaffold; the other 503 scored zero for every policy. Treat a numerically near-zero interval endpoint for wrong overrides as inconclusive. Arithmetic on replays verified all 12,240 episode scores. No claim of official leaderboard quality or that one sign change solves misapplication. If revisiting Retail, expand the action repertoire and distinguish shared-context misassignment from exploration first. Do not repeatedly tune this stream. The working bottleneck here is *also* absence of the right action, not just learning when to choose among known actions.

## 2026-12-17 · The mode is attainable without an oracle

[One-bit prevalence diagnostic](lab/spikes/learned-base/NOTES.md). A four-counter success/attempt learner found the frequent choice in **all** skewed workspaces, even with noisy practice. It got 51,200/78,848 right but zero of the less frequent cases. A contextual model adding the full estimated log prior got 49,966, including 4,693 rarer decisions right. Under balanced mappings the latter got 33,494 vs 19,792 for the prior. This closed-data diagnostic strengthens the baseline, not our claim to beat it. Test whether a model can learn *which exceptions are worth overriding*, using realized conditional benefit at fixed coverage instead of claiming a high average means it has learned details.

## 2026-12-17 · The cost of a slow prior

[Closed-data seven-rate diagnostic](lab/spikes/slow-prior/NOTES.md) reproduced both endpoints exactly. Rate 1/16 kept 34,066/78,848 balanced answers right vs 34,740 with none. On skewed jobs it got 51,612 vs 38,576 without bias. But the known modal action alone scores 51,200. At 1/16 only 2,763 of 27,648 less common actions were right vs 10,066 with bias removed. **The accuracy gain mainly reflects predicting the common choice**, not stronger understanding of exceptions. The next baseline is the *learned* mode under single-bit feedback. Test allocating separate predictors to a broad prior and exceptions instead of conflating both in one score. No fresh confirmation for a chosen rate yet.

## 2026-12-17 · A global write is not a local correction

[Fresh single-bit result](lab/experiments/results/2026-12-17-one-bit-intercept/summary.md). Matched rate and epsilon, 616 new training and 616 disjoint evaluation utterances from the unused Banking77 training pool. Disabling the bias improved balanced test acceptance 36.45% → 44.06% (32/32 blocks), but **cost 11.11 pp when one deadline applied to 50/77 intents**. Same-action logs changed the estimates, not the sign. Thus the apparent gain from exploration alone was overstated; conditioning and update size matter. A hidden vector of unit length receives the same total update scale as the constant intercept. Only the first update's contribution is filtered by future cosine similarity. The question is not globally disable bias or not; can a slow population estimate coexist with fast contextual corrections? A [sensitivity check](lab/spikes/slow-prior/NOTES.md) is next, explicitly reusing the closed data. Check majority and rare cases separately before considering promotion.

## 2026-12-17 · One observed action, not four

[Streaming pilot](lab/spikes/one-pass-public/NOTES.md), **retrospective**. The strict learner received a single bit on its own selected action and used only the past input mean. No repeated verification or labels of unchosen alternatives. On the closed Banking77 adaptation, 37.2% for a failure-aware update vs 25% fixed and 30.5% success-only. A 10%-exploration variant reached 44.0%. These comparisons are between whole policies, **not** controlled evidence for one update or exploration rule: their step sizes and realized action histories differ. Using four labels per job gave 52.7% for supervised one-pass SGD and 76.8% for ridge. The apparent gap is partly optimization, not proof that positive/negative feedback is inadequate.

Next: [untangle the global intercept](lab/experiments/successes/2026-12-17-one-bit-intercept.md) on fresh requests. A unit bias feature has as much norm as the entire activation and writes to every action context. Test missing bias explicitly and cross the exploration policies at matched learning rates; separately report the effect when each reads exactly the same logged feedback. Don't hide a shift in which jobs are answered correctly behind a single final percentage.

## 2026-12-17 · Retail L1: reward improves hidden decisions, but exploration is expensive

[Full test](lab/experiments/refuted/2026-12-17-retail-signal-reader.md) on the pinned public ServeLearnBench Runner with a scripted actor replacing the model. It is **not** a leaderboard result. The local logistic reader got 876/1,200 hidden test presentations vs typed 818/1,200 and shuffled 731/1,200 (240 underlying requests repeated over five seeds). It got only 511/720 fully specified presentations right vs 143/144 with the one-run documented policy. Fixed docs got 0/240 hidden, triggering the registered headroom guard. Local minus typed on hidden +4.8 pp [−0.8,+10.7] was inconclusive even without that guard. This shows a signal relative to shuffled features, not that a complex local model is needed. No future labels, evaluator or category entered the learner. The compact committed ledger has 6,144 test decisions from one schedule, not 6,144 independent data points. Independently verified with the pinned environment. **Do not assume all harm is from exploration**. The interface prevents switching optimism off only on test jobs, so investigate phase-blind abstention or conservative action selection on new scenarios. No changes to upstream protocol. Separate the cost of making changes from their accuracy when made.

## 2026-12-17 · Small serving checkpoint verified

[Weight-only reproduction](lab/spikes/public-weight-replay/NOTES.md): collapsing the public deadline ridge to 4,096 × 4 plus center and intercept in FP32 changed **zero** actions in either raw or two-view conditions (394,240 each). Exported workspace zero only, 82,686 bytes per reader. A clean process reproduced all 3,080 archived choices for this mapping without any training rows, text, lookup or dual coefficients. This is an engineering demonstration, not proof that a new host or a new task works. The input is **pre-head**, not the layer-15 format used in the older SQLite demos. Frozen parent inference is still required for new text. Next: strict one-attempt streaming learning, currently under independent implementation.

## 2026-12-17 · Public language confirmation and cheaper practice

[Banking77 adaptation](lab/experiments/results/2026-12-17-public-intent-transfer/summary.md) confirmed the final pre-vocabulary state advantage at 16 examples per intent: 305,028/394,240 local choices vs 291,204 lexical and 280,540 nearest activation. That's **3,080 public test utterances**, reused for 32 assignment blocks × four rotations; not a new benchmark accuracy. Single raw view 303,044: only 0.50 pp behind two views, likely a better engineering starting point on a Spark. A lexical nearest-example baseline led at one shot. No pretraining novelty claim. [Learning which verification to request](lab/experiments/results/2026-12-17-learned-attempt-order/summary.md) saved 41,410 of 354,816 checks at full coverage and improved decisions at 1,232 checks per workspace (+1.47 pp). Proof is conditional on exactly one correct deadline and a low-cost, repeatable checker. The execution schedule and corpus pins are in `lab/bank_dates/PROTOCOL.md`; no upstream texts are shipped here.

Next: remove this strong contract. Can one naturally observed, potentially unreliable acceptance per job still teach a useful policy without access to hidden class IDs or exposure to an entire future pool? Favor a compact online update with costs, early behavior, and an independent implementation of the feedback boundary. Preserve a cheap bag-of-words and current nearest baseline. Distinguish actual receipt budget from number of distinct requests touched.

## 2026-12-17 · The frozen feature choice now matters

[Local convention task](lab/experiments/results/2026-12-17-local-deadline-conventions/summary.md). Four valid actions, no singleton shortcut. On 96 independently authored holdout texts under 32 blocks of four hypothetical local mappings, the planned layer 15 lost to lexical (10,264 vs 10,632 of 12,288). The pre-vocabulary state was a **secondary** result (11,792); treat this as a reason for a prospective test on independently sourced language, not a reason to change this verdict. [Sparse verification](lab/experiments/results/2026-12-17-sparse-deadline-feedback/summary.md): one check on every request was not clearly better than exhaustive labels on a quarter, but using rejections as partial evidence helped. A simple stop once the answer is logically determined was better than both at 96 checks.

Next: test the pre-head prediction on the public Banking77 train/test split, **with new arbitrary workspace deadlines**, not official intent classification. Counterbalancing ensures no pretrained model can know the new local assignment by itself. Inspect how semantic grouping fares against lexical and nearest-neighbor shortcuts. Separate claims about the mapping from claims about the underlying language or novelty to pretraining.

## 2026-12-17 · New independent receipt test passed; the scope is narrow

[Fresh study](lab/experiments/successes/2026-12-17-normalize-check-all-fail-residual.md), prior failure remains withdrawn. New seed, public views only, exact submission counter, randomized provider with no hidden labels. At 512 receipts in the novel regime: 10,407/12,288 correct with the residual vs 9,496 gate-only; +7.41 pp [6.52,8.33] over 32 independent streams. 1,040/1,636 jobs were rescued outside the old expert set, but another 129 successes were lost inside it. A random-receipt twin got 7,100 overall **and 820 of the 1,636 outside**. A typed table got 11,031 overall. The residual improves over an artificially limited gate but not over every simpler learner. This is compatible with learning *whether to exit* an inherited set; it does not establish learning to choose among several distinct novel outputs. Counts and both primary intervals independently replay in `tests/unit/test_normalize_check_records.py`. Proceed to the multi-option language challenge.

## 2026-12-17 · Design decision after the failed null

Next candidate [local deadline conventions](lab/experiments/refuted/2026-12-17-local-deadline-conventions.md): assign arbitrary local policies to meaningful kinds of work. Keep the same observable work and all candidate dates while changing the local preference between workspaces. Do not give the actual classifier an intent field. Four valid choices, two outside the old menu. Require zero-data policies to be uninformative by balancing the data-generating mechanism rather than by comparing to a weak default. The main new distinction is between learning what a request means and learning what this user wants done with it. Only the latter varies by workspace in this test. Controlled simulation, not permission to observe actual user activity.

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
