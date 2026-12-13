# Experiment: Within task memory value

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · mechanistic test only, not funded

## Question

When two histories belong to the same task and actor, does a post-answer activation help select a history whose resulting note improves later decisions beyond a strong observable-only selector?

## Hypothesis

A post-answer state may contain an evaluation of a particular attempt that is not apparent from the answer likelihood. If this is useful for continual learning, a selector that sees the state should pick better teaching experiences, not just predict a difficult task or a self-critical response.

## Predictions

Main prediction: with one memory slot and the same frozen note writer and reader, the activation-augmented selector obtains greater paired future gain over a matched placebo than the observable-only selector, with an interval above zero over task families.

Other prediction: a post-answer probe improves same-task discrimination of correct vs incorrect attempts over the strongest development-selected observable baseline.

If supported, require independent chronological transfer and a bounded-note comparison before using the selector. If contradicted, use the cheaper observable baseline. If inconclusive, check variance in candidate memory value and size a fresh test before scaling. A detector victory alone cannot authorize writing a memory.

## Method

```
qualify a separately generated environment with an independent checker and genuinely distinct follow-up decisions
split entire task families and their templates before sampling attempts; freeze development choices
sample multiple trajectories per exact starting task, actor and starting memory on the offline instrument only
capture the original tokens plus last-prompt, last-answer and post-answer newline states before verification
log verbal confidence, likelihood, length, format, visible outcomes and self-verification separately
on training tasks estimate each candidate's future value by executing paired rollouts with its note and a placebo
fit selectors on training families only; choose layers and observable baseline on development families only
on test tasks freeze one selection before revealing independent future requests or scores
execute the same future instances with each selected note, a matched placebo, no note and a bounded note
count rescues and harms and charge writer, verifier, storage, search and inference costs
bootstrap mean paired value differences over task families; never use follow-up labels in selection
```

For a history h, value is the mean future reward with the writer's note minus the mean with a matched placebo from the same starting state. Pair the future inputs and environmental noise. The randomized placebo must not supply an incorrect procedure; include no-note to distinguish damage from benefit. Include random history selection and a writer/search with the same budget but no failure trace. Preserve every original task in utility evaluation including all-success and all-failure tasks. Report tied note utilities. Use mixed tasks only for conditional error AUROC; report both macro and positive-negative-pair weighting. A deterministic prompt-only state is constant before the first sampled token and cannot rank those different completions.

The [exploratory order audit](../../spikes/within-request/NOTES.md) motivates this test; its permutations are not repeated attempts. [Run-level confounding](https://arxiv.org/abs/2610.05572), [post-answer verification](https://arxiv.org/abs/2604.22271), [ReplayRCA](https://arxiv.org/abs/2610.41025) and [the cost of self-improvement](https://arxiv.org/abs/2611.13524) inform controls. The newline measurement on a sampled trajectory is an adaptation, not a replication of the greedy verification study. Check actual token boundaries and use an explicit verification replay only after committing the original answer.

Before collecting any data, lock the environment, cohort and attempt counts, sampling parameters, prompt and state extraction, choice of placebo, information timing, evaluator controls, cost bound, power analysis and stopping rules. Do not run repeated attempts or expose counterfactual rewards inside the official [ServeLearnBench protocol](https://github.com/Infini-AI-Lab/ServeLearnBench/blob/57aa919b5ae71d60c38a7ed559262447406f1e8b/docs/protocol.md). That separate benchmark permits one attempt and serving feedback only.
