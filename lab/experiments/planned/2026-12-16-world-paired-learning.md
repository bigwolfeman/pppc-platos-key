# Experiment: World-paired decision learning

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC home · decision boundaries

## Question

Can practice that changes one observable constraint and holds both candidate descriptions fixed teach a reader **when to reverse** its choice, rather than just increase its preference for a generally good option?

## Hypothesis

[Structured transfer](../successes/2026-12-16-structured-versus-latent-readouts.md) improved reward but rarely solved both decisions on opposite-winner pairs; [exploratory action lookup](../../spikes/candidate-familiarity/NOTES.md) outperformed it. Paired situations supply a difference of outcome differences that cancels any constant action bias. This alone cannot determine absolute payoff gaps, so retain a mean term and separately evaluate it.

## Predictions

Main prediction: training on matched within-action changes improves the fraction of both decisions correct on held-out, verified opposite-winner pairs vs training on two independently sampled worlds at the same verification budget.

Other predictions: the effect transfers to unseen numerical action descriptions; centering both features and payoffs within each pair of worlds adds value over ordinary regression on the same actions and situations.

If supported, test on a new representation. If not, identify whether the public state suffices for the task using an exact model before more learned representations. If inconclusive, check how often the intervention actually changed the better decision and whether the attainable headroom warrants another test.

## Method

```
qualify a public executable environment with controllable constraint and a known single-action fork
separate whole families and candidate identities into translation, practice, and test roles before outcomes
construct legal paired worlds differing only in one constraint; include unchanged-winner worlds too
charge all verification including unsatisfactory attempts and retain both action outcomes; no outcome-based selection in practice
separate effects of matched sampling and within-action loss by fitting the same reader on the same outcomes
commit one prediction per world independently, before revealing grades, no paired option at read time
report both-correct on verified reversals, false reversals, profit regret overall and reference ceiling on all worlds
```

CPU and exact features first. Include unconditional action ranking, fixed routine, direct interaction calculation and supervised ceiling. No access to the other world's true action, outcome or selection stratum at inference. Before measurement specify exact task schema, action identities, split and counts, pre-outcome draw rules, equal-cost control, model, bootstrap unit, gates and stop rule. No spend launched or requested in this plan.

### Execution lock · 2026-12-16 UTC

Predictions above are unchanged. This lock fixes the schema before any measurement of the study. Full protocol, split, controls, gates and pseudocode: [lab/world_pairs/PROTOCOL.md](../../world_pairs/PROTOCOL.md). Code and fixtures are committed first; the design-selection stage and a disjoint smoke run precede the trial.

- **World change.** Starting cash only, through the unmodified Farm generator and executor (SelfImprove-Bench `569438708d3de1989ba9cbcd0667bf79d2cc5d30`, pinned). First-action forks use two crops eligible at lean cash, drawn uniformly before outcomes; every later decision follows one fixed continuation. Profit is the executor's, never a stale reference. A third world with 25 percent more cash than the ample world measures false changes.
- **Main prediction, made concrete.** Compared arms: matched centered reader vs independent-worlds centered reader, same ridge, same practice cost (four plays per slot) and the same action triples; only whether the second world is the same family differs. Measure: both decisions correct on held-out verified reversals in fresh synthetic families, 24 practice slots, 32 whole-stream units, paired interval over streams.
- **Controls.** Unconditional action ranking (cannot reverse), the continuation priors, four closed-form expert heads, the best scripted head chosen on practice, ordinary-regression versions of both samplings, privileged ceiling.
- **Realistic vs synthetic.** Synthetic numeric families are primary. Official-catalog families (real crop table, fresh seeds) and a larger farm shape are separate strata, read by readers trained on synthetic small families only.
- **Stop rule.** Failed gate: fix and rerun from the failed stage. The verdict does not depend on any other result; a null result leaves the follow-up on supervision versus context features for a separate planned file.
