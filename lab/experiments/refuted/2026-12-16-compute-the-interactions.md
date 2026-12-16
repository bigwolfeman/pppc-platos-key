# Experiment: Compute the interactions

Status: refuted

Date proposed: 2026-12-16 UTC
Owner: PPPC home · state grounding

## Question

With exact public candidate attributes, is it better to estimate the world once and compute how each action interacts with it, or estimate all interactions directly?

## Hypothesis

A task with explicit rules naturally separates facts from consequences. A frozen feature map may read simple shared variables more accurately than it reads a nonlinear consequence such as the number of affordable harvest cycles. But rounding a noisy state near a boundary could magnify errors. A same-menu observation should describe just one situation.

## Predictions

Main prediction: reconstructing the common state and recomputing interactions improves mean executed relative score over the learned interaction coordinates with the same exact candidate descriptors, paired stream interval above zero.

Other predictions: common-state computation improves over using the exact action descriptors alone; it also beats independent state reconstruction per option.

If supported, test with a less constrained text interface and held-out rules. If not, measure which estimated field changes the most decisions before adding structure. If inconclusive, use the field and action errors to design a different decision with more leverage. Do not adjust rounding on this sample.

## Method

```
reuse prior map fitted on public quantities, no old rewards, no tuning or new model calls
for each current menu take exact seed cost, growing time and gross from the public action descriptions
estimate free plots, remaining time, cash and pending gross from the four shared latent coordinates
project into the legal region and compute cross terms by the public formulas; compare with direct estimates
fit same paired gap reader from identical practice outcomes; seal predictions before the shared examiner runs
replay baseline readers exactly and compare profits on the actual evaluated schedules
```

[Rules and budget](../../state_math/PROTOCOL.md). Locked after activation launch, before any trial feature inspection or trial reward. A secondary experiment on the same cohort, not independent replication. This is an explicit tools-plus-learned-state approach, not free-form reasoning.

## Results

[Tables and diagnostics](../results/2026-12-16-compute-the-interactions/summary.md). The shared-state calculation reached the reference on 48/512, direct learned interactions 47/512, per-option calculation 47/512 and the no-model legal floor 46/512. Only 52 payoffs differed versus direct inferred context. Common reconstruction never got free plots exactly right.

## Verdict

can't tell — shared minus direct −0.00095 [95% paired stream interval −0.00861, +0.00657]; 20 better, 32 worse, 460 tied. Neither the action-only nor individual reconstruction comparison excluded zero.

## Updated hypothesis

When action attributes dominate, reconstructing the resources does not test much beyond a good action prior. A useful next suite should force opposite decisions for the same alternatives and test whether current inference predicts the payoff difference in each. No evidence so far that known rules repair missing quantities on their own.
