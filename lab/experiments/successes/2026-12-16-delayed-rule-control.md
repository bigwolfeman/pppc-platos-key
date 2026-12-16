# Experiment: Delayed rule control

Status: success

Date proposed: 2026-12-16 UTC
Owner: PPPC home · controlled recurrence test

## Question

Can the same low-rank architecture learn to use a preceding rule when the current input is deliberately insufficient?

## Hypothesis

The [Farm comparison](../refuted/2026-12-16-recurrent-history-sidecar.md) favored a feedforward scorer but current time and resource statistics already supplied much of the needed information. When two cases have identical current options and opposite earlier instructions, the history term is essential. A trained recurrent state may preserve that bit better than a random recurrence with a fitted readout. An [article on low-rank dynamic networks](https://arxiv.org/abs/2612.21961) motivates measuring whether input or recurrent adaptation is doing the work, not treating all parameter changes as one intervention.

## Predictions

Main prediction: on new paired cases after 4–8 distractors, the trained rank-two model solves both members more often than the random-hidden output-only control, paired interval above zero across task pairs after seed averaging.

Other predictions: training recurrent factors plus output beats output-only at that delay; exchanging the earlier state between opposite instructions reduces correct single decisions for the fully trained model.

If supported, distinguish missing observations from truly temporal work before adding recurrence to the home reader. If not, use the explicit-cue control and the delay curve to distinguish a failed training procedure from a failed readout. If inconclusive, measure variability over initializations, not additional hand-selected queries.

## Method

```
generate a pair with opposite rule signs, identical follow-up rows and identical candidates in identical order
train the same numerical networks on signed option value gaps; no identifiers or rule in the current row
freeze predictions for each seed; swap or erase the prior drive before the terminal observation as a control
verify the logic of the direct rule, structural ceiling on memoryless pairs and repeatability
bootstrap complete pairs and report each seed and delay stratum
```

Synthetic positive control, not an upstream benchmark, behavioral transfer, context retention campaign, or reproduction of the Bayesian theory. Same `lab/latent_dynamics/model.py` (32 tanh units, rank 2, gain 2, 17 inputs), same optimizer (Adam 0.01, 300 full-batch steps), three matched seeds (0,1,2); one extra direct-rule MLP gets the missing sign on its current row. All arms use squared prediction error for the difference in values. Fixed NumPy PCG64 case seeds 46100 practice (512 pairs, 64 per delay 1–8), 46101 audit (768 pairs, 64 per delay 1–12), 46090/46091 disjoint small smoke (two per delay, seed 0). Each row's last 12 coordinates are independent N(0,0.25²) distractors with the same realization on both sides and both candidates; first five coordinates encode rule, candidate sign, instruction flag, distractor flag and candidate flag. Rule ±1 is visible only in the initial instruction. Each later step is distractor only, final options −1 and +1 with shared nuisance vector in counterbalanced order. Option matching the rule earns one, the other zero. Ties first. No oracle required to train other than the practice pair outcomes. Interventions affect the full model only; exchange the complete history states within each pair with candidate inputs unchanged. Since the only difference is past rule, replaying the opposite history is equivalent. Compare against an unaltered memoryless scorer trained on identical observations. It must get exactly half singles, zero complete pairs, by construction; unlearned rule lookup must get every decision. No gate on a trained model winning. Keep unrounded training curves and all decisions. CPU only, one thread, 10-minute cap, no paid resources, W&B waived. Smoke and training require finite gradients, valid learning rate and reload, not strict improvement where information is absent. Paired 10,000 percentile draws (default_rng(0)), resample task-pair IDs after averaging seed-level outcomes; positive lower endpoint supports, negative upper contrary, else inconclusive. Report 1–3 and 9–12 separately. No phase-transition or specialization claim.

## Results

[Paired results by delay and seed](../results/2026-12-16-delayed-rule-control/summary.md). With four to eight distractors the fully trained rank-two networks solved 320/320 pairs each, vs 69, 0 and 0 for the three readout-only fits. Training only recurrent factors and the readout also solved all primary pairs. Training input plus output with random frozen recurrence solved 320, 320 and 316. A feedforward model given the cue directly solved all pairs. Without it, it solved none, as required. Swapping cue histories reversed all 640 individual choices in each fully trained model.

## Verdict

supported: +92.81 percentage points [91.35, 94.27] complete pairs for the full recurrent learner versus frozen hidden weights on this synthetic temporal control. The control has one informative bit missing from the current row. The interval covers unseen pairs conditional on the three fitted networks, not uncertainty across optimizers or tasks.

## Updated hypothesis

An adaptive history path is useful when the action depends on missing earlier evidence. This does not mean it helps when the present state already summarizes the relevant information. For an actual agent, first identify paired decisions where current observations are identical but earlier instructions matter. Examine the latent trajectories rather than assuming a single mean difference locates the rule.
