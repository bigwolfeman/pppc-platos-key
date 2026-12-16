# Experiment: Recurrent history sidecar

Status: refuted

Date proposed: 2026-12-16
Date run: 2026-12-16
Algorithm: none — finite gradient training of a tiny rank-2 recurrent network ([protocol](../../latent_dynamics/PROTOCOL.md))
Owner: PPPC home · independent CPU trial
Artifacts: [results/2026-12-16-recurrent-history-sidecar](../results/2026-12-16-recurrent-history-sidecar/)

## Question

Does a rank-2 recurrent network that learns its own hidden connectivity score the middle Farm intervention better than the same network with random frozen hidden weights and only a trained readout, and is any gain due to the *history* of earlier planting decisions or only to a better nonlinear mapping of the current row?

The idea is taken from the paper shared by the owner "How learning shapes connectivity in low-rank recurrent neural networks" (arXiv 2612.21961): rank-R connectivity J = m nᵀ / N, trainable inputs u, factors m, n and readout v, compared against the random prior. This run is not a reproduction. It is finite-sample gradient training, not Bayesian equilibrium, and it makes no phase-transition claim.

## Hypothesis

Training the input weights and the recurrent factors lets a rank-2 tanh network of 32 units use the head-1 planting history to predict profit gaps better than a readout on random frozen hidden units, because the learned hidden features move toward the task's gap-relevant directions.

## Predictions

Main prediction (only this one answers the Question):

- On the 256 new d5 held-out farms, the trained rank-2 network with trained hidden weights (input, recurrent factors, readout) has a higher mean executed relative score (profit of chosen option minus profit of the frozen anchor, /1000) than the identical-initialization network with frozen random hidden weights and a trained readout only. The paired task bootstrap interval of the seed-averaged difference excludes 0.

Other predictions:

- History is not what helps: resetting the trained network's history to zero at test time changes the mean d5 score by less than the spread between the three seeds, and the memoryless MLP with the same trainable input and readout scores within the seed spread of the trained recurrent network. If this holds, any main-prediction gain is an improved nonlinear mapping, not a benefit of history.
- Training moves the input weights (relative Frobenius change) more than the recurrent factors in the full network.

If supported, we do: read the other arms to say whether the gain is mapping or history. Only if reset and MLP controls both lose do we claim a history benefit, and then plan a larger stream.
If not supported, we do: stop extending the recurrent sidecar on this fork and treat the frozen prior plus a linear reader (lab/committee) as the comparison.

Gates (the run is broken if one fails; gates are not predictions):

- Pinned catalog digests match `split.json`; every anchor body equals the head-1 plan and profit; every execution through `lab.farm_search.cohort.execute` equals predicted profit.
- Test decisions are written and hashed before any held-out option is executed.
- Training loss at the end is below the loss at initialization for every arm with trainable parameters.

## Method

Pseudocode:

```
for farm in practice (512 d3):  fork f = middle fork, anchor = argmax prior, rival = random non-anchor option
    label y = (executed profit(rival) - executed profit(anchor)) / 1000
    history = [chosen-action features of head-1 decisions 0..ix-1]      # earlier decisions only
    row(j)  = features of option j at ix                                # candidate last, no later outcome
h_t = tanh(W_in x_t + b + g m (nᵀ h_{t-1}) / N),  h_0 = 0,  s = w·h_T + c      # N=32, rank 2, g=2
pred gap = s(rival) - s(anchor),  loss = mean (pred - y)^2, Adam lr 0.01, 300 full-batch steps
arms (3 seeds 0,1,2 share init and the same practice stream):
  trained hidden    : W_in, b, m, n, w, c trainable            (main)
  random hidden     : w, c trainable only; W_in, m, n frozen    (main control)
  recurrent+readout : m, n, w, c trainable; input frozen
  input+readout     : W_in, b, w, c trainable; recurrent frozen
  memoryless MLP    : tanh(W_in x_ix + b), W_in, b, w, c trainable, current row only
  eval-only reset   : trained arms evaluated with h before the candidate row set to 0
choose on held-out farms (public fields only): j* = argmax_j s_j if s_j* > s_anchor else anchor
seal decisions (sha256) -> then execute every option -> relative score = (profit(j*) - profit(anchor))/1000
```

Data: disjoint schedule `lab/latent_dynamics/split.json`, supplied by the parent session, seeds in blocks 9600000 (d3 practice), 9700000 (d3 held out), 9800000 (d5 held out), allocated chronologically by `lab/active_voice/split.py` in the parent checkout, excluding earlier catalog sets. Smoke: 16 practice d3, 4 d3 and 4 d5 held out. Trial: 512 practice d3, 128 d3 and 256 d5 held out, all new tasks, no task appears in two roles. Farms with one option at the fork are dropped from practice (decided on public fields before outcomes) and counted; at test they keep the anchor.

Metrics: mean relative score per task averaged over the 3 seeds, per difficulty; paired task bootstrap (10,000 draws, seed 0, percentile 95%) for all contrasts; per-seed values and range; fraction of farms where the chosen option differs from the anchor; Pearson correlation of predicted and realized gaps over all non-anchor held-out options; first and last training loss; drift: relative Frobenius change of W_in and of m nᵀ from initialization, mean relative change of held-out hidden activations, mean share of the recurrent drive in the pre-activation, mean absolute score change under history reset. Floors and ceilings: anchor (0), random rival, best option in the menu. Runtime per stage. CPU, single thread, no GPU, no W&B (waived), Hydra config `configs/latent_dynamics.yaml`.

Stop conditions: one trial run. No hyperparameter changes after the first trial measurement. A smoke run on `smoke` data checks gates only.

## Results

Precommit commit `06a5a3d`; trial ran on that exact commit (clean tree), smoke gates passed first. Trial: 512 d3 practice farms (0 dropped, 1024 verified plays), 128 d3 and 256 d5 held out (3604 graded plays, all anchor and option bodies verified through `cohort.execute`). Decisions were sealed (digest in receipt) before any held-out option was executed. CPU single thread: train 23.9 s, whole run 36.6 s wall. Loss fell in every arm (e.g. seed 0 trained hidden 0.197 to 0.0018, readout-only 0.197 to 0.0056).

Mean executed relative score (chosen minus anchor profit, /1000), mean over 3 seeds, [seed range]; floors: anchor 0, random rival 0.037 (d3) and 0.189 (d5), best in menu 0.259 and 0.764.

| Arm | d3 (128 farms) | d5 (256 farms) | d5 gap-corr |
|---|---|---|---|
| Trained hidden rank 2 (main) | 0.249 [0.247, 0.251] | 0.575 [0.522, 0.603] | 0.81 |
| Same, history reset at test | 0.214 [0.184, 0.235] | 0.545 [0.513, 0.609] | 0.80 |
| Random frozen hidden, readout only (control) | 0.238 [0.234, 0.245] | 0.622 [0.543, 0.722] | 0.82 |
| Recurrent factors + readout (input frozen) | 0.240 [0.233, 0.251] | 0.636 [0.600, 0.665] | 0.82 |
| Input + readout (recurrent frozen) | 0.249 [0.246, 0.251] | 0.606 [0.524, 0.659] | 0.83 |
| Memoryless MLP, current row only | 0.252 [0.250, 0.255] | 0.680 [0.649, 0.736] | 0.92 |

Paired task bootstrap (10,000 draws, mean of seed-averaged per-task difference, 95% interval; per-seed in the result file):

| Contrast | d3 | d5 |
|---|---|---|
| Trained hidden minus random hidden (main on d5) | +0.011 [0.002, 0.021] | **-0.047 [-0.056, -0.037]**, per seed -0.001, -0.020, -0.119 |
| Trained hidden minus its own reset | +0.035 [0.025, 0.046] | +0.030 [0.004, 0.057], per seed +0.088, +0.008, -0.006 |
| Trained hidden minus memoryless MLP | -0.003 [-0.005, -0.001] | -0.105 [-0.119, -0.090] |
| MLP minus random hidden (mapping gain) | +0.014 [0.005, 0.023] | +0.058 [0.043, 0.073] |
| Input+readout minus random hidden | +0.011 | -0.016 |

Drift of the trained network from its initialization (mean of 3 seeds, 64 d5 forks): relative change of input weights 0.56, of recurrent product m nᵀ 0.36, of readout 0.56; hidden activations moved 0.66 of their initial norm; the recurrent drive is 0.40 of the pre-activation norm; resetting history shifts a score by 0.22 (score sd across options 0.17). The memoryless MLP moved its input weights 0.68 and activations 0.72.

Reading: on d3 (the training difficulty) all trained arms beat the readout-only control by a small amount and the MLP is slightly better than the recurrent network, so the gain there is nonlinear mapping, not history. Resetting history hurts the trained recurrent network (it learned to use the recurrent drive, which is a large part of its pre-activation), but a network trained without history does as well or better, so history is not needed. On d5, which was never trained on, trained hidden weights are worse than random frozen hidden weights, with large seed spread, and the memoryless MLP is best.

## Verdict

Not supported. On 256 d5 held-out farms the trained-hidden rank-2 network scores 0.047 lower than the random-hidden readout-only control (paired interval -0.056 to -0.037), opposite to the prediction. Secondary observations: the history-is-not-helping prediction holds against the reset (+0.030, inside the trained arm's seed range of 0.08) but fails against the MLP, which is outside the seed range and better by 0.105; input weights moved more than the recurrent factors (0.56 against 0.36), as predicted.

## Updated hypothesis

Internal learning in this sidecar buys a better nonlinear map of the current row (visible on d3) but not a measured benefit of history, and it does not transfer to d5. Next, if pursued: train on mixed d3 and d5 farms and check the reset control again; the memoryless MLP is the comparison to beat. Limitations: one fork per farm, one hyperparameter setting, bootstrap resamples tasks only and not model seeds (3 seeds, wide on d5), per-farm profits were not saved to the portable file (only sealed picks and predicted gaps plus aggregate breakdowns); executions are deterministic, so they can be regraded from `decisions.json.gz`.

## Related

- [Close calls versus committees](2026-12-16-close-calls-versus-committees.md), `lab/committee`, `lab/farm_voice/actor.py`
- [Schutzeichel et al., arXiv:2612.21961](https://arxiv.org/abs/2612.21961)
