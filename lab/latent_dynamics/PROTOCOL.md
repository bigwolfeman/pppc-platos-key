# Recurrent history sidecar protocol

[Precommitment](../experiments/refuted/2026-12-16-recurrent-history-sidecar.md). CPU only, single thread, no W&B (waived), Hydra config `configs/latent_dynamics.yaml`.

Frozen prior: the head-1 return-rate routine picks the anchor at the middle fork (`lab.farm_voice.actor.build(v, False)`). The sidecar scores the options at that fork from public fields only. It sees the 17 engine features of the candidate row and the chosen-action rows of earlier head-1 decisions (`lab.farm_search.engine.rollout(v, 1)`, indices below `f['ix']`). It sees no later outcome and no oracle.

Files: `model.py` (network, arms, bootstrap), `run.py` (prepare, practice labels, train, sealed choose, grade), `split.json` (disjoint schedule from the parent, blocks 9600000 d3 practice, 9700000 d3 held out, 9800000 d5 held out, chronological unique sampling by `lab/active_voice/split.py` in the parent checkout, excluding earlier catalog sets).

Run (clean tree, from the repository root):

```
export PYTHONPATH=$PWD:$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m lab.latent_dynamics.run mode=smoke root=/abs/new/dir
python -m lab.latent_dynamics.run mode=trial root=/abs/new/dir
```

Outputs under `<root>/<mode>/`: `decisions.json.gz` (sealed picks and predicted gaps, written before any held-out option is executed), `result.json.gz` (all breakdowns, no raw text), `receipt.json` (git, pin, seal, timings, file hashes).

Hyperparameters, fixed before any measurement: 32 units, rank 2, tanh, recurrent gain 2, Adam lr 0.01, 300 full-batch steps, MSE on the predicted gap, model seeds 0 to 2, rival draw `SeedSequence([0, farm_index])`, bootstrap 10,000 draws seed 0.
