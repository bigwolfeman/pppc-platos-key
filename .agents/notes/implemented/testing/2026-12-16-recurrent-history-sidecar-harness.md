# Agent Note: Recurrent history sidecar harness

Status: implemented

## Problem

The paper shared by the owner (arXiv 2612.21961) contrasts trained and random hidden connectivity in low-rank recurrent networks. We needed one CPU test of that contrast on the Farm middle-fork choice, with active controls that separate a better nonlinear map from a benefit of history.

## Decision

`lab/latent_dynamics` holds a tiny rank-2 tanh recurrent scorer (`model.py`) and a sealed run (`run.py`): executed-profit labels for one random rival against the frozen head-1 anchor on 512 d3 farms, five trainable-subset arms times three seeds on the same stream, picks sealed by digest before any held-out option runs, and paired task bootstrap grading. History is the chosen-action rows of earlier head-1 decisions only. Config: `configs/latent_dynamics.yaml`; schedule: `lab/latent_dynamics/split.json`; protocol: `lab/latent_dynamics/PROTOCOL.md`; unit tests: `tests/unit/test_dynamics_model.py`. The result is filed in [the refuted experiment](../../../../lab/experiments/refuted/2026-12-16-recurrent-history-sidecar.md). The harness is a research tool, not promoted to `src/`.

## Alternatives considered

- Linear reader on features (as in `lab/committee`): kept only as the reference the sidecar must beat, not run here.
- Reset-only history test: not enough alone, because a trained network can depend on history without needing it. The retrained memoryless MLP is the second control.
- Bayesian or mean-field theory of the weight posterior: out of scope, training is finite-sample gradient descent.

## Consequences

Every arm shares init per seed and the same training stream, so arm differences come from what is trainable. The output bias cancels in a paired gap and gets no gradient. Bootstrap resamples tasks, not seeds. Per-farm profits are not stored in the portable file.
