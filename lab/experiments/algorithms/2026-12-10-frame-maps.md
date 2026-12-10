# Algorithm: Frame maps between models

Status: written 2026-12-10. Code: [src/platokey/align.py](../../../src/platokey/align.py), [src/platokey/positions.py](../../../src/platokey/positions.py), [src/platokey/extract.py](../../../src/platokey/extract.py), [src/platokey/hooks.py](../../../src/platokey/hooks.py).

## Problem

Move a state from model A (layer la) into model B (layer lb) so that B treats it as its own state for the same text.

## Sketch

```
# 1. paired anchors: both models read the same anchor texts (web + code + agent trajectories)
for text in anchors:
    ea, eb = encode(A, text), encode(B, text)
    P = {(i, j) : token i of A and token j of B END at the same character}   # both have read the same prefix
    X += state_A(la)[P.i];  Y += state_B(lb)[P.j]                           # keep <= per_doc random pairs, skip the first 8

# 2. rotation + global scale (Plato's Key / TransLatent map)
mu_x, mu_y = mean(X), mean(Y)
U, S, Vt = svd((X - mu_x)^T (Y - mu_y))
R = U Vt                                  # semi-orthogonal when widths differ
s = ||Y - mu_y||_F / ||X - mu_x||_F       # "spread": outputs keep the receiver's total spread
map(x) = mu_y + s (x - mu_x) R

# 3. alternatives and controls
ridge:            W = (Xc^T Xc + alpha I)^-1 Xc^T Yc, then rescale outputs to the receiver's mean deviation norm
random_rotation:  same mu and s, R from QR of a Gaussian           (floor)
shuffled:         rotation fitted on permuted pairs                (floor)
pca_dims k:       rotation inside the top-k PCs of each side
chain A->C->B:    map_CB(map_AC(x)), composed in closed form

# 4. writing: hooks.patch(model, layer, fn) replaces state(layer) during the prefill only
```

State convention: `state(l)` is the output of decoder layer `l` (0-based), the residual stream after `l+1` blocks. `state(-1)` is the input embedding.

## Notes

- Across different widths the true relation is closer to a projection. Procrustes then returns the polar factor of `C R` (C = source covariance), which equals R only for isotropic C. Ridge can win when widths differ (27B 5120 -> 9B 4096). The unit test documents this.
- "spread" scale is not least squares under a projection. It keeps the receiver's spread, which is what Plato's Key reports matters ("a least-squares scale never helps").
- Fitting runs in float64; maps apply in the input dtype.
- A rotation cannot change cosine neighbors inside one model (principle for consensus keys).

## Related

- [docs/reference/literature.md](../../../docs/reference/literature.md)
- [Frame transfer on hybrid host](../planned/2026-12-10-frame-transfer-hybrid-host.md)
