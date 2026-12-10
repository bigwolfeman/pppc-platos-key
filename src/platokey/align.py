"""Closed-form maps between two activation spaces.

Algorithm writeup: lab/experiments/algorithms/2026-12-10-frame-maps.md

Pseudocode (rotation + global scale, the "Plato's Key" map):

    X: [N, d_src] source states, Y: [N, d_tgt] target states at matched positions
    mu_x, mu_y = mean(X), mean(Y)
    Xc, Yc = X - mu_x, Y - mu_y
    U, S, Vt = svd(Xc^T Yc)              # [d_src, d_tgt]
    R = U Vt                             # semi-orthogonal when widths differ
    s = ||Yc||_F / ||Xc||_F              # "spread" scale: keep the receiver's own scale
    map(x) = mu_y + s * (x - mu_x) R

Controls built here: a random semi-orthogonal R (same mu and s), and a map fitted on shuffled pairs.
All fitting runs in float64 on the device of X. The map applies in the dtype of its input.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

KINDS = ("rotation", "ridge", "random_rotation", "shuffled_rotation", "identity")


@dataclass
class LinearMap:
    """y = mu_tgt + scale * (x - mu_src) @ W. W is [d_src, d_tgt]."""

    W: torch.Tensor
    mu_src: torch.Tensor
    mu_tgt: torch.Tensor
    scale: float = 1.0
    kind: str = "rotation"
    meta: dict = field(default_factory=dict)

    @property
    def d_src(self) -> int:
        return self.W.shape[0]

    @property
    def d_tgt(self) -> int:
        return self.W.shape[1]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        W = self.W.to(device=x.device, dtype=torch.float32)
        y = (x.float() - self.mu_src.to(x.device, torch.float32)) @ W * self.scale + self.mu_tgt.to(x.device, torch.float32)
        return y.to(dt)

    def then(self, other: LinearMap) -> LinearMap:
        """Compose: first self (A->B), then other (B->C)."""
        if self.d_tgt != other.d_src:
            raise ValueError(f"cannot compose maps {self.d_src}->{self.d_tgt} and {other.d_src}->{other.d_tgt}")
        W = self.W.double() @ other.W.double() * (self.scale * other.scale)
        mu_tgt = (self.mu_tgt.double() - other.mu_src.double()) @ other.W.double() * other.scale + other.mu_tgt.double()
        return LinearMap(W.float(), self.mu_src.clone(), mu_tgt.float(), 1.0, f"{self.kind}+{other.kind}",
                         {"chain": [self.meta, other.meta]})

    def state_dict(self) -> dict:
        return {"W": self.W.cpu(), "mu_src": self.mu_src.cpu(), "mu_tgt": self.mu_tgt.cpu(),
                "scale": float(self.scale), "kind": self.kind, "meta": self.meta}

    @classmethod
    def from_state_dict(cls, d: dict) -> LinearMap:
        return cls(d["W"], d["mu_src"], d["mu_tgt"], float(d["scale"]), d["kind"], d.get("meta", {}))

    def save(self, path) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path) -> LinearMap:
        return cls.from_state_dict(torch.load(path, map_location="cpu", weights_only=False))


def _center(X: torch.Tensor, Y: torch.Tensor):
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError(f"need paired [N, d] matrices, got {tuple(X.shape)} and {tuple(Y.shape)}")
    if X.shape[0] < 2:
        raise ValueError("need at least 2 pairs")
    Xd, Yd = X.double(), Y.double()
    mx, my = Xd.mean(0), Yd.mean(0)
    return Xd - mx, Yd - my, mx, my


def _scale(Xc: torch.Tensor, Yc: torch.Tensor, R: torch.Tensor, mode: str) -> float:
    if mode == "spread":
        return float(Yc.norm() / Xc.norm().clamp_min(1e-12))
    if mode == "lstsq":  # optimal s for ||Yc - s Xc R||: tr(R^T Xc^T Yc) / ||Xc||^2
        return float((Xc @ R * Yc).sum() / (Xc.norm() ** 2).clamp_min(1e-12))
    if mode == "none":
        return 1.0
    raise ValueError(f"unknown scale mode {mode!r}; use spread, lstsq or none")


def _pca_basis(Zc: torch.Tensor, k: int) -> torch.Tensor:
    # top-k right singular vectors of the centered data, [d, k]
    _, _, Vt = torch.linalg.svd(Zc, full_matrices=False)
    return Vt[:k].T


def fit_rotation(X: torch.Tensor, Y: torch.Tensor, scale: str = "spread", pca_dims: int | None = None) -> LinearMap:
    """Orthogonal Procrustes plus one global scale. Reflections allowed. pca_dims fits inside top-k PCs of each side."""
    Xc, Yc, mx, my = _center(X, Y)
    if pca_dims:
        Px, Py = _pca_basis(Xc, pca_dims), _pca_basis(Yc, pca_dims)
        U, _, Vt = torch.linalg.svd((Xc @ Px).T @ (Yc @ Py), full_matrices=False)
        R = Px @ (U @ Vt) @ Py.T
    else:
        U, _, Vt = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
        R = U @ Vt
    s = _scale(Xc, Yc, R, scale)
    return LinearMap(R.float(), mx.float(), my.float(), s, "rotation",
                     {"scale_mode": scale, "pca_dims": pca_dims, "n_pairs": int(X.shape[0])})


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, alpha: float = 1.0, norm_match: bool = True) -> LinearMap:
    """Ridge regression map. norm_match rescales the output deviation to the mean training deviation norm of Y
    (ridge shrinks; Inter-Model Semantic Hub 2611.05401 needed this step)."""
    Xc, Yc, mx, my = _center(X, Y)
    d = Xc.shape[1]
    A = Xc.T @ Xc + alpha * torch.eye(d, dtype=Xc.dtype, device=Xc.device)
    W = torch.linalg.solve(A, Xc.T @ Yc)
    s = 1.0
    if norm_match:
        s = float(Yc.norm(dim=1).mean() / (Xc @ W).norm(dim=1).mean().clamp_min(1e-12))
    return LinearMap(W.float(), mx.float(), my.float(), s, "ridge",
                     {"alpha": alpha, "norm_match": norm_match, "n_pairs": int(X.shape[0])})


def random_rotation(X: torch.Tensor, Y: torch.Tensor, seed: int = 0, scale: str = "spread") -> LinearMap:
    """Control: same centering and scale as the fitted rotation, random semi-orthogonal R."""
    Xc, Yc, mx, my = _center(X, Y)
    g = torch.Generator(device="cpu").manual_seed(seed)
    d_s, d_t = Xc.shape[1], Yc.shape[1]
    G = torch.randn(max(d_s, d_t), min(d_s, d_t), generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(G)
    R = (Q if d_s >= d_t else Q.T).to(Xc.device)
    s = _scale(Xc, Yc, R, scale) if scale != "lstsq" else _scale(Xc, Yc, R, "spread")
    return LinearMap(R.float(), mx.float(), my.float(), s, "random_rotation", {"seed": seed})


def shuffled_rotation(X: torch.Tensor, Y: torch.Tensor, seed: int = 0, scale: str = "spread") -> LinearMap:
    """Control: rotation fitted on randomly permuted pairs."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(Y.shape[0], generator=g).to(Y.device)
    m = fit_rotation(X, Y[perm], scale=scale)
    m.kind, m.meta["seed"] = "shuffled_rotation", seed
    return m


def identity_map(d: int, device="cpu") -> LinearMap:
    z = torch.zeros(d, device=device)
    return LinearMap(torch.eye(d, device=device), z, z.clone(), 1.0, "identity")


def fit(kind: str, X: torch.Tensor, Y: torch.Tensor, **kw) -> LinearMap:
    if kind == "rotation":
        return fit_rotation(X, Y, scale=kw.get("scale", "spread"), pca_dims=kw.get("pca_dims"))
    if kind == "ridge":
        return fit_ridge(X, Y, alpha=kw.get("alpha", 1.0), norm_match=kw.get("norm_match", True))
    if kind == "random_rotation":
        return random_rotation(X, Y, seed=kw.get("seed", 0))
    if kind == "shuffled_rotation":
        return shuffled_rotation(X, Y, seed=kw.get("seed", 0))
    if kind == "identity":
        if X.shape[1] != Y.shape[1]:
            raise ValueError("identity map needs equal widths")
        return identity_map(X.shape[1], X.device)
    raise ValueError(f"unknown map kind {kind!r}; known: {KINDS}")


@torch.no_grad()
def map_quality(m: LinearMap, X: torch.Tensor, Y: torch.Tensor) -> dict:
    """Held-out fit numbers. Anchors: r2 = 1 perfect, 0 = predicting the target mean; cos = 1 perfect."""
    P = m(X.float()).double()
    Yd = Y.double()
    resid = ((P - Yd) ** 2).sum()
    tot = ((Yd - Yd.mean(0)) ** 2).sum().clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(P - Yd.mean(0), Yd - Yd.mean(0), dim=1).mean()
    return {"r2": float(1 - resid / tot), "cos_centered": float(cos), "n": int(X.shape[0])}
