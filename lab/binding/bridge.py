"""Second study of PROTOCOL.md: a width-32 bilinear bridge, tensors only (FP32, no models).

Pseudocode (one stream = one independent two-project family; no tensor op mixes streams except through the
shared projections C, E and the shared mean mu):

    initialize(support):  g = CPU generator seed 0
                          C = randn(32, D, g) / sqrt(D);  E = randn(32, D, g) / sqrt(D)   (C drawn first)
                          mu = mean of support project features c            -> {"C", "E", "mu"}
    read(f, p, M):        r = unit(E e)^T M unit(C (c - mu))                 per project, shape [F, N, 2]
    adapt(f, p, diff):    M = 0 ; 8 times: M -= 16 * d loss(m + read(f, p, M), y, diff) / dM
    warm(support, query): 40 AdamW steps on C, E (lr 3e-4, wd 0.01, clip 1) of the mean of the two query
                          binary cross entropies of m + read(query, p, adapt(support, p, diff)) for
                          diff in (False, True); the optimizer, checkpoint and M never reach inference.

Labels: y = 1 means East. Practice order is canonical, N = 6 items per stream (four conflict, two agree);
a conflict item has opposite project labels, an agreement item equal labels, read from y.
Related design text: lab/binding/PROTOCOL.md, "Second study".
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

WIDTH = 32
FAST_STEPS = 8
FAST_LR = 16.0
SEED = 0
PRACTICE_ITEMS = 6
PRACTICE_CONFLICTS = 4
OUTER_LR = 3e-4
OUTER_BETAS = (0.9, 0.999)
OUTER_WEIGHT_DECAY = 0.01
OUTER_CLIP = 1.0
CHECKPOINT_VERSION = 1


def _check_float(name: str, t: torch.Tensor, shape: tuple[int, ...] | None = None) -> None:
    if not isinstance(t, torch.Tensor) or t.dtype != torch.float32:
        raise TypeError(f"{name} must be a float32 tensor, got {getattr(t, 'dtype', type(t))}")
    if shape is not None and tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} is not finite")


def _check_labels(name: str, y: torch.Tensor, shape: tuple[int, ...]) -> None:
    if not isinstance(y, torch.Tensor) or y.dtype != torch.long:
        raise TypeError(f"{name} must be a long tensor")
    if tuple(y.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(y.shape)}")
    if bool(((y != 0) & (y != 1)).any()):
        raise ValueError(f"{name} must hold only 0 (North) and 1 (East)")


def _loss(m: torch.Tensor, y: torch.Tensor, diff: bool) -> torch.Tensor:
    """Protocol loss without dtype checks (tests run it in float64). Returns [F]."""
    target = y.to(m.dtype)
    ordinary = F.binary_cross_entropy_with_logits(m, target, reduction="none").mean(-1)  # [F, N]
    if not diff:
        return ordinary.mean(-1)
    agree = y[..., 0] == y[..., 1]
    s = 2.0 * target[..., 0] - 1.0  # +1 when the first project requires East
    contrast = torch.logaddexp(torch.zeros_like(m[..., 0]), -s * (m[..., 0] - m[..., 1]))  # softplus
    return torch.where(agree, ordinary, contrast).mean(-1)


def loss(m: torch.Tensor, y: torch.Tensor, diff: bool) -> torch.Tensor:
    """Practice loss per stream, shape [F]. m float32 [F, 6, 2] (East minus North margin), y long [F, 6, 2].

    diff False: mean of the two binary cross entropies per item. diff True: the same on agreement items, and
    softplus(-s (mA - mB)) on conflict items, s = +1 if project A requires East. Mean over the six items."""
    if not isinstance(diff, bool):
        raise TypeError("diff must be a bool")
    _check_float("m", m)
    if m.ndim != 3 or m.shape[1:] != (PRACTICE_ITEMS, 2):
        raise ValueError(f"m must have shape [F, {PRACTICE_ITEMS}, 2], got {tuple(m.shape)}")
    _check_labels("y", y, tuple(m.shape))
    if y.device != m.device:
        raise ValueError("m and y must share a device")
    conflicts = (y[..., 0] != y[..., 1]).sum(-1)
    if not bool((conflicts == PRACTICE_CONFLICTS).all()):
        raise ValueError(
            f"each stream needs {PRACTICE_CONFLICTS} conflict and {PRACTICE_ITEMS - PRACTICE_CONFLICTS} agree items"
        )
    return _loss(m, y, diff)


def swap_conflict_labels(y: torch.Tensor) -> torch.Tensor:
    """Association placebo: exchange the two project labels on conflict items; agreement items unchanged."""
    return torch.where((y[..., 0] != y[..., 1]).unsqueeze(-1), y.flip(-1), y)


def _check_params(params: dict[str, torch.Tensor], d: int | None = None, dtype_check: bool = True) -> int:
    if set(params) != {"C", "E", "mu"}:
        raise KeyError(f"params need exactly C, E, mu; got {sorted(params)}")
    d = params["mu"].shape[-1] if d is None else d
    if dtype_check:
        _check_float("C", params["C"], (WIDTH, d))
        _check_float("E", params["E"], (WIDTH, d))
        _check_float("mu", params["mu"], (d,))
    return d


def _check_features(f: dict[str, torch.Tensor], d: int, need_y: bool, dtype_check: bool = True) -> tuple[int, int]:
    if "c" not in f or "e" not in f or "m" not in f or (need_y and "y" not in f):
        raise KeyError("features need c, e, m" + (", y" if need_y else ""))
    n_streams, n_items = f["c"].shape[:2]
    if dtype_check:
        _check_float("c", f["c"], (n_streams, n_items, 2, d))
        _check_float("e", f["e"], (n_streams, n_items, 2, d))
        _check_float("m", f["m"], (n_streams, n_items, 2))
    if need_y:
        _check_labels("y", f["y"], (n_streams, n_items, 2))
    devices = {t.device for t in f.values()}
    if len(devices) != 1:
        raise ValueError("feature tensors must share a device")
    return n_streams, n_items


def initialize(support: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fresh cold interface: seed-0 CPU Gaussian C then E divided by sqrt(D); mu from support project features."""
    c = support["c"]
    _check_float("c", c)
    if c.ndim != 4 or c.shape[2] != 2:
        raise ValueError("support c must have shape [F, N, 2, D]")
    d = c.shape[-1]
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    cmat = torch.randn(WIDTH, d, generator=gen, dtype=torch.float32) / math.sqrt(d)
    emat = torch.randn(WIDTH, d, generator=gen, dtype=torch.float32) / math.sqrt(d)
    return {"C": cmat.to(c.device), "E": emat.to(c.device), "mu": c.mean(dim=(0, 1, 2))}


def _read(f: dict[str, torch.Tensor], p: dict[str, torch.Tensor], M: torch.Tensor) -> torch.Tensor:
    pc = F.normalize((f["c"] - p["mu"]) @ p["C"].T, dim=-1)  # [F, N, 2, 32]
    pe = F.normalize(f["e"] @ p["E"].T, dim=-1)
    return torch.einsum("fnpi,fij,fnpj->fnp", pe, M, pc)


def read(features: dict[str, torch.Tensor], params: dict[str, torch.Tensor], M: torch.Tensor) -> torch.Tensor:
    """Increment r [F, N, 2] = unit(E e)^T M unit(C (c - mu)). No labels needed; differentiable; M = 0 gives 0."""
    d = _check_params(params)
    n_streams, _ = _check_features(features, d, need_y=False)
    _check_float("M", M, (n_streams, WIDTH, WIDTH))
    if M.device != features["c"].device or params["C"].device != M.device:
        raise ValueError("features, params and M must share a device")
    return _read(features, params, M)


def _adapt(f: dict[str, torch.Tensor], p: dict[str, torch.Tensor], diff: bool, create_graph: bool) -> torch.Tensor:
    n_streams = f["c"].shape[0]
    with torch.enable_grad():
        if not create_graph:  # no history may reach the returned M, even if inputs require grad
            f = {k: v.detach() for k, v in f.items()}
            p = {k: v.detach() for k, v in p.items()}
        M = torch.zeros(n_streams, WIDTH, WIDTH, dtype=f["c"].dtype, device=f["c"].device, requires_grad=True)
        for _ in range(FAST_STEPS):
            total = _loss(f["m"] + _read(f, p, M), f["y"], diff).sum()  # streams are independent
            (g,) = torch.autograd.grad(total, M, create_graph=create_graph)
            M = M - FAST_LR * g
            if not create_graph:
                M = M.detach().requires_grad_(True)
    return M if create_graph else M.detach()


def adapt(
    features: dict[str, torch.Tensor], params: dict[str, torch.Tensor], diff: bool, *, create_graph: bool = False
) -> torch.Tensor:
    """M [F, 32, 32] from zero by exactly eight SGD steps (lr 16) on the shared loss of m + r.

    create_graph=True keeps the path to params for meta-gradients; False returns a leaf with no history."""
    if not isinstance(diff, bool):
        raise TypeError("diff must be a bool")
    d = _check_params(params)
    _, n_items = _check_features(features, d, need_y=True)
    if n_items != PRACTICE_ITEMS:
        raise ValueError(f"practice features need N={PRACTICE_ITEMS} items")
    if params["C"].device != features["c"].device:
        raise ValueError("features and params must share a device")
    loss(features["m"], features["y"], diff)
    return _adapt(features, params, diff, create_graph)


def _query_loss(q: dict[str, torch.Tensor], p: dict[str, torch.Tensor], M: torch.Tensor) -> torch.Tensor:
    logits = q["m"] + _read(q, p, M)
    bce = F.binary_cross_entropy_with_logits(logits, q["y"].float(), reduction="none")
    return bce.mean(dim=(1, 2)).mean()  # per stream mean over all its decisions, then equal over streams


def _objective(
    support: dict[str, torch.Tensor], query: dict[str, torch.Tensor], p: dict[str, torch.Tensor], create_graph: bool
) -> torch.Tensor:
    """Mean of the ordinary and contrastive query losses, each through fresh eight-step adaptation."""
    parts = [_query_loss(query, p, _adapt(support, p, diff, create_graph)) for diff in (False, True)]
    return 0.5 * (parts[0] + parts[1])


def _outer_step(support, query, p: dict[str, torch.Tensor], opt: torch.optim.AdamW) -> float:
    obj = _objective(support, query, p, create_graph=True)
    opt.zero_grad(set_to_none=True)
    obj.backward()
    torch.nn.utils.clip_grad_norm_([p["C"], p["E"]], OUTER_CLIP, error_if_nonfinite=True)
    value = float(obj.detach())
    opt.step()
    return value


def _tensor_leaves(obj, out: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
    out = [] if out is None else out
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _tensor_leaves(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _tensor_leaves(v, out)
    return out


def _new_optimizer(params: list[torch.Tensor]) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=OUTER_LR, betas=OUTER_BETAS, weight_decay=OUTER_WEIGHT_DECAY, foreach=False)


def _save(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _snapshot(
    p: dict[str, torch.Tensor], cold: dict[str, torch.Tensor], opt, step: int, steps: int, curve: list[float]
) -> dict:
    def cpu(t: torch.Tensor) -> torch.Tensor:
        return t.detach().cpu().clone()

    return {
        "version": CHECKPOINT_VERSION,
        "step": step,
        "steps": steps,
        "curve": list(curve),
        "cold": {k: cpu(v) for k, v in cold.items()},
        "warm": {k: cpu(v) for k, v in p.items()},
        "optimizer": opt.state_dict(),
    }


def _load(path: Path, steps: int, cold: dict[str, torch.Tensor], device: torch.device) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("version") != CHECKPOINT_VERSION or ck.get("steps") != steps:
        raise ValueError("checkpoint version or step budget does not match")
    step = ck["step"]
    if not isinstance(step, int) or not 0 <= step <= steps or len(ck["curve"]) != step:
        raise ValueError("checkpoint step and loss curve disagree")
    for t in _tensor_leaves(ck):
        if t.is_floating_point() and not bool(torch.isfinite(t).all()):
            raise ValueError("checkpoint holds non-finite values")
    if not all(math.isfinite(v) for v in ck["curve"]):
        raise ValueError("checkpoint loss curve is not finite")
    for k, v in cold.items():  # the cold interface is a pure function of the support data: never re-initialized
        if ck["cold"][k].dtype != torch.float32 or not torch.equal(ck["cold"][k], v.cpu()):
            raise ValueError(f"checkpoint cold {k} does not match initialize(support)")
    if ck["warm"]["mu"].tolist() != ck["cold"]["mu"].tolist():
        raise ValueError("checkpoint mu changed during warming")
    ck["device"] = device
    return ck


def _restore(ck: dict) -> tuple[dict[str, torch.Tensor], torch.optim.AdamW]:
    dev = ck["device"]
    p = {k: v.to(dev) for k, v in ck["warm"].items()}
    p["C"].requires_grad_(True)
    p["E"].requires_grad_(True)
    opt = _new_optimizer([p["C"], p["E"]])
    opt.load_state_dict(ck["optimizer"])
    return p, opt


def warm(
    support: dict[str, torch.Tensor],
    query: dict[str, torch.Tensor],
    path: Path,
    steps: int = 40,
    *,
    resume: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[float]]:
    """Outer loop on warm-up streams: returns (cold_params, warm_params, loss_curve).

    loss_curve has steps + 1 floats: the meta objective before each step, then at the final parameters.
    At step steps // 2 the full state (parameters, AdamW state, step, curve) is written to path as a
    weights-only torch checkpoint, validated, reloaded, and training continues from the reloaded state.
    resume=True instead starts from an existing checkpoint at path (which must come from the same support)."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive int")
    path = Path(path)
    cold = initialize(support)
    d = _check_params(cold)
    n_streams, n_items = _check_features(support, d, need_y=True)
    if n_items != PRACTICE_ITEMS:
        raise ValueError(f"support needs N={PRACTICE_ITEMS} items")
    loss(support["m"], support["y"], False)  # validates labels and the 4/2 split
    qs, _ = _check_features(query, d, need_y=True)
    if qs != n_streams or query["c"].device != support["c"].device:
        raise ValueError("support and query must hold the same streams on one device")
    device = support["c"].device
    mid = steps // 2

    if resume:
        ck = _load(path, steps, cold, device)
    else:
        p = {k: v.clone() for k, v in cold.items()}
        p["C"].requires_grad_(True)
        p["E"].requires_grad_(True)
        opt = _new_optimizer([p["C"], p["E"]])
        curve: list[float] = []
        while len(curve) < mid:
            curve.append(_outer_step(support, query, p, opt))
        _save(path, _snapshot(p, cold, opt, len(curve), steps, curve))
        ck = _load(path, steps, cold, device)
        for k in ("C", "E"):  # the round trip must be exact
            if not torch.equal(ck["warm"][k], p[k].detach().cpu()):
                raise RuntimeError(f"checkpoint round trip altered {k}")
    p, opt = _restore(ck)
    curve = list(ck["curve"])
    while len(curve) < steps:
        curve.append(_outer_step(support, query, p, opt))
    final = float(_objective(support, query, {k: v.detach() for k, v in p.items()}, create_graph=False))
    curve.append(final)
    if not all(math.isfinite(v) for v in curve):
        raise RuntimeError("non-finite loss in warm-up")
    warm_params = {k: v.detach().clone() for k, v in p.items()}
    for k, v in warm_params.items():
        _check_float(k, v)
    return {k: v.detach().clone() for k, v in cold.items()}, warm_params, curve
