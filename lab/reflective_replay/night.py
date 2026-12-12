"""Offline rehearsal arms for the reflective-replay study (see PROTOCOL.md).

Nothing here sees simulator coefficients, fresh scenes or evaluation labels: only the learners' priors,
the shared waking log and the proposal pool. Column order everywhere: v, w, u, p, goal (+ x, y, z in the log).
"""

import numpy as np

from .dynamics import NOMINAL, TOL, fit, phi, predict

BUDGET, PAIRS, N_BASE = 8, 4, 256
RECON_PENALTY, UPDATE_PENALTY = 1.0, 2.0
MODELS = (
    "positive",
    "observed",
    "random",
    "contrast",
    "adversarial",
    "boundary",
    "own",
    "partner",
    "endpoint",
    "self_confirm",
    "base",
    "full",
    "reconstruction",
)
ARMS = MODELS[:10]


def _order(score):
    """Indices by descending score; ties keep ascending index order."""
    return np.argsort(-np.asarray(score, float), kind="stable")


def _margin(z, goal):
    """Positive when the forecast succeeds (|z - goal| <= TOL)."""
    return TOL - np.abs(z - goal)


def _local(theta, states, xy):
    """Module-wise forecasts [n,3] from measured/reconstructed inputs, not recursively fed."""
    v, w, u, p = states[:, :4].T
    return np.stack([phi(v, w) @ theta[0], phi(u, p) @ theta[1], phi(xy[:, 0], xy[:, 1]) @ theta[2]], axis=1)


def _pair_choice(first, crossing, margin_a, margin_b):
    """PAIRS pair ids: `first` (ordered crossing pairs), then non-crossing pairs nearest to crossing; and the shortage."""
    rest = np.flatnonzero(~crossing)
    near = rest[_order(-(np.abs(margin_a[rest]) + np.abs(margin_b[rest])))]
    return np.concatenate([first, near])[:PAIRS], max(0, PAIRS - len(first))


def _both(pairs):
    """Interleave each pair's base row with its companion row."""
    return np.stack([pairs, pairs + N_BASE], axis=1).ravel()


def _validate(priors, wake, proposals, rng):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy Generator")
    shapes = {"priors": ((2, 3, 4), priors), "wake": ((64, 8), wake), "proposals": ((2 * N_BASE, 5), proposals)}
    for name, (shape, a) in shapes.items():
        if np.shape(a) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {np.shape(a)}")
        if not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite")
    changed = (proposals[N_BASE:] != proposals[:N_BASE]).sum(axis=1)
    if (changed != 1).any():
        raise ValueError("each companion must change exactly one input of its base row")


def _imagine(theta, states):
    """Replay records whose targets are `theta`'s recursive forecasts for `states`."""
    return np.concatenate([states, predict(theta, states)], axis=1)


def rehearse(priors, wake, proposals, rng):
    """Return ({name: theta[2,3,4]}, info) for every arm; see PROTOCOL.md for the arm definitions.

    Learner-independent arms (positive, observed, random, contrast, boundary) share one draw per world.
    """
    priors, wake, proposals = (np.asarray(a, float) for a in (priors, wake, proposals))
    _validate(priors, wake, proposals, rng)
    n = len(proposals)
    recon = fit(NOMINAL, wake, RECON_PENALTY)
    replicas = [fit(NOMINAL, wake[:32], RECON_PENALTY), fit(NOMINAL, wake[32:], RECON_PENALTY)]
    imagined = predict(recon, proposals)
    goal = proposals[:, 4]
    recon_margin = _margin(imagined[:, 2], goal)
    recon_ok = recon_margin >= 0
    wake_ok = _margin(wake[:, 7], wake[:, 4]) >= 0
    if not wake_ok.any():
        raise ValueError("waking log has no successful row; the world is invalid")

    # Shared draws, always in this order so the stream is learner-independent.
    win = np.flatnonzero(wake_ok)
    positive = rng.permutation(win)[:BUDGET]
    positive = np.resize(positive, BUDGET)  # cycles only if there are fewer than BUDGET successes
    observed = rng.choice(len(wake), BUDGET, replace=False)
    random = rng.choice(n, BUDGET, replace=False)
    crossing = recon_ok[:N_BASE] != recon_ok[N_BASE:]
    mA, mB = recon_margin[:N_BASE], recon_margin[N_BASE:]
    cross = np.flatnonzero(crossing)
    pairs, contrast_short = _pair_choice(rng.permutation(cross)[:PAIRS], crossing, mA, mB)
    change = np.abs(proposals[N_BASE:] - proposals[:N_BASE]).sum(axis=1)
    bpairs, boundary_short = _pair_choice(cross[np.argsort(change[cross], kind="stable")][:PAIRS], crossing, mA, mB)
    shared = {
        "positive": positive,
        "observed": observed,
        "random": random,
        "contrast": _both(pairs),
        "boundary": _both(bpairs),
    }

    # Learner-specific scores.
    xy = imagined[:, :2]
    local, endpoint, adversarial, adv_short, bias = [], [], [], [], []
    for theta in priors:
        own = _local(theta, proposals, xy)
        reps = [_local(r, proposals, xy) - own for r in replicas]
        product = reps[0] * reps[1]
        z = predict(theta, proposals)[:, 2]
        zrep = [predict(r, proposals)[:, 2] - z for r in replicas]
        local.append(product.sum(axis=1))
        endpoint.append(zrep[0] * zrep[1])
        bias.append(product.mean(axis=0))
        margin = _margin(z, goal)
        pred_ok = np.flatnonzero(margin >= 0)
        miss = np.abs(imagined[:, 2] - goal)
        top = pred_ok[_order(miss[pred_ok])][:BUDGET]
        left = np.setdiff1d(np.arange(n), top)
        fill = left[_order(np.abs(margin[left] - recon_margin[left]))][: BUDGET - len(top)]
        adversarial.append(np.concatenate([top, fill]))
        adv_short.append(BUDGET - len(top))
    own = [_order(s)[:BUDGET] for s in local]
    end = [_order(s)[:BUDGET] for s in endpoint]

    picks = {k: [v, v] for k, v in shared.items()}
    picks["adversarial"] = adversarial
    picks["own"], picks["self_confirm"], picks["endpoint"] = own, own, end
    picks["partner"] = [own[1], own[0]]
    indices = {k: np.asarray(picks[k], int) for k in ARMS}
    for k, ix in indices.items():
        if ix.shape != (2, BUDGET):
            raise AssertionError(f"{k} indices have shape {ix.shape}")
        if k != "positive" and any(len(set(r)) != BUDGET for r in ix):
            raise AssertionError(f"{k} chose a duplicate example")

    models = {"base": priors.copy(), "reconstruction": np.stack([recon, recon])}
    models["full"] = np.stack([fit(t, wake, UPDATE_PENALTY) for t in priors])
    for k in ARMS:
        recs = []
        for j, theta in enumerate(priors):
            ix = indices[k][j]
            if k in ("positive", "observed"):
                recs.append(wake[ix])
            elif k == "self_confirm":
                recs.append(_imagine(theta, proposals[ix]))
            else:
                recs.append(np.concatenate([proposals[ix], imagined[ix]], axis=1))
        models[k] = np.stack([fit(theta, r, UPDATE_PENALTY) for theta, r in zip(priors, recs)])
    models = {k: models[k] for k in MODELS}
    for k, m in models.items():
        if m.shape != (2, 3, 4) or not np.isfinite(m).all():
            raise AssertionError(f"{k} model is invalid")

    info = {
        "diagnosed": [int(np.argmax(b)) for b in bias],
        "local_bias": np.asarray(bias).tolist(),
        "indices": {k: v.tolist() for k, v in indices.items()},
        "index_space": {k: "wake" if k in ("positive", "observed") else "proposals" for k in ARMS},
        "shortage": {
            "positive": max(0, BUDGET - len(win)),
            "contrast_pairs": contrast_short,
            "boundary_pairs": boundary_short,
            "adversarial": [int(s) for s in adv_short],
        },
        "n_wake_success": len(win),
        "n_crossing_pairs": int(crossing.sum()),
        "n_reconstructed_success": int(recon_ok.sum()),
    }
    return models, info
