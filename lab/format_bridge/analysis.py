"""Cross-renderer calibration and paired statistics. No grade access in map or read path."""

import numpy as np

from lab.voice_transfer.prepare import require

from .build import STYLES


def bridge(x, y):
    a = x - x.mean(0)
    b = y - y.mean(0)
    w = np.linalg.lstsq(a, b, rcond=None)[0]
    return w, y.mean(0) - x.mean(0) @ w


def maps(anchors, true):
    updates = {}
    y = anchors[0]
    eye = np.eye(4)
    for i, v in enumerate(anchors):
        a = v - v.mean(0)
        b = y - y.mean(0)
        var = (a * a).sum(0)
        diag = np.diag(np.divide((a * b).sum(0), var, out=np.zeros(4), where=var > 0))
        opt = {
            "none": (eye, np.zeros(4)),
            "offset": (eye, y.mean(0) - v.mean(0)),
            "affine": bridge(v, y),
            "diagonal": (diag, y.mean(0) - v.mean(0) @ diag),
            "shuffled": bridge(v, y[np.random.default_rng(0).permutation(len(y))]),
            "privileged": bridge(v, true),
        }
        for k, (w, c) in opt.items():
            updates.setdefault(k, []).append(np.vstack((w, c)))
    return {k: np.stack(t) for k, t in updates.items()}


def compile_branch(transform, w, readers, width):
    d = w["basis"][:width, :4]
    b = w["bias"] - w["mean"][:width] @ d
    t = readers["translated.contrast"]
    r = t[:, :4] / w["s_translated"]
    intercept = t[:, 4] - r @ w["m_translated"]
    matrix = transform[:4]
    c = transform[4]
    coef = r @ matrix.T @ d.T
    extra = intercept + r @ (b @ matrix + c)
    return np.c_[coef, extra]


def predict(x, m, fields, w, r, cal):
    output = {k: [] for k in (*cal, "raw", "native", "exact", "proxy")}
    d = x.shape[-1]
    n = len(r["translated.contrast"])
    require(len(fields) == n * 16, "streams")
    for j, raw in enumerate(x):
        z = (raw - w["mean"][:d]) @ w["basis"][:d, :4] + w["bias"]
        features = {"raw": raw, "exact": fields}

        def act(v, rw):
            return np.einsum("ijk,ik->ij", v.reshape(n, 16, -1), rw[:, :-1]).ravel() + np.repeat(rw[:, -1], 16)

        for k, transforms in cal.items():
            trans = transforms[j]
            a = z @ trans[:4] + trans[4]
            direct = act((a - w["m_translated"]) / w["s_translated"], r["translated.contrast"])
            compiled = act(raw, compile_branch(trans, w, r, d))
            np.testing.assert_allclose(direct, compiled, atol=1.0e-7, rtol=1.0e-7)
            require(np.array_equal(direct > 0, compiled > 0), "compiler")
            output[k].append(compiled)
        for k, a in features.items():
            width = a.shape[1]
            coef = r[k + ".contrast"]
            output[k].append(act((a - w["m_" + k][:width]) / w["s_" + k], np.c_[coef[:, :width], coef[:, -1]]))
        output["native"].append(m[j])
        output["proxy"].append(30 * fields[:, 1] * (1 - fields[:, 2]) - 9)
    return {k: np.stack(v) for k, v in output.items()}


def report(scores, costs):
    best = costs.min(1)
    n = len(costs) // 16
    require(n in (1, 32) and np.all(best > 0), "coverage")
    den = np.sign(costs[:, 0] - costs[:, 1]).reshape(-1, 2).prod(1)
    mask = den < 0
    stable = den > 0
    require(sum(mask) >= (1 if n == 1 else 60), "reversals")
    regs = {}
    pair = {}
    summary = {}
    opts = {}
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    effects = {}
    for name, margins in scores.items():
        require(np.isfinite(margins).all() and margins.shape == (9, len(best)), "invalid margin")
        ix = margins > 0
        actual = np.where(ix, costs[:, 1], costs[:, 0])
        reg = (actual - best) / best
        ok = actual == best
        both = (ok[:, ::2] & ok[:, 1::2]) & mask
        false = (ix[:, ::2] != ix[:, 1::2]) & stable
        regs[name] = reg
        pair[name] = both
        opts[name] = ok
        summary[name] = {
            style: {
                "regret": float(reg[i].mean()),
                "optimal": int(ok[i].sum()),
                "both": int(both[i].sum()),
                "false": int(false[i].sum()),
                "ticks": int(actual[i].sum()),
            }
            for i, style in enumerate(STYLES)
        }
        summary[name]["seven"] = {
            "regret": float(reg[2:].mean()),
            "optimal": int(ok[2:].sum()),
            "both": int(both[2:].sum()),
            "false": int(false[2:].sum()),
            "ticks": int(actual[2:].sum()),
        }
    for name in scores:
        delta = (regs[name][2:] - regs["affine"][2:]).mean(0).reshape(n, 16).mean(1)
        sel = opts["affine"][2:]
        ref = opts[name][2:]
        effects[name] = {
            "mean": float(delta.mean()),
            "ci": np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
            "better": int((sel & ~ref).sum()),
            "worse": int((ref & ~sel).sum()),
            "up": int(sum(delta > 0)),
            "down": int(sum(delta < 0)),
            "streams": delta.tolist(),
        }
    ds = (pair["affine"][1].astype(int) - pair["none"][1].astype(int)).reshape(n, 8).sum(1)
    denom = mask.reshape(n, 8).sum(1)
    div = denom[draws].sum(1)
    good = div > 0
    return {
        "summary": summary,
        "saved_vs": effects,
        "reversals": int(mask.sum()),
        "same": int(stable.sum()),
        "oracle_ticks": int(sum(best)),
        "replication": {
            "delta": float(sum(ds) / sum(denom)),
            "ci": np.percentile(ds[draws].sum(1)[good] / div[good], [2.5, 97.5]).tolist(),
        },
    }
