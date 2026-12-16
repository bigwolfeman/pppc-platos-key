"""Unlabeled cross-stream format ablation on previously scored SQLite states."""

import sys
from pathlib import Path

import numpy as np
import torch

from lab.decision_replay.scorer import write_json
from lab.query_voice import learn
from lab.query_voice.offline import load
from lab.voice_transfer.prepare import read


def run(root):
    path = root / "trial"
    w = load(path / "fit/state.npz")
    r = load(path / "fit/weights.npz")
    q = (
        torch.load(root / "gpujob/farm_voice/capture/audit.pt", weights_only=True, map_location="cpu")["x"][:, 1]
        .double()
        .numpy()
        .reshape(2, 1536, 2, -1)
        .mean(2)
    )
    truth = learn.coords([(t["n"], t["q"], t["p"]) for t in read(path / "tasks.json")["audit"]])
    f = (q - w["mean"]) @ w["basis"][:, :4] + w["bias"]
    a, b = f
    out = {}
    for name, y in [("source", a), ("new", b)]:
        e = y - truth
        out[name] = {
            "r": np.diag(np.corrcoef(y.T, truth.T)[:4, 4:]).tolist(),
            "mean_error": e.mean(0).tolist(),
            "centered_r2": (1 - np.var(e, 0) / np.var(truth, 0)).tolist(),
            "pair_correlation": float(np.corrcoef(y[::2, 2] - y[1::2, 2], truth[::2, 2] - truth[1::2, 2])[0, 1]),
        }
    preds = {}
    for k, feat in [("raw", q), ("translated", f)]:
        coef = r[k + ".contrast"]
        mu = w["m_" + k]
        scale = w["s_" + k]
        pred = {}
        for i in range(32):
            s = slice(48 * i, 48 * (i + 1))
            j = np.flatnonzero(np.arange(1536) // 48 != i)
            std, change = feat
            orig = change[s]
            methods = {"standard": std[s], "changed": orig}
            for n in (1, 8, 32, 128, 1488):
                ix = j[:n]
                x = change[ix]
                y = std[ix]
                methods[f"offset_{n}"] = orig + (y - x).mean(0)
                if n < 8 or k == "raw":
                    continue
                lx = x - x.mean(0)
                ly = y - y.mean(0)
                methods[f"slope_{n}"] = (orig - x.mean(0)) * (lx * ly).sum(0) / (lx * lx).sum(0) + y.mean(0)
                methods[f"affine_{n}"] = (orig - x.mean(0)) @ np.linalg.lstsq(lx, ly, rcond=None)[0] + y.mean(0)
            for label, v in methods.items():
                pred.setdefault(label, []).extend(((v - mu) / scale @ coef[i, :-1] + coef[i, -1]).tolist())
        for label in ["standard", "changed"]:
            np.testing.assert_allclose(
                pred[label], load(path / f"predict/{label}.npz")[k + ".contrast"], rtol=1.0e-8, atol=1.0e-8
            )
        preds[k] = pred
    costs = load(path / "grade/cost.npz")["observations"][:, :2]
    d = costs[:, 0] - costs[:, 1]
    mask = np.sign(d[::2]) * np.sign(d[1::2]) < 0
    ref = costs.min(1)
    for k, pred in preds.items():
        out[k] = {}
        for label, z in pred.items():
            idx = (np.array(z) > 0).astype(int)
            res = costs[np.arange(len(z)), idx]
            good = res == ref
            out[k][label] = {
                "both": int(sum(good[::2] & good[1::2] & mask)),
                "optimal": int(sum(good)),
                "excess": float(np.mean(res / ref - 1)),
            }
    return out


if __name__ == "__main__":
    write_json(Path(sys.argv[2]), run(Path(sys.argv[1])))
