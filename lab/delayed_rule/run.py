"""Temporal positive control, not a benchmark: identical candidate pairs differ only by an earlier cue."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.farm_search.cohort import ROOT
from lab.farm_search.run import filehash
from lab.latent_dynamics import model
from lab.voice_transfer.prepare import read, require

ARMS = (*model.ARMS, "direct_cue")


def make(seed, n, maxdelay):
    rng = np.random.default_rng(seed)
    hist = []
    a = []
    b = []
    delays = []
    for d in range(1, maxdelay + 1):
        for i in range(n):
            v = np.zeros((d + 2, 17))
            v[:, 5:] = rng.normal(0, 0.25, (d + 2, 12))
            v[0, 2] = 1
            v[1:-1, 3] = 1
            v[-1, 4] = 1
            for sign in (-1, 1):
                row = v.copy()
                row[0, 0] = sign
                hist.append(row[:-1])
                x = row[-1].copy()
                x[1] = (-1) ** i
                a.append(x)
                z = x.copy()
                z[1] *= -1
                b.append(z)
                delays.append(d)
    h, mask = model.pad(hist)
    a, b = torch.tensor(np.array(a)), torch.tensor(np.array(b))
    require(
        torch.equal(a[::2], a[1::2]) and torch.equal(b[::2], b[1::2]) and torch.equal(h[::2, 1:], h[1::2, 1:]),
        "mismatched pairs",
    )
    return h, mask, a, b, np.array(delays)


def inputs(batch, arm):
    h, mask, a, b, _ = batch
    if arm == "direct_cue":
        a = a.clone()
        b = b.clone()
        a[:, 0] = h[:, 0, 0]
        b[:, 0] = h[:, 0, 0]
    return h, mask, a, b


def target(batch):
    return (batch[0][:, 0, 0] * batch[3][:, 1]).numpy()


def train(trainset, seeds, out):
    y = torch.from_numpy(target(trainset))
    curves = {}
    states = {}
    for arm in ARMS:
        inp = inputs(trainset, arm)
        mode = arm if arm != "direct_cue" else "memoryless_mlp"
        for s in seeds:
            key = f"{arm}/{s}"
            init = model.init(s)
            # Same optimizer as the Farm test, with an additional finite-gradient gate.
            learn, _ = model.ARMS[mode]
            w = {k: v.clone().requires_grad_(k in learn) for k, v in init.items()}
            opt = torch.optim.Adam([w[k] for k in learn], lr=0.01)
            require(opt.param_groups[0]["lr"] == 0.01, "lr")
            loss = []
            h, mask, a, b = inp
            rec = model.ARMS[mode][1]
            for k in range(301):
                delta = model.score(w, h, mask, b, rec) - model.score(w, h, mask, a, rec)
                err = (delta - y).square().mean()
                loss.append(err.item())
                if k == 300:
                    break
                opt.zero_grad()
                err.backward()
                require(all(torch.isfinite(w[j].grad).all() for j in learn), "gradient")
                opt.step()
            require(np.isfinite(loss).all(), "nonfinite")
            curves[key] = loss
            states[key] = {j: v.detach() for j, v in w.items()}
    path = out / "models.pt"
    torch.save(states, path)
    restore = torch.load(path, map_location="cpu", weights_only=True)
    require(all(torch.equal(v, restore[k][j]) for k, w in states.items() for j, v in w.items()), "resume")
    write_json(out / "curves.json", curves)
    return restore


def predict(models, batch):
    scores = {}
    for key, w in models.items():
        arm, seed = key.split("/")
        h, mask, a, b = inputs(batch, arm)
        rec = arm not in ("memoryless_mlp", "direct_cue")

        def diff(history, w=w, mask=mask, a=a, b=b, rec=rec):
            return (model.score(w, history, mask, b, rec) - model.score(w, history, mask, a, rec)).numpy()

        scores[key] = diff(h)
        if arm == "trained_hidden":
            scores["reset/" + seed] = (
                model.score(w, h, mask, b, rec, True) - model.score(w, h, mask, a, rec, True)
            ).numpy()
            opposite = h.view(-1, 2, *h.shape[1:]).flip(1).flatten(0, 1)
            scores["exchange/" + seed] = diff(opposite)
            require(np.allclose(scores["exchange/" + seed], scores[key].reshape(-1, 2)[:, ::-1].ravel()), "exchange")
    require(all(np.isfinite(v).all() for v in scores.values()), "invalid predictions")
    return scores


def summarize(scores, y, delays, seeds):
    rows = {}
    intervals = {}
    for label, a, b in [("short", 1, 3), ("primary", 4, 8), ("long", 9, 12), *((str(t), t, t) for t in range(1, 13))]:
        mask = (delays >= a) & (delays <= b)
        n = int(mask.sum() // 2)
        arms = {}
        details = {}
        for arm in (*ARMS, "reset", "exchange"):
            correct = np.stack([(scores[f"{arm}/{s}"][mask] > 0) == (y[mask] > 0) for s in seeds]).reshape(
                len(seeds), n, 2
            )
            both = correct.all(2)
            if arm in ("memoryless_mlp", "reset"):
                require(not both.any() and correct.mean() == 0.5, "identical current rows")
            arms[arm] = {"pairs": both.sum(1).tolist(), "singles": correct.sum((1, 2)).tolist()}
            details[arm] = {"pairs": both.mean(0), "singles": correct.mean((0, 2))}
        rows[label] = {"n_pairs": n, "arms": arms}
        if label in ("short", "primary", "long"):
            intervals[label] = {}
            for arm, control, metric in [
                ("trained_hidden", "random_hidden", "pairs"),
                ("recurrent_readout", "random_hidden", "pairs"),
                ("trained_hidden", "exchange", "singles"),
                ("trained_hidden", "memoryless_mlp", "pairs"),
            ]:
                d = details[arm][metric] - details[control][metric]
                intervals[label][arm + "-" + control] = model.bootstrap(d)
    return {"counts": rows, "differences": intervals}


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="delayed_rule")
def main(cfg):
    root = Path(cfg.root)
    small = cfg.mode == "smoke"
    out = root / cfg.mode
    start = time.monotonic()
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(
        not subprocess.check_output(["git", "status", "--porcelain"])
        and os.environ["OMP_NUM_THREADS"] == "1"
        and cfg.seed == 0
        and cfg.mode in ("smoke", "trial")
        and cfg.wandb.mode == "disabled",
        "lock",
    )
    if not small:
        require(read(root / "smoke/receipt.json")["git"] == git, "smoke")
    out.mkdir(parents=True, exist_ok=False)
    seeds = [0] if small else [0, 1, 2]
    n = 2 if small else 64
    trainset = make(46090 if small else 46100, n, 8)
    audit = make(46091 if small else 46101, n, 12)
    models = train(trainset, seeds, out)
    scores = predict(models, audit)
    np.savez_compressed(out / "scores.npz", **scores)
    seal = filehash(out / "scores.npz")
    y = target(audit)
    require(np.all(((audit[0][:, 0, 0] == audit[3][:, 1]).numpy()) == (y > 0)), "explicit rule")
    report = summarize(scores, y, audit[-1], seeds)
    write_json(out / "result.json", report)
    write_json(
        out / "receipt.json",
        {
            "git": git,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "time_s": time.monotonic() - start,
            "scores": seal,
            "result": digest(report),
            "files": {f.name: filehash(f) for f in out.iterdir()},
        },
    )
    print(cfg.mode, time.monotonic() - start, report["counts"]["primary"], report["differences"]["primary"])


if __name__ == "__main__":
    main()
