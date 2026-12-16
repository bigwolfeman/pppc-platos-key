"""Recurrent history sidecar: practice, train, choose (sealed), grade. See PROTOCOL.md and the planned experiment."""

import gzip
import json
import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.committee import run as base
from lab.decision_replay.scorer import digest
from lab.farm_search import cohort
from lab.farm_search.engine import rollout
from lab.voice_transfer.prepare import read, require

from . import model

HERE = Path(__file__).parent
ROOT = cohort.ROOT
BLOCKS = (("train", 3), ("standard", 3), ("hard", 5))


def fork_rows(v):
    """Fork, option feature rows, anchor and earlier chosen-action rows of the head-1 path (nothing after ix)."""
    f, x, anchor = base.event(v)
    _, _, path = rollout(v, 1)
    ix = int(f["ix"])
    hist = np.array([path[k]["features"][path[k]["chosen"]] for k in range(min(ix, len(path)))]).reshape(-1, model.DIM)
    if len(path) > ix:
        require(path[ix]["chosen"] == anchor and np.array_equal(path[ix]["features"], x), "fork/path mismatch")
    return f, x, anchor, hist


def build(mode, bench_game=None):
    plan = read(HERE / "split.json")[mode]
    module, game = cohort.pinned()
    ids, out = set(), {}
    for name, d in BLOCKS:
        seeds, keys = zip(*plan[name], strict=True)
        tasks = module.FarmBenchmark(list(seeds)).construct(d)
        require(len(tasks) == len(seeds), "count")
        rows = []
        for t, k in zip(tasks, keys, strict=True):
            v = base.public(game, t)
            require(digest(sorted(v["available_crops"])) == k and t["task_id"] not in ids, "catalog identity")
            ids.add(t["task_id"])
            rows.append((t, v))
        out[name] = rows
    return module.FarmBenchmark([0]), out, digest(plan)


def practice(bench, rows, seed):
    items, dropped, plays = [], 0, 0
    for i, (t, v) in enumerate(rows):
        f, x, anchor, hist = fork_rows(v)
        if len(x) < 2:
            dropped += 1
            continue
        others = [j for j in range(len(x)) if j != anchor]
        rival = others[int(np.random.default_rng(np.random.SeedSequence([seed, i])).integers(len(others)))]
        ra, _ = base.verify(bench, t, v, f, anchor, anchor)
        rr, _ = base.verify(bench, t, v, f, rival, anchor)
        plays += 2
        items.append({"hist": hist, "a": x[anchor], "r": x[rival], "y": (rr["profit"] - ra["profit"]) / 1000})
    return items, dropped, plays


def tensors(items):
    hist, mask = model.pad([i["hist"] for i in items])
    t = lambda k: torch.tensor(np.array([i[k] for i in items]))  # noqa: E731
    return hist, mask, t("a"), t("r"), t("y")


def option_scores(p, recurrent, hist, x, reset=False):
    h, mask = model.pad([hist] * len(x))
    cand = torch.tensor(x)
    with torch.no_grad():
        hh, drive, pre = model.hidden(p, h, mask, cand, recurrent, reset)
        s = hh @ p["w"] + p["c"]
    return s.numpy(), hh.numpy(), drive.numpy(), pre.numpy()


def pick(s, anchor):
    j = int(np.argmax(s))
    return j if s[j] > s[anchor] else anchor


def choose(models, test_rows):
    frozen = []
    for name, rows in test_rows.items():
        for t, v in rows:
            f, x, anchor, hist = fork_rows(v)
            rec = {"id": f["task"], "d": name, "fork": digest(f), "anchor": anchor, "picks": {}, "gaps": {}}
            for arm, per_seed in models.items():
                for seed, p in per_seed.items():
                    recurrent = model.ARMS[arm][1]
                    for reset in (False, True) if recurrent else (False,):
                        s = option_scores(p, recurrent, hist, x, reset)[0]
                        key = f"{arm}{'_reset' if reset else ''}/{seed}"
                        rec["picks"][key] = pick(s, anchor)
                        rec["gaps"][key] = [float(z) for z in s - s[anchor]]
            frozen.append(rec)
    return frozen


def grade(bench, test_rows, frozen):
    out = []
    it = iter(frozen)
    for name, rows in test_rows.items():
        for t, v in rows:
            r = next(it)
            f, x, anchor, _ = fork_rows(v)
            require(r["id"] == t["task_id"] and digest(f) == r["fork"] and r["anchor"] == anchor, "menu drift")
            profits = [base.verify(bench, t, v, f, j, anchor)[0]["profit"] for j in range(len(x))]
            out.append({**r, "profits": profits})
    return out


def rel(row, key):
    return (row["profits"][row["picks"][key]] - row["profits"][row["anchor"]]) / 1000


def summarize(rows, models, inits, cfg):
    seeds = list(cfg.model_seeds)
    names = list(model.ARMS) + [a + "_reset" for a, (_, r) in model.ARMS.items() if r]
    res = {"per_difficulty": {}, "contrasts": {}, "drift": {}, "mapping": {}}
    for d in ("standard", "hard"):
        sub = [r for r in rows if r["d"] == d]
        per = {a: np.array([[rel(r, f"{a}/{s}") for r in sub] for s in seeds]) for a in names}  # [seed, task]
        mean_task = {a: v.mean(0) for a, v in per.items()}
        opts = [np.array(r["profits"]) - r["profits"][r["anchor"]] for r in sub]
        res["per_difficulty"][d] = {
            "n": len(sub),
            "floors": {
                "anchor": 0.0,
                "random_rival_mean": float(np.mean([o[np.arange(len(o)) != r["anchor"]].mean() if len(o) > 1 else 0 for o, r in zip(opts, sub)]) / 1000),
                "best_of_menu": float(np.mean([o.max() for o in opts]) / 1000),
            },
            "arms": {
                a: {
                    "mean": float(v.mean()),
                    "per_seed": v.mean(1).tolist(),
                    "seed_range": [float(v.mean(1).min()), float(v.mean(1).max())],
                    "changed_from_anchor": float(np.mean([[r["picks"][f"{a}/{s}"] != r["anchor"] for r in sub] for s in seeds])),
                }
                for a, v in per.items()
            },
        }
        pairs = {
            "trained_vs_random_hidden (MAIN on hard)": ("trained_hidden", "random_hidden"),
            "trained_vs_its_reset (history at test)": ("trained_hidden", "trained_hidden_reset"),
            "trained_vs_memoryless_mlp": ("trained_hidden", "memoryless_mlp"),
            "input_readout_vs_random_hidden (mapping)": ("input_readout", "random_hidden"),
            "mlp_vs_random_hidden (mapping)": ("memoryless_mlp", "random_hidden"),
            "recurrent_readout_vs_random_hidden": ("recurrent_readout", "random_hidden"),
            "trained_vs_input_readout (recurrent factors)": ("trained_hidden", "input_readout"),
            "trained_vs_anchor": ("trained_hidden", None),
        }
        res["contrasts"][d] = {
            k: {**model.bootstrap(mean_task[a], None if b is None else mean_task[b], cfg.draws),
                "per_seed": (per[a] - (0 if b is None else per[b])).mean(1).tolist()}
            for k, (a, b) in pairs.items()
        }
        corr = {}
        for a in list(model.ARMS) + ["trained_hidden_reset"]:
            cs = []
            for s in seeds:
                g = np.concatenate([np.array(r["gaps"][f"{a}/{s}"]) for r in sub])
                y = np.concatenate([(np.array(r["profits"]) - r["profits"][r["anchor"]]) / 1000 for r in sub])
                mask = np.concatenate([np.arange(len(r["profits"])) != r["anchor"] for r in sub])
                cs.append(float(np.corrcoef(g[mask], y[mask])[0, 1]) if g[mask].std() > 0 else 0.0)
            corr[a] = {"mean": float(np.mean(cs)), "per_seed": cs}
        res["mapping"][d] = corr
    # drift on held-out option rows (hard farms)
    sample = [(v, *fork_rows(v)) for t, v in HELD["hard"]][:64]
    for arm, (train_names, recurrent) in model.ARMS.items():
        dr = {"W_rel": [], "rec_rel": [], "w_rel": [], "act_rel": [], "rec_share": [], "reset_score_shift": [], "score_sd": []}
        for s in seeds:
            p, p0 = models[arm][s], inits[s]
            dr["W_rel"].append(float((p["W"] - p0["W"]).norm() / p0["W"].norm()))
            j0, j1 = p0["m"] @ p0["n"].T, p["m"] @ p["n"].T
            dr["rec_rel"].append(float((j1 - j0).norm() / j0.norm()))
            dr["w_rel"].append(float((p["w"] - p0["w"]).norm() / p0["w"].norm()))
            a, sh, ss, shr = [], [], [], []
            for v, f, x, anchor, hist in sample:
                s1, h1, dv, pre = option_scores(p, recurrent, hist, x)
                _, h0, _, _ = option_scores(p0, recurrent, hist, x)
                a.append(np.linalg.norm(h1 - h0, axis=1).mean() / max(np.linalg.norm(h0, axis=1).mean(), 1e-12))
                shr.append(np.linalg.norm(dv, axis=1).mean() / max(np.linalg.norm(pre, axis=1).mean(), 1e-12))
                if recurrent:
                    sh.append(np.abs(s1 - option_scores(p, recurrent, hist, x, True)[0]).mean())
                ss.append(s1.std())
            dr["act_rel"].append(float(np.mean(a)))
            dr["rec_share"].append(float(np.mean(shr)))
            dr["reset_score_shift"].append(float(np.mean(sh)) if sh else 0.0)
            dr["score_sd"].append(float(np.mean(ss)))
        res["drift"][arm] = {k: {"mean": float(np.mean(v)), "per_seed": v} for k, v in dr.items()}
    return res


HELD = {}


def execute(cfg):
    start = time.monotonic()
    require(
        cfg.seed == 0 and cfg.wandb.mode == "disabled" and cfg.mode in ("smoke", "trial") and os.environ["OMP_NUM_THREADS"] == "1",
        "configuration",
    )
    torch.set_num_threads(1)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT), "dirty")
    root = Path(cfg.root).resolve() / cfg.mode
    root.mkdir(parents=True, exist_ok=False)
    clock = {}
    t0 = time.process_time()
    bench, tasks, split = build(cfg.mode)
    clock["prepare"] = time.process_time() - t0
    t0 = time.process_time()
    items, dropped, plays = practice(bench, tasks["train"], cfg.seed)
    clock["practice_labels"] = time.process_time() - t0
    hist, mask, a, r, y = tensors(items)
    seeds = list(cfg.model_seeds)
    inits = {s: model.init(s, cfg.units, cfg.rank) for s in seeds}
    t0 = time.process_time()
    models, losses = {}, {}
    for arm in model.ARMS:
        models[arm], losses[arm] = {}, {}
        for s in seeds:
            models[arm][s], losses[arm][s] = model.train(inits[s], arm, hist, mask, a, r, y, cfg.steps, cfg.lr)
            require(len(model.ARMS[arm][0]) == 0 or losses[arm][s][-1] < losses[arm][s][0], f"loss did not fall {arm} {s}")
    clock["train"] = time.process_time() - t0
    t0 = time.process_time()
    test_rows = {k: tasks[k] for k in ("standard", "hard")}
    frozen = choose(models, test_rows)
    seal = digest(frozen)
    with gzip.open(root / "decisions.json.gz", "wt") as fh:
        json.dump(frozen, fh, sort_keys=True, allow_nan=False)
    sealed_at = time.time()
    clock["choose"] = time.process_time() - t0
    t0 = time.process_time()
    rows = grade(bench, test_rows, frozen)
    clock["grade"] = time.process_time() - t0
    HELD.update(test_rows)
    result = summarize(rows, models, inits, cfg)
    result["training"] = {
        "farms": len(items),
        "dropped_single_option": dropped,
        "plays": plays,
        "label_sd": float(y.std()),
        "label_mean": float(y.mean()),
        "mse_zero_predictor": float((y**2).mean()),
        "loss_first_last": {a: {str(s): [v[0], v[-1]] for s, v in d.items()} for a, d in losses.items()},
    }
    result["graded_plays"] = sum(len(r["profits"]) for r in rows)
    portable = {"config": OmegaConf.to_container(cfg, resolve=True), "git": git, "split": split, "seal": seal, "result": result, "clock_cpu_s": clock}
    with gzip.open(root / "result.json.gz", "wt") as fh:
        json.dump(portable, fh, sort_keys=True, allow_nan=False)
    receipt = {
        "git": git,
        "pin": cohort.farm.PIN,
        "seal": seal,
        "sealed_before_grade": sealed_at,
        "seconds_wall": time.monotonic() - start,
        "clock_cpu_s": clock,
        "files": {f.name: base.filehash(f) for f in root.iterdir() if f.is_file()},
        "passed": True,
    }
    (root / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True))
    print(cfg.mode, round(receipt["seconds_wall"], 1), clock, flush=True)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="latent_dynamics")
def main(cfg):
    execute(cfg)


if __name__ == "__main__":
    main()
