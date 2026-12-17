"""Hydra entry: gates, smoke, main. Full artifacts go to ignored/; only aggregates are exported later.

    python -m lab.online_date.run --config-name online_date_smoke
    python -m lab.online_date.run mode=gates
    python -m lab.online_date.run mode=main
"""

import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest

from . import audit, learners as L
from .archive import HOST, ROOT, load_corpus, require, verify
from .dev import fabricate
from .features import OnlineNormalizer, stream_features
from .stats import collect, summarize
from .stream import run_block
from .world import block_draws

HERE = Path(__file__).parent
ONE = ("positive_only", "failure_aware", "baseline_pg", "epsilon_failure")
SGD = (*ONE, "supervised")


def git_pin():
    def sh(*a):
        return subprocess.check_output(["git", *a], text=True, cwd=ROOT).strip()

    changed = sh("status", "--porcelain", "--untracked-files=no").splitlines()
    untracked = sh("ls-files", "--others", "--exclude-standard").splitlines()
    return {"commit": sh("rev-parse", "HEAD"), "tracked_changes": changed, "untracked": untracked}


def arms_from(constants, scales):
    eta = constants["eta"]
    arms = [("context_free", "context_free", eta["failure_aware"])]
    for r in SGD:
        arms.append((r, r, eta[r]))
        arms += [(f"{r}@x{s}", r, eta[r] * s) for s in scales]
    return arms


def make_spec(cfg, constants):
    return {
        "prefixes": list(cfg.prefixes),
        "noise": list(cfg.noise),
        "arms": arms_from(constants, list(cfg.sensitivity)),
        "eps": cfg.eps,
        "alpha": cfg.alpha,
        "ridge_lambda": cfg.ridge_lambda,
    }


def run_audits(corpus, spec, constants, out, restart_at):
    """Audit A/B/C/R on block 0 with the frozen constants; also initial-state and normalization checks."""
    noise = spec["noise"]
    T = len(corpus.xp)
    perm, u1, u2, v = block_draws(0, T)
    raw = corpus.xp[perm]
    X, _ = stream_features(raw)
    tab = corpus.y_prac[0:4][:, perm]
    table = np.tile(tab, (len(noise), 1, 1))
    q = np.repeat(np.array(noise, dtype=float), 4)
    d = X.shape[1]
    eta = constants["eta"]
    report = {}
    for rule in ("context_free", *SGD):
        e = eta["failure_aware"] if rule == "context_free" else eta[rule]
        priv = rule in L.PRIVILEGED
        R = 4 if priv else 4 * len(noise)
        tb = tab if priv else table

        def make(rule=rule, e=e, R=R):
            return L.Bank(rule, e, R, d, spec["eps"], spec["alpha"])

        qq = np.zeros(4) if priv else q
        rec = {"poison": audit.poison_replay(make, tb, qq, v, X, u1, u2, "privileged" if priv else "receipt")}
        if not priv:
            rec["bit"] = audit.bit_invariance(make, tb, qq, v, X, u1, u2, at=T // 3)
            rec["future"] = audit.future_invariance(
                make, tb, qq, v, raw, u1, u2, T // 2, np.random.default_rng(1)
            )
        report[rule] = rec
    k = min(restart_at, T - 1)
    mk = lambda: L.Bank("failure_aware", eta["failure_aware"], 4 * len(noise), d, spec["eps"], spec["alpha"])  # noqa: E731
    report["restart"] = audit.restart_identity(mk, table, q, v, raw, u1, u2, k, out / "serving-state.npz")
    # streaming normalizer equals the vectorized one used for speed
    norm = OnlineNormalizer(d)
    xs = np.stack([norm.step(r) for r in raw])
    report["normalizer"] = {
        "max_abs_diff": float(np.abs(xs - X).max()),
        "bitwise_equal_fraction": float((xs == X).mean()),
    }
    fresh = L.Bank("failure_aware", eta["failure_aware"], 4 * len(noise), d)
    report["initial_state_zero"] = bool(not fresh.W.any() and not fresh.b.any())
    sizes = L.reader_bytes(fresh, d)
    report["sizes_bytes"] = {**sizes, "serving_file": int((out / "serving-state.npz").stat().st_size)}
    one = [r for r in ("context_free", *ONE)]
    ok = (
        all(report[r]["poison"]["same_actions"] and report[r]["poison"]["same_state"] for r in one)
        and all(report[r]["bit"]["same_before"] and report[r]["bit"]["differs_after"] for r in one)
        and all(all(report[r]["future"].values()) for r in one)
        and not report["supervised"]["poison"]["same_actions"]  # positive control: the audit can fail
        and report["restart"]["same_actions"]
        and report["restart"]["same_state"]
        and report["restart"]["bytes_at_k"] == report["restart"]["bytes_at_end"]
        and report["initial_state_zero"]
    )
    report["passed"] = bool(ok)
    return report


def pins(cfg, extra):
    import hydra as hy
    import torch

    return {
        "git": git_pin(),
        "host": HOST,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "hydra-core": hy.__version__,
            "platform": platform.platform(),
        },
        "threads": {k: __import__("os").environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        **extra,
    }


def calendar_gate(archive):
    """Independent receipts equal the published study's score.receipts (original calendar and busday logic)."""
    from lab.bank_dates import score

    from .archive import read
    from .world import calendar_strict

    out = {}
    for role in ("practice", "audit"):
        items = read(Path(archive) / "trial" / f"{role}.json")
        ref = score.receipts(items, False)
        from .world import mapping, receipts

        mine = receipts([t["start"] for t in items], [t["intent"] for t in items], mapping(77, 32))
        require(np.array_equal(ref, mine), f"calendar replication {role}")
        starts = sorted({t["start"] for t in items})
        from lab.deadline.build import calendar

        require(all(calendar(s) == calendar_strict(s) for s in starts), "calendar() equality")
        out[role] = {"jobs": len(items), "starts": starts, "equal_to_score_receipts": True}
    return out


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="online_date")
def main(cfg):
    t0 = time.monotonic()
    constants = json.loads((HERE / "constants.json").read_text())
    out = Path(cfg.out) / cfg.tag
    out.mkdir(parents=True, exist_ok=False)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    require(resolved["wandb"]["mode"] == "disabled", "W&B is waived for this spike")
    extra = {"constants_digest": digest({k: constants[k] for k in ("eta", "grid", "rhos", "seed")})}
    pin = pins(cfg, extra)
    if cfg.mode != "smoke" and not cfg.allow_dirty:
        require(not pin["git"]["tracked_changes"], "tracked files differ from HEAD; commit first")
        require(
            not [f for f in pin["git"]["untracked"] if f.startswith(("lab/online_date", "configs/online_date"))],
            "run code is untracked; commit first",
        )
    if cfg.mode == "smoke":
        corpus = fabricate(0.4, n_intents=8, per=4, d=64, test_per=5, blocks=2)
        jobs, blocks, n_intents = 32, 2, 8
        pin["archive"] = "fabricated"
    else:
        pin["archive"] = verify(cfg.archive)
        pin["calendar"] = calendar_gate(cfg.archive)
        if cfg.mode == "gates":
            corpus, info = load_corpus(cfg.archive)
            pin["features"] = info
            (out / "result.json").write_text(json.dumps({"pins": pin, "config": resolved}, indent=2, default=str))
            print("gates passed", info)
            return
        corpus, info = load_corpus(cfg.archive)
        pin["features"] = info
        jobs, blocks, n_intents = 1232, 32, 77
    spec = make_spec(cfg, constants)
    n_rows = len(corpus.xa)
    audits = run_audits(corpus, spec, constants, out, cfg.restart_at)
    require(audits["passed"], f"audit failed: {json.dumps(audits, default=str)[:2000]}")
    print("audits passed", flush=True)
    outputs = []
    for b in range(blocks):
        tb = time.monotonic()
        outputs.append(run_block(b, corpus, spec))
        print(f"block {b} {time.monotonic() - tb:.1f}s", flush=True)
    col = collect(outputs, spec["noise"])
    ni0 = 0
    # gates on results
    fixed = col["fixed_first"]["correct"][0].mean(1) / n_rows
    require(np.allclose(fixed, 0.25), "fixed arm must score exactly 0.25 per block")
    final = len(spec["prefixes"]) - 1
    require(
        col["supervised"]["correct"][ni0, :, :, final].mean() > col["fixed_first"]["correct"][ni0, :, :, final].mean(),
        "supervised ceiling not above fixed: invalid run",
    )
    intent_rows = np.bincount(corpus.intents_a, minlength=n_intents)
    summary = summarize(col, spec["noise"], spec["prefixes"], n_rows, jobs, intent_rows)
    # charges: one-receipt arms charged exactly one call per job per workspace; ceilings four
    charges = {}
    for arm, rec in col.items():
        per_ws = int(rec["calls"].sum()) / (4 * blocks * jobs)
        charges[arm] = per_ws
        rule = arm.split("@")[0]
        if rule in ("fixed_first", "uniform_random"):
            require(per_ws == 0, arm)
        elif rule in ("supervised", "ridge_privileged"):
            require(per_ws == 4, arm)  # 4 receipts per job per workspace (noise levels share one run)
        else:
            require(per_ws == len(spec["noise"]), arm)  # 1 receipt per job per workspace per noise level
    arrays = {}
    for arm, rec in col.items():
        for k, v in rec.items():
            if k == "intent":
                v = v[:, :, :, -1].astype(np.int16)
            arrays[f"{arm}.{k}"] = v
    np.savez_compressed(out / "counts.npz", **arrays)
    result = {
        "task": "online_date",
        "config": resolved,
        "pins": pin,
        "spec": {k: v for k, v in spec.items()},
        "constants": constants["eta"],
        "audits": audits,
        "charges_per_workspace_job": charges,
        "sizes": {"jobs": jobs, "blocks": blocks, "workspaces": 4 * blocks, "audit_rows": n_rows},
        "summary": summary,
        "seconds": time.monotonic() - t0,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print("done", round(result["seconds"], 1), "s", round(result["peak_rss_mb"]), "MB")


if __name__ == "__main__":
    sys.exit(main())
