"""Smoke and trial stages (see run.py header and PROTOCOL.md)."""

from __future__ import annotations

import gzip
import hashlib
import json
import time

import numpy as np

from lab.neural_worlds import features, readers, run as R, stats, world as W

CONTRASTS = [
    ("PRIMARY", "neural/match_dod", "neural/rand_ord"),
    ("objective on same matched data", "neural/match_dod", "neural/match_ord"),
    ("matched sampling at ordinary loss", "neural/match_ord", "neural/rand_ord"),
    ("DoD on random worlds", "neural/rand_dod", "neural/rand_ord"),
    ("real vs shuffled pairing", "neural/match_dod", "neural/match_shuf"),
    ("negative control: world-blind", "neural/match_dod", "neural/blind_match_dod"),
    ("vs bilinear same data", "neural/match_dod", "bilinear/match_dod"),
    ("vs main-effects linear same data", "neural/match_dod", "main/match_dod"),
    ("vs cubic ridge same data", "neural/match_dod", "cubic/match_dod"),
    ("vs public simulator", "neural/match_dod", "fixed/public_simulator"),
    ("vs structural fit", "neural/match_dod", "fixed/structural_fit"),
    ("vs posted formula", "neural/match_dod", "fixed/posted_formula"),
    ("structural fit vs public simulator", "fixed/structural_fit", "fixed/public_simulator"),
    ("bilinear objective", "bilinear/match_dod", "bilinear/match_ord"),
    ("main objective", "main/match_dod", "main/match_ord"),
    ("cubic objective", "cubic/match_dod", "cubic/match_ord"),
    ("bilinear sampling", "bilinear/match_ord", "bilinear/rand_ord"),
    ("cubic sampling", "cubic/match_ord", "cubic/rand_ord"),
]


def splits(cfg, names):
    fam = {"practice": W.PRACTICE_FAMILIES, "test_in": W.PRACTICE_FAMILIES, "test_fresh": W.FRESH_FAMILIES}
    return {n: R.build(n, fam[n], cfg) for n in names}


def smoke_splits(cfg):
    return (
        R.build("smoke_practice", W.PRACTICE_FAMILIES, cfg),
        R.build("smoke_fresh", W.FRESH_FAMILIES, cfg),
        R.build("smoke_in", W.PRACTICE_FAMILIES, cfg),
    )


def all_disjoint(cfg):
    sets = [R.build(n, W.PRACTICE_FAMILIES, cfg) for n in ("dev_in", "smoke_practice", "smoke_in", "practice", "test_in")]
    sets += [R.build(n, W.FRESH_FAMILIES, cfg) for n in ("dev_fresh", "smoke_fresh", "test_fresh")]
    return R.disjoint(*sets)


def ledger_check(quads, n=100):
    for q in quads[:n]:
        for b in (q.A, q.B):
            for w in (q.w, q.w_matched, q.w_random):
                for hid in (W.TRUE, W.PUBLIC):
                    p, led = W.simulate(b, w, hid)
                    assert abs(W.verify_ledger(b, w, led, hid) - p) < 1e-8
    return True


def smoke(cfg, root):
    t0 = time.time()
    gates = {}
    practice, fresh, inn = smoke_splits(cfg)
    gates["identity_disjoint_all_splits"] = all_disjoint(cfg)
    gates["ledger_recheck"] = ledger_check(practice, 60)
    ws = R.worlds_of(practice, "match")
    Y = R.oracle_cells(practice, ws)
    J, Wv = features.cell_tensors(practice, ws)
    # LR grid on the ordinary objective
    grid = {}
    for lr in (0.001, 0.003, 0.01, 0.03):
        r = readers.fit_neural(J, Wv, Y, "ordinary", 0, int(cfg.neural.steps), lr)
        h = np.array([x[1] for x in r.history])
        grid[str(lr)] = {"first": float(h[0]), "final": float(h[-1]), "ratio": float(h[-1] / h[0]), "max_after_10": float(h[1:].max() / h[0])}
    gates["lr_grid"] = grid
    chosen = min(grid, key=lambda k: grid[k]["final"])
    gates["lr_chosen_rule"] = "lowest final ordinary train loss on smoke practice"
    gates["lr_chosen"] = float(chosen)
    lr = float(cfg.neural.lr)
    # arms at configured lr
    arms = {}
    for name, (d, obj, blind) in R.NEURAL_ARMS.items():
        w2 = R.worlds_of(practice, d)
        Yd = R.oracle_cells(practice, w2)
        Jd, Wd = features.cell_tensors(practice, w2)
        r = readers.fit_neural(Jd, Wd, Yd, obj, 0, int(cfg.neural.steps), lr, blind=blind)
        h = np.array([x[1] for x in r.history])
        tail = float(h[-1] / h[int(0.9 * len(h))])
        arms[name] = {"ratio": float(h[-1] / h[0]), "tail_ratio": tail}
    gates["arms_train"] = arms
    gates["loss_decreases_half_all_arms"] = all(a["ratio"] < 0.5 for k, a in arms.items() if k != "blind_match_dod") and arms["blind_match_dod"]["ratio"] < 1.0
    # restart
    full = readers.fit_neural(J, Wv, Y, "mean_dod", 3, 120, lr)
    ck = root / "smoke_ckpt.pt"
    readers.fit_neural(J, Wv, Y, "mean_dod", 3, 120, lr, ckpt=str(ck), stop_at=60)
    res = readers.fit_neural(J, Wv, Y, "mean_dod", 3, 120, lr, ckpt=str(ck), resume=True)
    diff = max(float((a - b).abs().max()) for a, b in zip(full.net.parameters(), res.net.parameters()))
    gates["restart_max_param_diff"] = diff
    gates["restart_matches"] = diff < 1e-6
    # reload
    path = root / "smoke_reader.pt"
    readers.save_reader(full, str(path))
    back = readers.load_reader(str(path))
    p0 = R.grid_predict(full, fresh, R.worlds_of(fresh, "match"))
    p1 = R.grid_predict(back, fresh, R.worlds_of(fresh, "match"))
    gates["reload_max_pred_diff"] = float(np.abs(p0 - p1).max())
    gates["reload_matches"] = gates["reload_max_pred_diff"] < 1e-9
    # per-cell independence at inference (no paired input): shuffle quads and swap the paired world
    wsf = R.worlds_of(fresh, "match")
    base = R.grid_predict(full, fresh, wsf)
    swapped = [(a, a) for a, b in wsf]
    sw = R.grid_predict(full, fresh, swapped)
    gates["cell_independent_of_paired_world"] = bool(np.allclose(base[:, :, 0], sw[:, :, 0], atol=1e-6) and np.allclose(sw[:, :, 0], sw[:, :, 1], atol=1e-6))
    # alpha grid for linear controls, ordinary objective, validated on smoke_in cells
    wsi = R.worlds_of(inn, "match")
    Yi = R.oracle_cells(inn, wsi)
    Ji, Wi = features.cell_tensors(inn, wsi)
    Jfi, Wfi = readers._grid(Ji, Wi)
    al = {}
    for kind in R.LINEAR_KINDS:
        al[kind] = {}
        for alpha in (1e-4, 1e-3, 1e-2, 1e-1):
            m = readers.fit_linear(kind, J, Wv, Y, "ordinary", alpha)
            al[kind][str(alpha)] = float(np.mean((m.predict(Jfi, Wfi) - Yi.reshape(-1)) ** 2))
    gates["alpha_validation_mse"] = al
    # controls
    comps = [readers.Oracle(), readers.MaxValue(), readers.MinResourceTime()]
    out, cls, Yf = R.evaluate({}, comps, fresh, R.worlds_of(fresh, "match"))
    gates["control_oracle_reversal_both"] = R.rate(out["fixed/oracle"]["both"], cls == "reversal")
    gates["control_routine_reversal_both"] = {k: R.rate(out[k]["both"], cls == "reversal") for k in ("fixed/max_value_routine", "fixed/min_resource_routine")}
    gates["reversal_count_smoke_fresh"] = int((cls == "reversal").sum())
    blind = readers.fit_neural(J, Wv, Y, "mean_dod", 0, int(cfg.neural.steps), lr, blind=True)
    pb = R.grid_predict(blind, fresh, R.worlds_of(fresh, "match"))
    gates["control_blind_reversal_both"] = R.rate(R.grade(pb, Yf)["both"], cls == "reversal")
    gates["peak_rss_mb"] = R.mem_mb()
    gates["memory_under_2gb"] = gates["peak_rss_mb"] < 2048
    gates["seconds"] = time.time() - t0
    return gates


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=float).encode()).hexdigest()[:16]


def r3(a):
    return [round(float(x), 3) for x in a]


def trial(cfg, root):
    t0 = time.time()
    S = splits(cfg, ("practice", "test_in", "test_fresh"))
    assert all_disjoint(cfg), "identity overlap between splits"
    out = {"config_digest": digest(R.OmegaConf.to_container(cfg)), "gates": {"identity_disjoint_all_splits": True}}
    ledger_check(S["test_fresh"], 40)
    ledger_check(S["practice"], 40)
    out["gates"]["ledger_recheck"] = True
    tests = {}
    for name in ("test_fresh", "test_in"):
        tests[name] = (S[name], R.worlds_of(S[name], "match"))
    inits = int(cfg.inits)
    primary = int(cfg.budget_primary)
    out["budgets"] = {}
    rows = {}
    for n in [int(b) for b in cfg.budgets]:
        only = None
        if n != primary:
            only = {f"neural/{a}" for a in ("match_dod", "match_ord", "rand_ord")} | {f"{k}/{a}" for k in R.LINEAR_KINDS for a in R.LINEAR_ARMS}
        print(f"budget {n}", flush=True)
        models = R.train_arms(S["practice"], cfg, n, inits, only)
        comps = R.comparators(S["practice"], cfg, n) if n == primary else []
        if n == primary:
            sf = [c for c in comps if c.name == "structural_fit"][0]
            out["structural_fit"] = {"h": list(map(float, sf.hidden.h)), "kappa": sf.hidden.kappa, "mse": sf.fit_mse}
            for k, r in enumerate(models["neural/match_dod"]):
                pass
            wdir = root / "weights"
            wdir.mkdir(exist_ok=True)
            for arm in R.NEURAL_ARMS:
                for i, m in enumerate(models[f"neural/{arm}"]):
                    readers.save_reader(m, str(wdir / f"{arm}_init{i}.pt"))
        bres = {}
        for tname, (quads, ws) in tests.items():
            o, cls, Y = R.evaluate(models, comps, quads, ws)
            bres[tname] = {
                "counts": {k: int((cls == k).sum()) for k in ("reversal", "stable", "tied")},
                "arms": R.summarize(o, cls),
            }
            if n == primary:
                bres[tname]["contrasts"] = {}
                for metric, klass in (("both", "reversal"), ("acc", "all"), ("regret", "all"), ("flip", "stable")):
                    bres[tname]["contrasts"][f"{metric}/{klass}"] = {}
                    for label, a, b in CONTRASTS:
                        if a in o and b in o:
                            bres[tname]["contrasts"][f"{metric}/{klass}"][f"{label}: {a} - {b}"] = R.contrasts(
                                o, cls, [(a, b)], metric, klass, int(cfg.seed), int(cfg.bootstrap_draws)
                            )[f"{a} - {b}"]
                rows[tname] = {
                    "cls": [c[0] for c in cls],
                    "oracle_diff_w": r3(Y[:, 0, 0] - Y[:, 1, 0]),
                    "oracle_diff_w2": r3(Y[:, 0, 1] - Y[:, 1, 1]),
                    "kind": [f"{q.kind[0]}{q.kind[1]}" for q in quads],
                    "arms": {a: {m: r3(g[m]) for m in ("both", "acc", "regret")} for a, g in o.items()},
                }
        out["budgets"][str(n)] = bres
        print(f"  done n={n} {time.time() - t0:.0f}s", flush=True)
    # reload check of a committed reader
    q, ws = tests["test_fresh"]
    q, ws = q[:500], ws[:500]
    m0 = readers.load_reader(str(root / "weights/match_dod_init0.pt"))
    again = readers.fit_neural(*features.cell_tensors(S["practice"][:primary], R.worlds_of(S["practice"][:primary], "match")), R.oracle_cells(S["practice"][:primary], R.worlds_of(S["practice"][:primary], "match")), "mean_dod", 0, int(cfg.neural.steps), float(cfg.neural.lr), wd=float(cfg.neural.wd))
    out["gates"]["reload_vs_retrain_max_pred_diff"] = float(np.abs(R.grid_predict(m0, q, ws) - R.grid_predict(again, q, ws)).max())
    out["gates"]["peak_rss_mb"] = R.mem_mb()
    out["seconds"] = time.time() - t0
    with gzip.open(root / "rows.json.gz", "wt") as f:
        json.dump(rows, f, separators=(",", ":"))
    return out


def followup(cfg, root):
    """Objective-versus-architecture grid on fresh roles: archs x DoD weights, matched data, same matched inits."""
    t0 = time.time()
    practice = R.build("followup_practice", W.PRACTICE_FAMILIES, cfg)
    test = R.build("followup_test", W.FRESH_FAMILIES, cfg)
    earlier = [R.build(n, W.PRACTICE_FAMILIES, cfg) for n in ("dev_in", "smoke_practice", "smoke_in", "practice", "test_in")]
    earlier += [R.build(n, W.FRESH_FAMILIES, cfg) for n in ("dev_fresh", "smoke_fresh", "test_fresh")]
    assert R.disjoint(practice, test, *earlier), "identity overlap with earlier roles"
    ledger_check(practice, 30)
    ws = R.worlds_of(practice, "match")
    Y = R.oracle_cells(practice, ws)
    J, Wv = features.cell_tensors(practice, ws)
    wt = R.worlds_of(test, "match")
    Yt = R.oracle_cells(test, wt)
    cls = R.classify(Yt)
    inits = int(cfg.inits)
    grades, init_both, hist = {}, {}, {}
    for arch in cfg.followup.archs:
        for lam in cfg.followup.lams:
            obj = "ordinary" if float(lam) == 0.0 else "mean_dod"
            ms = [readers.fit_neural(J, Wv, Y, obj, s, int(cfg.neural.steps), float(cfg.neural.lr), wd=float(cfg.neural.wd), arch=str(arch), lam=float(lam)) for s in range(inits)]
            gs = [R.grade(R.grid_predict(m, test, wt), Yt) for m in ms]
            name = f"{arch}/lam{lam:g}"
            grades[name] = R.avg(gs)
            init_both[name] = [float(g["both"][cls == "reversal"].mean()) for g in gs]
            hist[name] = [m.history[-1][1] / m.history[0][1] for m in ms]
            print(f"  {name} both={np.mean(init_both[name]):.3f} ({time.time() - t0:.0f}s)", flush=True)
    for c in (readers.Oracle(), readers.PublicSimulator()):
        grades[f"fixed/{c.name}"] = R.grade(R.comparator_predict(c, test, wt), Yt)
    arms = R.summarize({k: {**v, "init_both": init_both[k]} if k in init_both else v for k, v in grades.items()}, cls)
    cmp = {}
    mask = cls == "reversal"
    def diff(a, b):
        return grades[a]["both"][mask] - grades[b]["both"][mask]
    pairs = []
    for arch in cfg.followup.archs:
        for lam in cfg.followup.lams:
            if float(lam) > 0:
                pairs.append((f"{arch}/lam{lam:g}", f"{arch}/lam0"))
    pairs.append(("interaction/lam16", "interaction/lam4"))
    pairs.append(("late_fusion/lam16", "late_fusion/lam4"))
    for a, b in pairs:
        cmp[f"{a} - {b}"] = R.stats.paired(grades[a]["both"][mask], grades[b]["both"][mask], int(cfg.seed), int(cfg.bootstrap_draws))
    dod = lambda arch, lam: diff(f"{arch}/lam{lam}", f"{arch}/lam0")
    cmp["DiD: (interaction lam4 - ordinary) - (late_fusion lam4 - ordinary)"] = R.stats.paired(dod("interaction", "4"), dod("late_fusion", "4"), int(cfg.seed), int(cfg.bootstrap_draws))
    cmp["DiD: (interaction lam16 - ordinary) - (late_fusion lam16 - ordinary)"] = R.stats.paired(dod("interaction", "16"), dod("late_fusion", "16"), int(cfg.seed), int(cfg.bootstrap_draws))
    cmp["architecture at ordinary loss: interaction - late_fusion"] = R.stats.paired(grades["interaction/lam0"]["both"][mask], grades["late_fusion/lam0"]["both"][mask], int(cfg.seed), int(cfg.bootstrap_draws))
    out = {
        "counts": {k: int((cls == k).sum()) for k in ("reversal", "stable", "tied")},
        "arms": arms,
        "contrasts": cmp,
        "final_over_first_loss": hist,
        "peak_rss_mb": R.mem_mb(),
        "seconds": time.time() - t0,
    }
    with gzip.open(root / "followup_rows.json.gz", "wt") as fh:
        json.dump({"cls": [c[0] for c in cls], "arms": {a: {m: r3(g[m]) for m in ("both", "acc", "regret")} for a, g in grades.items()}}, fh, separators=(",", ":"))
    return out
