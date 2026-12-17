"""Hydra entry for the outcome-only addressing spike. CPU only; see NOTES.md.

python lab/spikes/outcome-only-address/run.py archive=<dir with gpujob/farm_voice/capture>
"""

import hashlib
import json
import sys
from pathlib import Path

import hydra
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learn as L

REPO = HERE.parents[2]
RES = REPO / "lab/experiments/results"
CONTROLS = ("always_pos", "always_neg", "frozen", "best_const", "random", "direct_sign", "direct_cost", "oracle_sign")
GATES = ("gate_sign", "gate_cost")
GRID = {"paired": (1, 2, 4, 8), "disjoint": (1, 2, 4)}


def tracked():
    """Tracked inputs: frozen bank, stored scores, costs."""

    def ld(p):
        with np.load(p, allow_pickle=False) as z:
            return dict(z)

    a = RES / "2026-12-17-activation-addressing"
    bank = ld(a / "compiled.npz")
    cost = ld(RES / "2026-12-16-nearby-semantic-changes/cost.npz")["observations"][:, :, :2]
    return bank, ld(a / "scores.npz"), ld(a / "routes.npz"), cost


def archive_states(root):
    import torch  # only needed for the archive read

    src = Path(root) / "gpujob/farm_voice/capture"
    want = json.loads((src / "manifest.json").read_text())["files"]["audit.pt"]
    got = hashlib.sha256((src / "audit.pt").read_bytes()).hexdigest()
    if got != want:
        raise RuntimeError("audit.pt does not match the capture manifest")
    d = torch.load(src / "audit.pt", weights_only=True, map_location="cpu")
    return d["x"].double().numpy().reshape(-1, 6, 2, 4096).mean(2), got


def frozen_parity(x, bank, scores, routes):
    """The recomputed branches and original gate must equal the stored decisions. Fails loud."""
    pos, neg = L.branch_plans(x, bank["values"])
    flag = (x @ bank["gate"][:-1] + bank["gate"][-1]) > 0
    ok = {
        "gate_flags": bool(np.array_equal(flag, routes["switch"])),
        "positive_branch": bool(np.array_equal(pos, scores["always"] > 0)),
        "switch": bool(np.array_equal(np.where(flag, neg, pos), scores["switch"] > 0)),
        "typed_sign": bool(np.array_equal(np.where(L.SIGN[None], neg, pos), scores["oracle_gate"] > 0)),
    }
    if not all(ok.values()):
        raise RuntimeError(f"frozen parity failed {ok}")
    return pos, neg, flag, ok


def run(x, bank, scores, routes, cost, *, seed=0, draws=20):
    pos, neg, frozen, parity = frozen_parity(x, bank, scores, routes)
    tab = L.job_table(pos, neg, cost)
    fam_idx, blk_idx = L.boot_indices(len(x), len(x) // L.BLOCK)
    out = {"parity": parity, "composition": L.kind_counts(tab), "grids": {}}
    keep = {}
    for scheme in ("halves", "parity"):
        out["grids"][scheme] = {}
        for variant, ks in GRID.items():
            out["grids"][scheme][variant] = {}
            for k in ks:
                full = variant == "paired" and k == 8  # whole practice half: nothing left to draw
                plans, infos = [], []
                for d in range(1 if full else draws):
                    p, i = L.crossfit(x, tab, pos, neg, frozen, scheme=scheme, variant=variant, k=k, draw=d, seed=seed)
                    plans.append(p)
                    infos.append(i)
                by = {m: np.stack([p[m] for p in plans]) for m in L.METHODS}
                cell = {
                    "draws": len(plans),
                    "training": {
                        "folds_per_draw": infos[0]["folds"],
                        "jobs_per_fold": 2 * k,
                        "paired_families_per_fold": infos[0]["paired_families"] // infos[0]["folds"],
                        "kind_standard_near": np.mean([i["train_kind"] for i in infos], 0).tolist(),
                        "fallback_rate": {
                            m: float(np.mean([i["fallback"][m] for i in infos]) / infos[0]["folds"])
                            for m in infos[0]["fallback"]
                        },
                    },
                    "summary": {m: L.summarize(by[m], cost) for m in L.METHODS},
                    "branch_accuracy_informative": {m: L.gate_accuracy(by[m], tab, cost) for m in L.METHODS},
                }
                if scheme == "halves":
                    cell["contrasts"] = L.contrasts(by, cost, fam_idx, blk_idx, GATES, CONTROLS + ("best_branch",))
                    cell["gate_cost_vs_sign"] = L.paired_interval(
                        L.per_family(by["gate_cost"], cost)[1].mean(0)[:, list(L.NEW)].mean(1)
                        - L.per_family(by["gate_sign"], cost)[1].mean(0)[:, list(L.NEW)].mean(1),
                        fam_idx,
                        blk_idx,
                    )
                out["grids"][scheme][variant][str(k)] = cell
                if scheme == "halves" and variant == "paired" and k == 8:
                    keep = {m: by[m][0].astype(bool) for m in L.METHODS}
    return out, keep


@hydra.main(version_base="1.3", config_path=str(REPO / "configs"), config_name="outcome_only_address")
def main(cfg):
    x, sha = archive_states(cfg.archive)
    bank, scores, routes, cost = tracked()
    out, keep = run(x, bank, scores, routes, cost, seed=int(cfg.seed), draws=int(cfg.draws))
    out["meta"] = {
        "families": len(x),
        "styles": list(L.STYLES),
        "train_styles": [L.STYLES[j] for j in L.TRAIN],
        "new_styles": [L.STYLES[j] for j in L.NEW],
        "seed": int(cfg.seed),
        "draws": int(cfg.draws),
        "audit_sha256": sha,
        "bootstrap": {"n": L.N_BOOT, "seed": 0, "families": len(x), "blocks": len(x) // L.BLOCK},
        "retrospective": True,
    }
    dest = REPO / cfg.out
    (dest / "result.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    np.savez_compressed(dest / "choices.npz", **keep)
    print("wrote", dest / "result.json")


if __name__ == "__main__":
    main()
