"""Copy aggregate outputs of a run into the tracked spike folder and write readable tables (post-hoc reporting only).

    python -m lab.online_date.export ignored/online_date/main lab/spikes/one-pass-public/results
"""

import json
import shutil
import sys
from pathlib import Path

ARMS = ("fixed_first", "uniform_random", "context_free", "positive_only", "failure_aware", "baseline_pg",
        "epsilon_failure", "supervised", "ridge_privileged")
PRIVILEGED = ("supervised", "ridge_privileged")


def tables(r):
    s = r["summary"]
    P = r["config"]["prefixes"]
    lines = []
    for q in r["config"]["noise"]:
        lines += [f"\n### Unseen greedy acceptance, noise {q} (mean over 32 blocks; 95% block-bootstrap interval)\n",
                  "| arm | receipts per job | " + " | ".join(str(p) for p in P) + " |", "|---|---|" + "---|" * len(P)]
        for a in ARMS:
            cells = []
            for p in P:
                m = s["arms"][f"{a}|{q}|{p}"]
                cells.append(f"{100 * m['mean']:.1f} [{100 * m['ci'][0]:.1f}, {100 * m['ci'][1]:.1f}]")
            cost = {"fixed_first": 0, "uniform_random": 0}.get(a, 4 if a in PRIVILEGED else 1)
            lines.append(f"| {a} | {cost} | " + " | ".join(cells) + " |")
        lines += [f"\n### Paired contrasts, noise {q}, percentage points (block mean [95% interval]; blocks up/down of 32)\n",
                  "| contrast | " + " | ".join(str(p) for p in P) + " |", "|---|" + "---|" * len(P)]
        for name in ("C1_fixed", "C2_context_free", "C3_positive_only", "C4_baseline_pg", "C5_epsilon",
                     "C6a_supervised_gap", "C6b_ridge_gap"):
            cells = []
            for p in P:
                c = s["contrasts"][f"{name}|{q}|{p}"]
                cells.append(f"{100 * c['mean']:+.1f} [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}] {c['up']}/{c['down']}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        c = s["contrasts"][f"C7_prequential_vs_uniform|{q}|cumulative"]
        lines.append(f"\nC7 cumulative prequential reward minus uniform: {100 * c['mean']:+.2f} pp "
                     f"[{100 * c['ci'][0]:+.2f}, {100 * c['ci'][1]:+.2f}]")
        lines += [f"\n### Sensitivity of final-prefix acceptance to the frozen learning rate, noise {q} (reported, not selected)\n",
                  "| rule | x0.25 | frozen | x4 |", "|---|---|---|---|"]
        for a in ("positive_only", "failure_aware", "baseline_pg", "epsilon_failure", "supervised"):
            v = [s["arms"][f"{a}{x}|{q}|{P[-1]}"]["mean"] for x in ("@x0.25", "", "@x4.0")]
            lines.append(f"| {a} | " + " | ".join(f"{100 * x:.1f}" for x in v) + " |")
        lines += [f"\n### Prequential reward per window and exploration cost, noise {q} (pp)\n",
                  "| arm | " + " | ".join(f"w{i}" for i in range(len(P))) + " | cumulative |", "|---|" + "---|" * (len(P) + 1)]
        for a in ("positive_only", "failure_aware", "baseline_pg", "epsilon_failure", "supervised"):
            w = [s["prequential"][f"{a}|{q}|window{i}"] for i in range(len(P))]
            cells = [f"{100 * x['realized']:.1f} (cost {100 * x['exploration_cost']:+.1f})" for x in w]
            lines.append(f"| {a} | " + " | ".join(cells) + f" | {100 * s['prequential'][f'{a}|{q}|cumulative']['realized']:.1f} |")
    lines += ["\n### Test rows improved/regressed versus `fixed_first` at 1232 jobs, noise 0 (pairs of workspace x row; 394,240 each)\n",
              "| arm | improved | regressed | intents below 0.25 (of 77) | largest action share |", "|---|---|---|---|---|"]
    for a in ARMS[2:]:
        rows = s["audit_rows"][f"{a}|0.0|{P[-1]}"]
        fin = s["arms"][f"{a}|0.0|final_per_intent"]
        lines.append(f"| {a} | {rows['improved']} | {rows['regressed']} | {fin['intents_below_quarter']} | "
                     f"{s['arms'][f'{a}|0.0|{P[-1]}']['maxshare']:.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("result.json", "counts.npz"):
        shutil.copy(src / f, dst / f)
    (dst / "tables.md").write_text(tables(json.loads((src / "result.json").read_text())))
    print(sum(p.stat().st_size for p in dst.iterdir()), "bytes")
