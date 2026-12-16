"""Turn the ignored raw trial output into compact committed result files and a Markdown summary.

    python -m lab.neural_worlds.report [results_dir]

Reads ignored/neural_worlds/{trial.json,rows.json.gz,smoke.json,qualify.json}; writes result.json, rows.json.gz,
summary.md, gates.json and the tiny init-0 readers into the results directory. Pure formatting plus per-kind
breakdowns from the portable rows; no new training.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "ignored/neural_worlds"
OUT = ROOT / "lab/experiments/results/2026-12-16-neural-worlds-matched-reversals"
KEY_ARMS = [
    "neural/match_dod", "neural/match_ord", "neural/match_shuf", "neural/rand_ord", "neural/rand_dod", "neural/blind_match_dod",
    "bilinear/match_dod", "bilinear/match_ord", "bilinear/rand_ord", "main/match_dod", "cubic/match_dod", "cubic/match_ord", "cubic/rand_ord",
    "fixed/public_simulator", "fixed/structural_fit", "fixed/posted_formula", "fixed/max_value_routine", "fixed/min_resource_routine", "fixed/oracle",
]


def f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def arm_table(arms, counts, title):
    lines = [f"### {title}", "", f"Cases: {counts['reversal']} reversal pairs, {counts['stable']} stable pairs, {counts['tied']} ties excluded.", "",
             "| Arm | Reversal both-correct | Per-cell accuracy | Mean regret | False reversals (stable) | Init spread (min-max both) |", "|---|---:|---:|---:|---:|---|"]
    for a in KEY_ARMS:
        if a in arms:
            r = arms[a]
            sp = r.get("init_reversal_both")
            spread = f"{min(sp):.3f}-{max(sp):.3f}" if sp else "single fit"
            lines.append(f"| {a} | {f(r['reversal_both'])} | {f(r['all_acc'])} | {f(r['all_regret'], 2)} | {f(r['stable_false_reversal'])} | {spread} |")
    return lines


def contrast_table(c, title):
    lines = [f"### {title}", "", "| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |", "|---|---:|---:|---|---:|"]
    for k, v in c.items():
        lines.append(f"| {k} | {v['n']} | {v['mean_diff']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['better']} / {v['worse']} / {v['tied']} |")
    return lines


def by_kind(rows, tname, arms):
    r = rows[tname]
    kinds = np.array(r["kind"])
    rev = np.array(r["cls"]) == "r"
    base = sorted({k[:-1] for k in set(kinds[rev])})
    lines = [f"### {tname}: reversal both-correct by changed constraint", "", "| Arm | " + " | ".join(f"{b} (n={int((rev & np.array([k[:-1] == b for k in kinds])).sum())})" for b in base) + " |", "|---|" + "---:|" * len(base)]
    for a in arms:
        if a not in r["arms"]:
            continue
        v = np.array(r["arms"][a]["both"])
        cells = []
        for b in base:
            m = rev & np.array([k[:-1] == b for k in kinds])
            cells.append(f"{v[m].mean():.3f}")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return lines


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.mkdir(parents=True, exist_ok=True)
    t = json.loads((RAW / "trial.json").read_text())
    rows = json.load(gzip.open(RAW / "rows.json.gz", "rt"))
    primary = "1000"
    P = t["budgets"][primary]
    md = ["# Matched-world reversal learning: results", "",
          "Synthetic scheduling environment, CPU only, not an official benchmark. Protocol: [PROTOCOL.md](../../../neural_worlds/PROTOCOL.md). Independent unit: one test case (a pair of fresh batches with its worlds); five matched initializations are averaged inside each case before the paired bootstrap (10,000 whole-case draws, percentile 95%).", ""]
    sf = t["structural_fit"]
    md += [f"Structural fit recovered hidden surcharge h={[round(x, 2) for x in sf['h']]} and overrun kappa={sf['kappa']} (truth h=[0.2, -0.1, 0.15], kappa 1.5), fit MSE {sf['mse']:.2f}.", ""]
    for tname, label in (("test_fresh", "Fresh families (primary)"), ("test_in", "Practice families, fresh actions (secondary)")):
        md += arm_table(P[tname]["arms"], P[tname]["counts"], f"{label}: arms at 1000 practice quads")
        md.append("")
        md += contrast_table(P[tname]["contrasts"]["both/reversal"], f"{label}: paired contrasts, reversal both-correct")
        md.append("")
        md += contrast_table(P[tname]["contrasts"]["acc/all"], f"{label}: paired contrasts, per-cell accuracy on all non-tied cases")
        md.append("")
        md += contrast_table(P[tname]["contrasts"]["regret/all"], f"{label}: paired contrasts, regret (negative diff = A has less regret)")
        md.append("")
        md += contrast_table(P[tname]["contrasts"]["flip/stable"], f"{label}: paired contrasts, false reversals on stable pairs")
        md.append("")
        md += by_kind(rows, tname, [a for a in KEY_ARMS if a.startswith(("neural/match_dod", "neural/rand_ord", "neural/blind", "neural/match_shuf", "bilinear/match_dod", "fixed/public", "fixed/structural", "fixed/oracle"))])
        md.append("")
    md += ["### Learning curve: reversal both-correct on fresh-family test cases", "", "| Arm | " + " | ".join(t["budgets"]) + " |", "|---|" + "---:|" * len(t["budgets"])]
    for a in ("neural/match_dod", "neural/match_ord", "neural/rand_ord", "bilinear/match_dod", "bilinear/rand_ord", "main/match_dod", "cubic/match_dod", "cubic/rand_ord"):
        md.append(f"| {a} | " + " | ".join(f(t["budgets"][b]["test_fresh"]["arms"][a]["reversal_both"]) if a in t["budgets"][b]["test_fresh"]["arms"] else "n/a" for b in t["budgets"]) + " |")
    md.append("")
    md += ["Gates: " + json.dumps(t["gates"]), f"Run seconds: {t['seconds']:.0f}.", ""]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "result.json").write_text(json.dumps(t, indent=1))
    with gzip.open(out / "rows.json.gz", "wt") as fh:
        json.dump(rows, fh, separators=(",", ":"))
    gates = {"qualify": json.loads((RAW / "qualify.json").read_text()), "smoke": json.loads((RAW / "smoke.json").read_text())}
    (out / "gates.json").write_text(json.dumps(gates, indent=1))
    wdir = out / "weights"
    wdir.mkdir(exist_ok=True)
    for p in sorted((RAW / "weights").glob("*_init0.pt")):
        shutil.copy(p, wdir / p.name)
    print("wrote", out)


if __name__ == "__main__":
    main()
