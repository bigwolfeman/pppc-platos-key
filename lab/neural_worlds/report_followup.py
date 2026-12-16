"""Format the objective-versus-architecture follow-up. python -m lab.neural_worlds.report_followup"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "ignored/neural_worlds"
OUT = ROOT / "lab/experiments/results/2026-12-16-neural-worlds-objective-versus-architecture"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = json.loads((RAW / "followup.json").read_text())
    c = t["counts"]
    md = ["# Objective versus architecture bias: results", "",
          f"Fresh-family test cases: {c['reversal']} reversal pairs, {c['stable']} stable pairs, {c['tied']} ties. Five matched initializations averaged inside each case; paired whole-case bootstrap (10,000 draws, percentile 95%). Protocol: [experiment](../../refuted/2026-12-16-neural-worlds-objective-versus-architecture.md).", "",
          "| Arm (architecture / DoD weight) | Reversal both-correct | Init range | All-cell accuracy | Regret | False reversals | Final/first train loss (mean) |", "|---|---:|---|---:|---:|---:|---:|"]
    for k, v in t["arms"].items():
        sp = v.get("init_reversal_both")
        rng = f"{min(sp):.3f}-{max(sp):.3f}" if sp else "single fit"
        loss = t["final_over_first_loss"].get(k)
        md.append(f"| {k} | {v['reversal_both']:.3f} | {rng} | {v['all_acc']:.3f} | {v['all_regret']:.2f} | {v['stable_false_reversal']:.3f} | {sum(loss) / len(loss):.3f} |" if loss else f"| {k} | {v['reversal_both']:.3f} | {rng} | {v['all_acc']:.3f} | {v['all_regret']:.2f} | {v['stable_false_reversal']:.3f} | n/a |")
    md += ["", "| Contrast | n cases | Mean diff | 95% interval | better / worse / tied |", "|---|---:|---:|---|---:|"]
    for k, v in t["contrasts"].items():
        md.append(f"| {k} | {v['n']} | {v['mean_diff']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['better']} / {v['worse']} / {v['tied']} |")
    md += ["", f"Peak memory {t['peak_rss_mb']:.0f} MB, {t['seconds']:.0f} s."]
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    (OUT / "result.json").write_text(json.dumps(t, indent=1))
    shutil.copy(RAW / "followup_rows.json.gz", OUT / "rows.json.gz")
    (OUT / "README.md").write_text("# Objective versus architecture: result files\n\n`summary.md` tables, `result.json` all numbers, `rows.json.gz` portable per-case rows (class and per-arm both-correct, accuracy, regret averaged over initializations). Produced by `execute.sh followup` then `python -m lab.neural_worlds.report_followup`.\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
