"""Format result.json into summary.md (formatting only; no scoring). Usage: python -m lab.tool_worlds.summarize RESULT_DIR TITLE"""

import json
import sys
from pathlib import Path


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


def summarize(res: dict, title: str) -> str:
    prices = [repr(p) for p in res["prices"]]
    pol = res["policies"]
    L = [f"# {title}", ""]
    L.append(f"{res['files']} test files in {res['units']} whole groups; prices (bytes per KiB of decoder memory) {', '.join(prices)}; training prices {res['train_prices']}. Cost = (shipped bytes + price x decoder KiB) / (n + 1); `store` is exactly 1. Lower is better. Not an official benchmark. Raw timing is never used.")
    L += ["", "## Policies (mean normalized cost)", ""]
    rows = []
    for name, p in sorted(pol.items(), key=lambda kv: kv[1]["mean_norm"]):
        rows.append([name, f"{p['mean_norm']:.5f}", *[f"{p['by_price'][k]:.4f}" for k in prices], f"{p['regression_world_mean']:.5f}", p.get("optimal_pairs", "")])
    L += table(["policy", "mean", *prices, "price 0", f"optimal of {res['files'] * len(prices)}"], rows)
    L += ["", "## Paired comparisons (positive = treatment cheaper; 95% whole-group interval)", ""]
    rows = []
    for c in res["comparisons"]:
        rows.append([f"{c['treatment']} vs {c['control']}", f"{c['mean']:+.5f} [{c['ci'][0]:+.5f}, {c['ci'][1]:+.5f}]", c["verdict"], f"{c['wins']} / {c['losses']} / {c['ties']}", f"{c['regression_world_mean']:+.5f}"])
    L += table(["comparison", "saving", "interval", "wins / losses / ties (file x price)", "price-0 world"], rows)
    L += ["", "## Priced totals (sum of shipped bytes + price x KiB)", ""]
    keys = [k for k in ("oracle", "decomposed", "size_table", "decomposed_size", "price_only", "gap_world", "gap_world_scaled", "fixed_zlib_sized") if k in pol]
    L += table(["policy", *prices], [[k, *[f"{pol[k]['priced_total'][p]:,.0f}" for p in prices]] for k in keys if "priced_total" in pol[k]])
    rv = res["reversals"]
    L += ["", f"## Verified reversals: {rv['reversal_files']} of {rv['files']} files have no action optimal at both the lowest and highest price", ""]
    rows = []
    for name in sorted(rv["policies"], key=lambda k: -rv["policies"][k]["both_correct_on_reversals"]):
        v = rv["policies"][name]
        rows.append([name, f"{v['both_correct_on_reversals']} / {rv['reversal_files']}", f"{v['switches_on_reversals']} / {rv['reversal_files']}", f"{v['switches_on_stable']} / {v['stable_files']}"])
    L += table(["policy", "optimal at both ends", "switched action", "switched on stable files"], rows)
    L += ["", "## Families (mean normalized cost)", ""]
    cols = [k for k in ("oracle", "decomposed", "decomposed_size", "size_table", "price_only", "gap_world", "gap_world_scaled", "fixed_zlib_sized") if k in pol]
    L += table(["family", "files", "groups", "reversals", *cols], [[f, v["files"], v["groups"], v["reversal_files"], *[f"{v['mean_norm'][k]:.4f}" for k in cols]] for f, v in res["families"].items()])
    L += ["", "## Calibration budget (descriptive; first k calibration files by order hash)", ""]
    rows = []
    for k, v in sorted(res["budgets"].items(), key=lambda kv: (kv[0] == "full", int(kv[0]) if kv[0] != "full" else 0)):
        d = v.get("decomposed_vs_size_table")
        rows.append([k, f"{v.get('decomposed', float('nan')):.5f}", f"{v.get('size_table', float('nan')):.5f}", f"{d['mean']:+.5f} [{d['ci'][0]:+.5f}, {d['ci'][1]:+.5f}]" if d else ""])
    L += table(["files per action", "decomposed", "size_table", "decomposed vs size_table"], rows)
    L += ["", "## Oracle winner counts by price (" + ", ".join(res["actions"]) + ")", ""]
    L += table(["price", "counts"], [[k, v] for k, v in res["oracle_winner_counts"].items()])
    L += ["", "Gates: " + ", ".join(f"{k}={v}" for k, v in res["gates"].items()), ""]
    return "\n".join(L)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    (d / "summary.md").write_text(summarize(json.loads((d / "result.json").read_text()), sys.argv[2]) + "\n")
