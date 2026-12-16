"""Render a graded result.json as Markdown counts, and pack compact portable rows.

Usage: python -m lab.world_pairs.report GRADE_DIR OUT_DIR [ARM ...]
Pseudocode:
    read result.json; for each stratum print k / n per arm: both-correct on reversals, all verified pairs both-correct,
    false reversals, small-change false flips, per-world accuracy, regret; then the contrasts with stream intervals
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

DEFAULT_ARMS = [
    "matched_centered_P24",
    "independent_centered_P24",
    "matched_ordinary_P24",
    "independent_ordinary_P24",
    "matched_action_only_P24",
    "script_best_P24",
    "expert0",
    "expert1",
    "expert2",
    "expert3",
    "prior1",
]


def fmt(x: dict, a: str) -> str:
    rev, stab = x["reversals"], x["stable"]
    ver = x["verified"]
    return (
        f"| {a} | {x['both_correct_reversals']:.0f} / {rev:.0f} | "
        f"{x['both_correct_reversals'] + x['stable_both_correct']:.0f} / {ver:.0f} | "
        f"{x['false_reversals']:.0f} / {stab:.0f} | {x['small_false_flips']:.0f} / {x['small_stable']:.0f} | "
        f"{x['world_correct']:.0f} / {x['world_decisions']:.0f} | {x['regret_sum'] / x['regret_worlds']:.4f} |"
    )


def render(result: dict, arms: list[str]) -> str:
    out = [
        f"Streams (independent units): {result['streams']}. Primary practice size: {result['primary_size']} slots.\n"
    ]
    for stratum, entry in result["strata"].items():
        out.append(f"## Stratum: {stratum}\n")
        out.append(
            "| arm | both right on reversals | both right on all verified pairs | false reversals / stable | "
            "false flips hi vs hi+25% / stable | per-world correct | mean regret |"
        )
        out.append("|---|---|---|---|---|---|---|")
        out += [fmt(entry["counts"][a], a) for a in arms if a in entry["counts"]]
        out.append("\n| contrast (both right on reversals) | difference | 95% stream interval | a | b |")
        out.append("|---|---|---|---|---|")
        for label, c in entry["contrasts"].items():
            r = c["both_correct_on_reversals"]
            out.append(
                f"| {label} ({c['arms'][0]} minus {c['arms'][1]}) | {r['difference']:+.4f} | "
                f"[{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | {r['a']:.4f} | {r['b']:.4f} |"
            )
        if entry.get("curve"):
            out.append(
                "\n| practice slots | matched minus independent centered | 95% interval | matched | independent |"
            )
            out.append("|---|---|---|---|---|")
            for size, r in entry["curve"].items():
                out.append(
                    f"| {size} | {r['difference']:+.4f} | [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | "
                    f"{r['a']:.4f} | {r['b']:.4f} |"
                )
        out.append("")
    if "tally_main_synthetic" in result:
        out.append(f"Main contrast pair tally (synthetic reversals): {result['tally_main_synthetic']}\n")
        if "swap" in result:
            out.append(f"Context swap on matched centered: {json.dumps(result['swap'])}\n")
    return "\n".join(out)


def main() -> None:
    grade, dest = Path(sys.argv[1]), Path(sys.argv[2])
    arms = sys.argv[3:] or DEFAULT_ARMS
    dest.mkdir(parents=True, exist_ok=True)
    result = json.loads((grade / "result.json").read_text())
    (dest / "tables.md").write_text(render(result, arms))
    for name in ("result.json", "rows.jsonl.gz"):
        shutil.copy(grade / name, dest / name)


if __name__ == "__main__":
    main()
