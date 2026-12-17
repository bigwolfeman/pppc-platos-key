"""Pre-registered comparisons and the descriptive tables. usage: python -m lab.normalize.report <results dir>"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import stats as S

ARMS = ["rule_oracle", "menu_oracle", "frozen_e0", "best_constant", "gate_only", "decomposed", "decomposed_no_residual",
        "value_all", "direct_full", "direct_bandit", "typed_table", "kind_table", "source_id_table", "lexical_full",
        "shuffled_decomposed", "shuffled_value_all"]


def build(rows, budgets):
    t = S.table(rows)
    out = {"comparisons": {}, "curves": {}}
    for regime in sorted({r["regime"] for r in rows}):
        streams = sorted({r["stream"] for r in rows if r["regime"] == regime})
        for arm in ARMS:
            for B in [0] + list(budgets):
                if (regime, arm, B, streams[0]) in t:
                    out["curves"][f"{regime}|{arm}|{B}"] = {
                        m: round(S.mean_rate(t, regime, arm, B, m, streams), 4) for m in S.METRICS}
    return t, out


def comparisons(t, rows, budgets):
    """Main and secondary comparisons named in the three planned experiments."""
    res = {}
    have = {(r["regime"], r["arm"], r["B"]) for r in rows}
    streams = {reg: sorted({r["stream"] for r in rows if r["regime"] == reg}) for reg in {r["regime"] for r in rows}}
    mid, hi, lo = 256, 512, 128
    top = max(budgets)
    spec = {
        "E1 main: gate_only - direct_full, inherited, B=256": ("inherited", "gate_only", mid, "direct_full", mid, "rate"),
        "E1 gap at B=128": ("inherited", "gate_only", lo, "direct_full", lo, "rate"),
        "E1 gap at B=1024": ("inherited", "gate_only", top, "direct_full", top, "rate"),
        "E1 typed direct_full - lexical_full, inherited, B=1024": ("inherited", "direct_full", top, "lexical_full", top, "rate"),
        "E2 main: decomposed - gate_only, novel, B=512": ("novel", "decomposed", hi, "gate_only", hi, "rate"),
        "E2 decomposed - menu_oracle, novel, B=1024": ("novel", "decomposed", top, "menu_oracle", 0, "rate"),
        "E2 all-fail stratum decomposed - gate_only, novel, B=512": ("novel", "decomposed", hi, "gate_only", hi, "af_rate"),
        "E3 main: false change decomposed - value_all, novel, B=512": ("novel", "decomposed", hi, "value_all", hi, "false_change"),
        "E3 rate decomposed - value_all, novel, B=512": ("novel", "decomposed", hi, "value_all", hi, "rate"),
        "E3 false change decomposed - value_all, inherited, B=512": ("inherited", "decomposed", hi, "value_all", hi, "false_change"),
        "E3 rate decomposed - value_all, inherited, B=512": ("inherited", "decomposed", hi, "value_all", hi, "rate"),
        "gate shuffled_decomposed - frozen_e0, novel, B=512": ("novel", "shuffled_decomposed", hi, "frozen_e0", 0, "rate"),
        "gate shuffled_value_all - frozen_e0, novel, B=512": ("novel", "shuffled_value_all", hi, "frozen_e0", 0, "rate"),
        "gate shuffled_decomposed - frozen_e0, inherited, B=512": ("inherited", "shuffled_decomposed", hi, "frozen_e0", 0, "rate"),
        "gate shuffled_value_all - frozen_e0, inherited, B=512": ("inherited", "shuffled_value_all", hi, "frozen_e0", 0, "rate"),
        "explore decomposed - residual off, novel, B=512": ("novel", "decomposed", hi, "decomposed_no_residual", hi, "rate"),
        "explore decomposed - typed_table, novel, B=512": ("novel", "decomposed", hi, "typed_table", hi, "rate"),
        "explore gate_only - typed_table, inherited, B=512": ("inherited", "gate_only", hi, "typed_table", hi, "rate"),
        "explore direct_full - typed_table, novel, B=512": ("novel", "direct_full", hi, "typed_table", hi, "rate"),
        "explore decomposed - frozen_e0, novel, B=512": ("novel", "decomposed", hi, "frozen_e0", 0, "rate"),
        "explore gate_only - frozen_e0, inherited, B=512": ("inherited", "gate_only", hi, "frozen_e0", 0, "rate"),
        "explore source_id_table - frozen_e0, novel, B=512": ("novel", "source_id_table", hi, "frozen_e0", 0, "rate"),
        "explore decomposed pairs - value_all pairs, novel, B=512": ("novel", "decomposed", hi, "value_all", hi, "pair_rate"),
    }
    for name, (reg, a, Ba, b, Bb, m) in spec.items():
        if (reg, a, Ba) in have and (reg, b, Bb) in have:
            res[name] = S.paired(t, reg, a, Ba, b, Bb, m, streams[reg])
    # gap shape: (gate - direct) at 1024 minus at 128, per stream
    if ("inherited", "gate_only", lo) in have and ("inherited", "gate_only", top) in have:
        st = streams["inherited"]
        g = (S.vec(t, "inherited", "gate_only", top, "rate", st) - S.vec(t, "inherited", "direct_full", top, "rate", st)) - (
            S.vec(t, "inherited", "gate_only", lo, "rate", st) - S.vec(t, "inherited", "direct_full", lo, "rate", st))
        m, l, h = S.boot_ci(g)
        res["E1 gap(1024) - gap(128), inherited"] = {"mean": m, "lo": l, "hi": h, "k_pos": int((g > 0).sum()),
                                                      "k_neg": int((g < 0).sum()), "n": len(g)}
    return res


def main(path):
    d = Path(path)
    rows = S.load(d / "per_stream.jsonl")
    budgets = sorted({r["B"] for r in rows if r["B"]})
    t, out = build(rows, budgets)
    out["comparisons"] = comparisons(t, rows, budgets)
    (d / "summary.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    lines = [f"# Summary of {d.name}", "", "Mean over streams of the test receipt rate (all 384 fresh-source records).", ""]
    for regime in sorted({r["regime"] for r in rows}):
        n = len({r["stream"] for r in rows if r["regime"] == regime})
        lines += [f"## {regime} ({n} streams)", "", "| arm | " + " | ".join(f"B={b}" for b in budgets) + " |",
                  "|---|" + "---|" * len(budgets)]
        for arm in ARMS:
            vals = []
            for B in budgets:
                v = out["curves"].get(f"{regime}|{arm}|{B}") or out["curves"].get(f"{regime}|{arm}|0")
                vals.append("" if v is None or (B != 512 and arm.startswith("shuffled")) else f"{v['rate']:.3f}")
            if any(vals):
                lines.append(f"| {arm} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += ["## Paired comparisons (stream-level, bootstrap 95%)", ""]
    for name, p in out["comparisons"].items():
        if "a" in p:
            lines.append(f"- **{name}**: {S.fmt(p)}")
        else:
            lines.append(f"- **{name}**: {p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}], positive in {p['k_pos']}/{p['n']}")
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
