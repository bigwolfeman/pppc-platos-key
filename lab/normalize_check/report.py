"""Stream-level paired statistics and the summary. The stream is the unit; records are never resampled.

Inference is filed only when every gate passed; otherwise a QUARANTINE note is written and no contrast is computed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KINDS = ("date", "week", "amount", "count")
ARMS = ["frozen_e0", "random_expert", "random_valid", "gate_only", "decomposed_no_residual", "decomposed",
        "value_all", "direct_full", "direct_bandit", "typed_table", "kind_table", "source_id_table",
        "null_decomposed", "null_value_all", "rule_oracle", "menu_oracle", "best_constant"]
FREE = {"frozen_e0", "random_expert", "random_valid", "rule_oracle", "menu_oracle", "best_constant"}
GATES = ["g1_oracle_roundtrip", "g2_public_view", "g3_split", "g4_budget", "g5a_null_and_reward_free_invariant",
         "g5c_positive_control_logs_respond", "g8_test_isolation", "g6_provenance", "g7_seeds"]


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


class Table:
    def __init__(self, rows):
        self.t = {(r["regime"], r["arm"], r["B"], r["stream"]): r for r in rows}
        self.streams = sorted({r["stream"] for r in rows})

    def row(self, regime, arm, B, s):
        return self.t[(regime, arm, 0 if arm in FREE else B, s)]

    def vec(self, regime, arm, B, num="ok", den="n"):
        out = []
        for s in self.streams:
            r = self.row(regime, arm, B, s)
            out.append(r[num] / r[den] if r[den] else np.nan)
        return np.array(out)

    def total(self, regime, arm, B, key):
        return sum(self.row(regime, arm, B, s)[key] for s in self.streams)


def boot(d, reps=10000, seed=0):
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(reps, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), int((d > 0).sum()), \
        int((d < 0).sum()), int(len(d))


def contrast(t, regime, a, Ba, b, Bb, num="ok", den="n"):
    mean, lo, hi, kp, kn, n = boot(t.vec(regime, a, Ba, num, den) - t.vec(regime, b, Bb, num, den))
    return {"regime": regime, "a": a, "Ba": Ba, "b": b, "Bb": Bb, "metric": f"{num}/{den}", "mean": mean, "lo": lo,
            "hi": hi, "k_pos": kp, "k_neg": kn, "n": n}


def fmt(c):
    return (f"{c['a']}@{c['Ba']} − {c['b']}@{c['Bb']} [{c['regime']}, {c['metric']}]: {c['mean']:+.4f} "
            f"[{c['lo']:+.4f}, {c['hi']:+.4f}], + in {c['k_pos']}/{c['n']}, − in {c['k_neg']}/{c['n']}")


def verdict_inputs(t, B=512):
    ca = contrast(t, "novel", "decomposed", B, "gate_only", B)
    cb = contrast(t, "novel", "decomposed", B, "null_decomposed", B)
    c2 = contrast(t, "inherited", "decomposed", B, "gate_only", B)
    c3 = contrast(t, "novel", "null_decomposed", B, "frozen_e0", B)
    main = "supported" if ca["lo"] > 0 and cb["lo"] > 0 else \
        "not supported" if ca["hi"] <= 0 or (ca["lo"] > 0 and cb["lo"] <= 0) else "can't tell"
    return {"a": ca, "b": cb, "inherited_a": c2, "null_vs_e0": c3,
            "pred2_holds": c2["lo"] <= 0, "pred3_holds": c3["lo"] > 0, "main_word": main}


def main(out: Path):
    out = Path(out)
    rows, diag = load(out / "per_stream.jsonl"), load(out / "diag.jsonl")
    gates = json.loads((out / "gates.json").read_text())
    failed = [g for g in GATES if not gates["all"].get(g)]
    lines = ["# Summary (generated)", ""]
    if failed:
        (out / "QUARANTINE.md").write_text(f"Gates failed: {failed}. No contrast computed; no verdict.\n")
        lines += [f"**QUARANTINED.** Failed gates: {failed}. No inferential tables."]
        (out / "summary.md").write_text("\n".join(lines) + "\n")
        return
    t = Table(rows)
    budgets = sorted({r["B"] for r in rows if r["B"]})
    regimes = [g for g in ("inherited", "novel") if any(r["regime"] == g for r in rows)]
    res = {"gates": gates["all"], "budgets": budgets, "n_streams": len(t.streams)}
    if 512 in budgets and len(regimes) == 2:
        res["registered"] = verdict_inputs(t)
        lines += ["## Registered contrasts (B=512, paired stream bootstrap 95%)", ""]
        for k in ("a", "b", "inherited_a", "null_vs_e0"):
            lines.append(f"- {k}: {fmt(res['registered'][k])}")
        lines += [f"- inherited difference not above zero (prediction 2): {res['registered']['pred2_holds']}",
                  f"- novel null above frozen E0 (prediction 3): {res['registered']['pred3_holds']}",
                  f"- main verdict word by the pre-set rule: **{res['registered']['main_word']}**", ""]
    res["arms"], res["curve"], res["kinds"], res["vs_gate"] = {}, {}, {}, {}
    for reg in regimes:
        lines += [f"## {reg}: mean test receipt rate per arm (32-stream mean) and paired difference vs gate only at the same B", "",
                  "| arm | " + " | ".join(f"B={b}" for b in budgets) + " |", "|---|" + "---|" * len(budgets)]
        for arm in ARMS:
            cells = []
            for b in budgets:
                if arm.startswith("null") and b not in budgets:
                    cells.append("-")
                    continue
                v = t.vec(reg, arm, b)
                m = float(np.nanmean(v))
                res["arms"][f"{reg}|{arm}|{b}"] = m
                if arm in ("gate_only",) or arm in FREE:
                    cells.append(f"{m:.3f}")
                else:
                    c = contrast(t, reg, arm, b, "gate_only", b)
                    res["vs_gate"][f"{reg}|{arm}|{b}"] = c
                    cells.append(f"{m:.3f} ({c['mean']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}])")
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Budget curve: decomposed − gate only (exploratory except B=512)", ""]
    for reg in regimes:
        for b in budgets:
            c = contrast(t, reg, "decomposed", b, "gate_only", b)
            res["curve"][f"{reg}|{b}"] = c
            lines.append(f"- {fmt(c)}")
    if 512 not in budgets:
        (out / "summary.json").write_text(json.dumps(res, indent=1, sort_keys=True))
        (out / "summary.md").write_text("\n".join(lines) + "\n")
        return
    lines += ["", "## Strata, off-menu writes and false changes at B=512 (pooled counts over streams; exploratory)", "",
              "| regime | arm | all-fail ok/n | address ok/n | e0-ok ok/n | false changes | off-menu ok/n | total ok/n |",
              "|---|---|---|---|---|---|---|---|"]
    for reg in regimes:
        for arm in ARMS:
            g = lambda k: t.total(reg, arm, 512, k)  # noqa: E731
            lines.append(f"| {reg} | {arm} | {g('af_ok')}/{g('af_n')} | {g('ad_ok')}/{g('ad_n')} | {g('e0_ok')}/{g('e0_n')} | "
                         f"{g('fc')} | {g('off_ok')}/{g('off_n')} | {g('ok')}/{g('n')} |")
    lines += ["", "## Per kind at B=512 (pooled ok/n over streams)", "", "| regime | arm | " + " | ".join(KINDS) + " |",
              "|---|---|" + "---|" * len(KINDS)]
    for reg in regimes:
        for arm in ("frozen_e0", "gate_only", "decomposed", "decomposed_no_residual", "value_all", "direct_full",
                    "typed_table", "null_decomposed", "menu_oracle"):
            cells = [f"{t.total(reg, arm, 512, k + '_ok')}/{t.total(reg, arm, 512, k + '_n')}" for k in KINDS]
            lines.append(f"| {reg} | {arm} | " + " | ".join(cells) + " |")
    lines += ["", "## Coverage by old experts (test records, summed over streams; not assumed to partition)", ""]
    for reg in regimes:
        c = {k: sum(d[k] for d in diag if d["regime"] == reg and d["B"] == min(budgets))
             for k in ("test_n", "test_e0_n", "test_ad_n", "test_af_n")}
        res.setdefault("coverage", {})[reg] = c
        lines.append(f"- {reg}: n={c['test_n']}, E0 correct {c['test_e0_n']}, address {c['test_ad_n']}, no expert correct {c['test_af_n']}")
    lines += ["", "## Practice logs at B=512 (summed over streams)", ""]
    for reg in regimes:
        d5 = [d for d in diag if d["regime"] == reg and d["B"] == 512]
        s = {k: sum(d[k] for d in d5) for k in ("dec_records", "dec_all_fail", "gate_records", "full_records",
                                               "bandit_records", "dec_accept", "null_accept", "null_true_accept")}
        res.setdefault("logs512", {})[reg] = s
        lines.append(f"- {reg}: {s}")
    (out / "summary.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
