"""Worked demonstration of the portable paired route. Needs only NumPy and the standard library.

    python -m lab.portable_route.demo                 # everything
    python -m lab.portable_route.demo --part replay   # or: intervene, reader
    python -m lab.portable_route.demo --family 36     # intervene on one shipped family

Part 1 (replay)    FULL committed score replay: all 512 audit families x 6 renderings, from archived margins and
                   true SQLite costs. No activations are used; counts are checked against the committed result.json.
Part 2 (intervene) TRUE-STATE intervention on the 5 shipped families: real frozen layer-15 states are pushed through
                   the compiled weights, the opposite branch is forced, and the plan costs are re-measured with sqlite3.
                   This is a 5-family illustration chosen by a fixed rule, not new evidence.
Part 3 (reader)    The reusable reader on a new unbatched vector, with its input validation.

Exit status is non-zero if any check fails. Pipeline assumptions: README.md.
"""

from __future__ import annotations

import argparse
import platform
import sqlite3
import sys

import numpy as np

from . import INVERTED, STYLES, replay, subset, workload
from .reader import PortableRoute, ReaderError, stream_for_family, two_order_mean

TOL = 1e-7  # the committed run asserted compiled-vs-direct parity at this tolerance
PLAN = {"scan": "North", "index": "East"}
FAILURES: list[str] = []


def check(ok: bool, text: str) -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {text}")
    if not ok:
        FAILURES.append(text)


def part_replay(data: dict) -> None:
    print("\n== Part 1: FULL committed score replay (512 families x 6 renderings; no activations) ==")
    s, problems = replay.replay_addressing(data)
    check(not problems, "gate-and-values study: counts, regret, reversals, gate accuracy equal committed result.json")
    for p in problems:
        print("     ", p)
    e = s["eligible"]
    print(f"  families: {s['n']} = {e['strict_reversal']} strict reversals + {e['stable']} stable + {e['tied']} tied")
    fl = replay.fixes_and_losses(data["cost"], data["scores"], data["routes"])
    gate = s["gate_correct"]["switch"]
    print("  Optimal plans out of 512 per rendering (positive = the always-positive baseline, 'forced negative' = the")
    print(
        "  negative branch forced on every family). Fixes/losses: switch optimal where baseline is not / the reverse."
    )
    print(
        f"  {'style':9} {'gate right':>10} {'baseline':>8} {'switch':>6} {'fixes':>5} {'losses':>6} {'forced neg':>10} {'switch mean excess':>19}"
    )
    for j, st in enumerate(STYLES):
        r = fl[st]
        ex = s["arms"]["switch"]["regret"][st]
        print(
            f"  {st:9} {gate[j]:>10} {r['always_optimal']:>8} {r['switch_optimal']:>6} {r['switch_fixes']:>5} "
            f"{r['switch_losses']:>6} {r['forced_negative_optimal']:>10} {ex:>18.2%}"
        )
    sw, al = s["arms"]["switch"], s["arms"]["always"]
    check(
        fl["near"]["switch_optimal"] == 437 and al["optimal"]["near"] == 235,
        "near (violate): switch 437 vs baseline 235 (gate success)",
    )
    check(
        fl["benign"]["switch_losses"] == 36,
        "benign (satisfy): the switch loses 36 families the baseline had right (regression)",
    )
    check(
        gate[3] == 0,
        "far (different syntax): gate right on 0/512, it never fires; the switch equals the baseline there",
    )
    print(
        f"  Switch regret rows: near {sw['regret']['near']:.2%} vs baseline {al['regret']['near']:.2%}; "
        f"benign {sw['regret']['benign']:.2%} vs {al['regret']['benign']:.2%}"
    )
    t, problems = replay.replay_nearby(data)
    check(
        not problems,
        "sibling study (nearest-reader, gated, typed arms): by-arm counts and admissions equal committed result.json",
    )
    print(
        "  Sibling admission counts (gate accepts the style as familiar): "
        + ", ".join(f"{k} {v}" for k, v in t["accepted"].items())
    )
    print("  Not replayed: bootstrap intervals (they need the original statistics module).")


def selection(data):
    return replay.select_examples(data["cost"], data["scores"], data["routes"])


def part_intervene(data: dict, only_family: int | None) -> None:
    print("\n== Part 2: TRUE-STATE intervention on 5 shipped families (real frozen layer-15 states) ==")
    st = subset.load_states()
    prov = st["provenance"]
    print(
        f"  states: {prov['host']['name']} @ {prov['host']['revision'][:12]}, layer {prov['layer']}, last token, bf16, mean of both option orders"
    )
    print(
        f"  audit.pt sha256 {prov['audit_pt_sha256'][:16]}.., bank {prov['bank_sha256'][:16]}.., states.npz {prov['states_sha256'][:16]}.. (verified)"
    )
    chosen = selection(data)
    check(
        [e["family"] for e in chosen] == st["families"].tolist(),
        "shipped families equal the fixed selection rule applied to the committed results",
    )
    route = PortableRoute.from_npz(data["compiled"])
    c = replay.plan_costs(data["cost"])
    live = sqlite3.sqlite_version == workload.EXPECTED_SQLITE
    print(
        f"  SQLite {sqlite3.sqlite_version}: "
        + (
            "matches the committed run, tick counts must reproduce"
            if live
            else f"differs from {workload.EXPECTED_SQLITE}, tick counts are informational"
        )
    )
    worst = 0.0
    for i, e in enumerate(chosen):
        f = e["family"]
        if only_family is not None and f != only_family:
            continue
        w = data["tasks"]["audit"][f]
        print(
            f"\n  family {f} ({e['name']}, focus style {e['style']}): n={w['n']} rows, q={w['q']} runs, p={w['p']}%, seed {w['seed']}, stream {stream_for_family(f)}"
        )
        print(f"    rule: {e['rule']}")
        print(
            f"    {'style':9} {'label':8} {'gate':>10} {'fires':5} {'margin':>9} {'plan':5} {'forced+':>9} {'forced-':>9} {'opposite plan':13} {'true best':9} {'switch':6} {'opposite':8}"
        )
        for j, style in enumerate(STYLES):
            r = route.read(st["vectors"][i, j], stream_for_family(f))
            neg = route.read(st["vectors"][i, j], r.stream, force="negative")
            pos = route.read(st["vectors"][i, j], r.stream, force="positive")
            opp = pos if r.fires else neg  # the branch the switch did not choose
            m = int(INVERTED[j])
            best = "index" if c[f, m, 1] < c[f, m, 0] else "scan"
            tie = c[f, m, 0] == c[f, m, 1]
            ok = "tie" if tie else ("right" if r.plan == best else "WRONG")
            ok2 = "tie" if tie else ("right" if opp.plan == best else "WRONG")
            mark = "*" if style == e["style"] else " "
            print(
                f"   {mark}{style:9} {'inverted' if m else 'positive':8} {r.gate_score:>10.3f} {r.fires!s:5} {r.margin:>9.3f} {PLAN[r.plan]:5} "
                f"{r.margin_positive:>9.3f} {r.margin_negative:>9.3f} {PLAN[opp.plan]:13} {PLAN[best]:9} {ok:6} {ok2:8}"
            )
            forced = replay.forced_margins(data["scores"], data["routes"])
            diffs = (
                abs(r.margin - data["scores"]["switch"][f, j]),
                abs(r.margin_positive - forced["positive"][f, j]),
                abs(r.margin_negative - forced["negative"][f, j]),
                float(r.fires != bool(data["routes"]["switch"][f, j])),
            )
            worst = max(worst, *diffs)
        if live:
            ticks = [workload.measure(w["n"], w["q"], w["p"] if m == 0 else 100 - w["p"], w["seed"]) for m in (0, 1)]
            same = all(list(map(int, c[f, m])) == list(t) for m, t in enumerate(ticks))
            check(
                same,
                f"sqlite3 re-measure of true ticks (scan, index) positive {ticks[0]}, inverted {ticks[1]} equals committed cost.npz",
            )
    check(
        worst <= TOL,
        f"states -> reader margins, forced branches and gate decisions equal committed values (max difference {worst:.2e}, tolerance {TOL:.0e})",
    )
    print(
        "\n  'opposite' = plan when the branch the switch did NOT choose is forced (the intervention); it is the committed"
    )
    print(
        "  'inverted' arm. Forcing helps some families and hurts others; read the 'switch' and 'opposite' columns together."
    )


def part_reader(data: dict) -> None:
    print("\n== Part 3: reusable reader on new unbatched vectors ==")
    route = PortableRoute.from_npz(data["compiled"])
    st = subset.load_states()
    a, b = st["bits"][0, 2, 0], st["bits"][0, 2, 1]
    x = two_order_mean(subset.bf16_to_float64(a), subset.bf16_to_float64(b))
    r = route.read(x, stream=0)
    print(f"  read(vector[4096], stream=0) -> {r}")
    r2 = route.read(x, stream=0, force="positive")
    print(f"  forced positive -> branch {r2.branch}, margin {r2.margin:.3f}, plan {r2.plan}")
    bad = {
        "batched": np.zeros((2, 4096)),
        "short": np.zeros(10),
        "nan": np.full(4096, np.nan),
        "bool": np.zeros(4096, dtype=bool),
    }
    for name, v in bad.items():
        try:
            route.read(v, 0)
            check(False, f"{name} vector rejected")
        except ReaderError as err:
            check(True, f"{name} vector rejected: {err}")
    try:
        route.gate[0] = 1.0
        check(False, "weights are immutable")
    except ValueError:
        check(True, "weights are immutable (assignment raises)")
    print("  Streams are 32 separately fitted learners, not an ensemble; pick one stream per vector, never average.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=["all", "replay", "intervene", "reader"], default="all")
    ap.add_argument("--family", type=int, help="restrict part 2 to one shipped family")
    ap.add_argument("--root", help="directory holding lab/ (default: derived from this file)")
    args = ap.parse_args(argv)
    FAILURES.clear()
    print(
        f"portable paired route demo: python {platform.python_version()}, numpy {np.__version__}, sqlite {sqlite3.sqlite_version}"
    )
    data = replay.load_committed(args.root)
    if args.family is not None and args.family not in subset.load_states()["families"].tolist():
        raise SystemExit(f"family {args.family} is not shipped; shipped: {subset.load_states()['families'].tolist()}")
    if args.part in ("all", "replay"):
        part_replay(data)
    if args.part in ("all", "intervene"):
        part_intervene(data, args.family)
    if args.part in ("all", "reader"):
        part_reader(data)
    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else 'FAILED: ' + '; '.join(FAILURES)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
