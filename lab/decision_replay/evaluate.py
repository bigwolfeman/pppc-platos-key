"""Rebuild the ledger and score grid; planned paired comparisons use families, not rows."""

from collections import Counter
from dataclasses import asdict

from .protocol import BASELINE, SELECTORS, banks, contexts, heuristic, row_for, stream
from .scorer import digest


def evaluate(seed, count, stage, scorer):
    ledger, items = stream(seed, count)
    rows = []
    stores, selection = None, {}

    def score(queries):
        jobs = []
        for item in queries:
            arms = contexts(item, ledger, stores)
            if item.group == "past":
                expected = {"none", "forced"}
            elif item.variant == "later":
                expected = {"none", "forced", "stale", "automatic"}
            else:
                expected = set(BASELINE) | (set(SELECTORS) if stores else set())
            if set(arms) != expected:
                raise RuntimeError("missing or extra arm")
            for arm, (text, refs) in arms.items():
                if any((ref.split("/")[0] == item.project) == (arm == "wrong_twin") for ref in refs):
                    raise RuntimeError("scope violation")
                jobs.append((item, arm, refs, item.prompt(text)))
        scores = scorer([job[-1] for job in jobs])
        for item, arm, refs, p in jobs:
            rows.append(row_for(item, arm, refs, p, scores[p]))

    if stage not in ("selection", "transfer"):
        raise ValueError("only transfer and selection score audit decisions")
    if stage == "selection":
        score(i for i in items if i.group == "past")
        stores, stats = banks(ledger, rows, min(4, count - 1), seed)
        selected = {
            project: {arm: [r.key for r in records] for arm, records in arms.items()}
            for project, arms in stores.items()
        }
        selection = {
            "past": stats,
            "banks": selected,
            "overlap_with_uplift": {
                project: {a: len(set(arms["uplift"]) & set(arms[a])) for a in SELECTORS}
                for project, arms in selected.items()
            },
        }
    score(i for i in items if i.group != "past")
    if len(rows) != len({(r["id"], r["arm"]) for r in rows}):
        raise RuntimeError("duplicate decision")
    if selection:
        selection["ideal"] = ideal_diagnostics(rows, selection["banks"])
    return rows, selection


def preflight(seed, count):
    ledger, items = stream(seed, count)
    prefixes = {i.key: i.prompt("") for i in items}
    if len(set(prefixes.values())) != len(items):
        raise ValueError("overlapping prompts")
    prior = [i for i in items if i.group == "ordinary"]
    lexical = sum(i.success(heuristic(i)) for i in prior)
    # Twins give a context-blind rule at most one correct choice per ordinary pair.
    if lexical > len(prior) // 2:
        raise ValueError("a scope-blind policy beat the structural ceiling")
    probes = [i.prompt(text) for i in items for text, _ in contexts(i, ledger).values()]
    return {
        "families": count,
        "events": len(ledger),
        "groups": dict(Counter(i.group for i in items)),
        "lexical_action_only": [lexical, len(prior)],
        "max_baseline_chars": max(map(len, probes)),
        "manifest_hash": digest([[asdict(r) for r in ledger], prefixes, [i.gold() for i in items]]),
        "transfer_rows": count * (4 * len(BASELINE) + 8),
        "selection_rows_including_replay": count * (4 * (len(BASELINE) + len(SELECTORS)) + 16),
    }


def summarize(rows):
    from platokey.stats import paired_diff

    result = {}
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        by_arm = {
            a: sorted([r for r in subset if r["arm"] == a], key=lambda r: r["id"])
            for a in sorted({r["arm"] for r in subset})
        }
        ref = by_arm["none"]
        counts, contrasts = {}, {}
        for a, rs in by_arm.items():
            if [r["id"] for r in rs] != [r["id"] for r in ref]:
                raise ValueError("incomplete pairs")
            pairs = {(r["family"], r["id"].split("/")[-1]) for r in rs}
            by_pair = {key: [r for r in rs if (r["family"], r["id"].split("/")[-1]) == key] for key in pairs}
            if any(len(twins) != 2 for twins in by_pair.values()):
                raise ValueError("incomplete twins")
            counts[a] = {
                "both_twins": sum(all(r["ok"] for r in twins) for twins in by_pair.values()),
                "pairs": len(pairs),
                "correct": sum(r["ok"] for r in rs),
                "n": len(rs),
                "prompt_tokens": sum(r["tokens"] for r in rs),
                "position_counts": [sum(r["pred"] == i for r in rs) for i in range(3)],
                "family_hits": sum(
                    any(k.split("/")[:2] == [r["project"], r["family"]] for k in r["records"]) for r in rs
                ),
            }
        for a, b in [
            ("automatic", "none"),
            ("forced", "none"),
            ("forced", "wrong_twin"),
            ("forced", "automatic"),
            ("automatic", "raw"),
            ("automatic", "instructions"),
            ("forced", "instructions"),
            ("instructions", "none"),
            ("raw", "none"),
            ("recent", "none"),
            *[("ideal_uplift", "ideal_" + k) for k in SELECTORS if k != "uplift"],
            *[("ideal_" + k, k) for k in SELECTORS],
            *[("ideal_" + k, "none") for k in SELECTORS],
            ("automatic", "stale"),
            ("uplift", "recency"),
            ("uplift", "random"),
            ("uplift", "surprise"),
        ]:
            if a not in by_arm or b not in by_arm:
                continue
            x, y = [[r["ok"] for r in by_arm[k]] for k in [a, b]]
            fam = [r["family"] for r in ref]
            deltas = [u - v for u, v in zip(x, y, strict=True)]
            contrasts[f"{a}-{b}"] = {
                "gained": deltas.count(1),
                "lost": deltas.count(-1),
                "by_family": {f: sum(d for d, name in zip(deltas, fam) if name == f) for f in sorted(set(fam))},
                "paired": paired_diff(x, y, clusters=fam),
            }
        result[group] = {"arms": counts, "contrasts": contrasts}
    return result


def ideal_diagnostics(rows, selected):
    """Post-selection only. Replay retained exact rules, otherwise abstain. Never call a scorer."""
    from itertools import combinations

    from .protocol import PROJECTS

    out = {}
    for group in ("ordinary", "exception"):
        actual = [r for r in rows if r["group"] == group]
        table = {(r["id"], r["arm"]): r for r in actual}
        cases = sorted(r["id"] for r in actual if r["arm"] == "none")
        if not cases or len(table) != len(actual):
            raise ValueError("missing or duplicate diagnostic cases")
        derived, by_project = [], {}
        for key in cases:
            off, on = table[key, "none"], table[key, "forced"]
            project = off["project"]
            (rule,) = on["records"]
            if rule != f"{project}/{off['family']}/v1" or off["records"]:
                raise ValueError("wrong scope/version for ideal read")
            gain = by_project.setdefault(project, {})
            if rule in gain:
                raise ValueError("expected one decision per rule per group")
            gain[rule] = on["ok"] - off["ok"]
            for arm in SELECTORS:
                source = on if rule in selected[project][arm] else off
                derived.append(dict(source, arm="ideal_" + arm))
        # Under exact retrieval each action depends on membership of just one rule.
        # Convolve integer histograms instead of evaluating every pair of projects.
        counts = Counter({0: 1})
        for project in PROJECTS:
            gains = by_project[project]
            k = len(selected[project]["uplift"])
            for arm in SELECTORS:
                keys = selected[project][arm]
                if not 0 < k < len(gains) or len(keys) != k or len(set(keys)) != k or not set(keys) <= gains.keys():
                    raise ValueError("invalid bank capacity or scope")
            local = Counter(sum(vals) for vals in combinations(gains.values(), k))
            combined = Counter()
            for a, n in counts.items():
                for b, m in local.items():
                    combined[a + b] += n * m
            counts = combined
        report = summarize(actual + derived)[group]
        locked = report["arms"]["ideal_uplift"]["correct"] - report["arms"]["none"]["correct"]
        out[group] = {
            "arms": {k: v for k, v in report["arms"].items() if k.startswith("ideal_")},
            "contrasts": {k: v for k, v in report["contrasts"].items() if k.startswith("ideal_")},
            "uniform_banks": {
                "count": sum(counts.values()),
                "net_flips_vs_none": {str(k): v for k, v in counts.items()},
                "uplift_net": locked,
                "uplift_strict_wins": sum(v for k, v in counts.items() if k < locked),
                "ties": counts[locked],
                "uplift_strict_losses": sum(v for k, v in counts.items() if k > locked),
            },
        }
    return out
