"""Priced compression choice: prepare, calibrate, choose, grade, report. Plain Python; key=value overrides.

Pseudocode:
    prepare:    verify archives, pick files by family rules, write manifest (digests, groups, sizes)
    calibrate:  encode and decode every calibration file with all six actions; record bytes, KiB, features
    choose:     fit every chooser on calibration rows only; read test bytes for FEATURES ONLY (no encoder);
                write one action per (policy, test price, file); seal with a digest
    grade:      verify the seal, then encode and decode every test file with all six actions, score picks
    report:     write the portable rows, result.json and summary.md
Each stage runs in its own process and refuses to start without the previous receipt's digest.
Protocol: lab/tool_worlds/PROTOCOL.md. Not an official benchmark.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import yaml

from lab.tool_worlds import corpus, policies
from lab.tool_worlds.actions import ACTIONS, measure
from lab.tool_worlds.features import features
from lab.tool_worlds.policies import TEST_PRICES, TRAIN_PRICES, Data, cost
from lab.tool_worlds.stats import group_interval, verdict

HERE = Path(__file__).resolve().parents[2]
STAGES = ("prepare", "calibrate", "choose", "grade", "report")
PAIRS = (
    ("decomposed", "size_table"),
    ("decomposed", "price_only"),
    ("decomposed", "freq_table"),
    ("decomposed", "decomposed_perm"),
    ("decomposed", "decomposed_size"),
    ("decomposed", "gap_world"),
    ("decomposed", "fixed_zlib_sized"),
    ("gap_world", "size_table"),
    ("gap_world_scaled", "gap_world"),
    ("gap_world_scaled", "size_table"),
    ("decomposed", "gap_world_scaled"),
    ("size_table", "price_only"),
    ("size_table", "freq_table"),
)
KEY = ("decomposed", "decomposed_size", "size_table", "gap_world", "gap_world_scaled", "price_only")


def jdump(obj) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(obj) -> str:
    return hashlib.sha256(jdump(obj).encode()).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_gz(path: Path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write_gz(path: Path, obj):
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(jdump(obj).encode())


def load_config(argv):
    cfg = yaml.safe_load((HERE / "configs/tool_worlds.yaml").read_text())
    for item in argv:
        if "=" not in item:
            raise SystemExit(f"override must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        if key not in cfg:
            raise SystemExit(f"unknown key {key!r}")
        cfg[key] = yaml.safe_load(value)
    if cfg["mode"] not in corpus.FAMILIES or cfg["stage"] not in STAGES:
        raise SystemExit("bad mode or stage")
    return cfg


def stream_bytes(archives: Path, rows: list):
    """Yield (row, bytes) in archive order for the manifest rows, verifying each digest."""
    want = {}
    for r in rows:
        want[r["path"]] = r
    got = 0
    for filename, pin in corpus.DIST.items():
        path = archives / filename
        if file_sha(path) != pin:
            raise ValueError(f"wrong archive {filename}")
        with tarfile.open(path, "r|*") as t:
            for m in t:
                if not m.isfile():
                    continue
                rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
                r = want.get(rel)
                if r is None or corpus.classify(m.name) is None:
                    continue
                data = t.extractfile(m).read()
                if corpus.sha(data) != r["id"]:
                    raise ValueError(f"digest changed for {r['id']}")
                got += 1
                yield r, data
    if got != len(rows):
        raise ValueError(f"expected {len(rows)} files, found {got}")


def receipt(base: Path, stage: str, **fields):
    obj = {"stage": stage, "passed": True, **fields}
    (base / f"{stage}.receipt.json").write_text(jdump(obj) + "\n")
    return digest(obj)


def read_receipt(base: Path, stage: str):
    obj = json.loads((base / f"{stage}.receipt.json").read_text())
    if not obj.get("passed"):
        raise ValueError(f"stage {stage} did not pass")
    return obj


# ---------------------------------------------------------------- stages


def stage_prepare(cfg, base):
    rows, bank, report = corpus.prepare(Path(cfg["archives"]), cfg["mode"], cfg["caps"][cfg["mode"]], HERE / cfg["results"])
    cal = {r["id"] for r in rows if r["role"] == "calibrate"}
    tst = {r["id"] for r in rows if r["role"] == "test"}
    gcal = {r["group"] for r in rows if r["role"] == "calibrate"}
    gtst = {r["group"] for r in rows if r["role"] == "test"}
    if cal & tst or gcal & gtst:
        raise ValueError("calibration and test overlap in digests or groups")
    if cfg["mode"] == "followup":
        trial = read_gz(HERE / cfg["results"] / "2026-12-16-tool-worlds-trial" / "manifest.json.gz")
        if cal != {r["id"] for r in trial if r["role"] == "calibrate"}:
            raise ValueError("follow-up calibration files differ from the sealed trial calibration files")
        if tst & {r["id"] for r in trial}:
            raise ValueError("follow-up test files were already used in the trial")
    rows.sort(key=lambda r: (r["role"], r["order"]))
    (base / "manifest.raw.json").write_text(jdump(rows))
    public = [{k: v for k, v in r.items() if k != "path"} for r in rows]
    write_gz(base / "manifest.json.gz", public)
    receipt(base, "prepare", mode=cfg["mode"], report=report, manifest=digest(public), files=len(rows))
    print(json.dumps(report, indent=1))


def stage_calibrate(cfg, base):
    prep = read_receipt(base, "prepare")
    rows = [r for r in json.loads((base / "manifest.raw.json").read_text()) if r["role"] == "calibrate"]
    if digest([{k: v for k, v in r.items() if k != "path"} for r in json.loads((base / "manifest.raw.json").read_text())]) != prep["manifest"]:
        raise ValueError("manifest changed since prepare")
    out = []
    for r, data in stream_bytes(Path(cfg["archives"]), rows):
        out.append({"id": r["id"], "group": r["group"], "family": r["family"], "n": len(data), "order": r["order"], **measure(data), "x": features(data).tolist()})
    out.sort(key=lambda r: r["order"])
    write_gz(base / "calibrate.json.gz", out)
    receipt(base, "calibrate", prepare=digest(prep), outcomes=file_sha(base / "calibrate.json.gz"), files=len(out))


def to_data(rows) -> Data:
    return Data(
        np.array([r["n"] for r in rows], float),
        np.array([r["b"] for r in rows], float),
        np.array([r["m"] for r in rows], float),
        np.array([r["x"] for r in rows], float),
        [r["group"] for r in rows],
    )


def stage_choose(cfg, base):
    prev = read_receipt(base, "calibrate")
    if file_sha(base / "calibrate.json.gz") != prev["outcomes"]:
        raise ValueError("calibration outcomes changed")
    cal = read_gz(base / "calibrate.json.gz")
    manifest = json.loads((base / "manifest.raw.json").read_text())
    test = [r for r in manifest if r["role"] == "test"]
    feats = {}
    for r, data in stream_bytes(Path(cfg["archives"]), test):
        feats[r["id"]] = features(data)  # bytes are read for features only; no encoder is called
    test.sort(key=lambda r: r["order"])
    X = np.array([feats[r["id"]] for r in test])
    n = np.array([r["n"] for r in test], float)
    prices = list(policies.PRICES[cfg["mode"]]) + [policies.REGRESSION_PRICE]
    picks = {}
    for k in list(cfg["budgets"]) + ["full"]:
        part = cal if k == "full" else cal[: int(k)]
        if k != "full" and int(k) >= len(cal):
            continue
        D = to_data(part)
        for name, chooser in policies.build(D, cfg["seed"], extra=cfg["mode"] == "followup").items():
            picks[f"{name}|{k}"] = {repr(r): chooser.pick(X, n, r).tolist() for r in prices}
    write_gz(base / "picks.json.gz", {"ids": [r["id"] for r in test], "picks": picks})
    receipt(base, "choose", calibrate=digest(prev), picks=file_sha(base / "picks.json.gz"), files=len(test))


def stage_grade(cfg, base):
    prev = read_receipt(base, "choose")
    if file_sha(base / "picks.json.gz") != prev["picks"]:
        raise ValueError("picks changed after sealing")
    sealed = read_gz(base / "picks.json.gz")
    manifest = {r["id"]: r for r in json.loads((base / "manifest.raw.json").read_text())}
    test = [r for r in manifest.values() if r["role"] == "test"]
    out = {}
    for r, data in stream_bytes(Path(cfg["archives"]), test):
        out[r["id"]] = {"id": r["id"], "group": r["group"], "family": r["family"], "n": len(data), **measure(data)}
    rows = [out[i] for i in sealed["ids"]]
    write_gz(base / "graded.json.gz", rows)
    res = analyze(rows, sealed["picks"], policies.PRICES[cfg["mode"]])
    (base / "result.json").write_text(jdump(res))
    receipt(base, "grade", choose=digest(prev), graded=file_sha(base / "graded.json.gz"), result=digest(res), files=len(rows))
    print(render(res))


# ---------------------------------------------------------------- analysis


def _picked(D, picks, r):
    return cost(D, r)[np.arange(len(D)), np.asarray(picks, int)]


def _opt(D, r):
    c = cost(D, r)
    return c <= c.min(1, keepdims=True) + 1e-12


def analyze(rows, picks, test_prices=TEST_PRICES):
    """Pure scoring of graded rows against sealed picks (also used by tests on fabricated rows)."""
    D = Data(
        np.array([r["n"] for r in rows], float),
        np.array([r["b"] for r in rows], float),
        np.array([r["m"] for r in rows], float),
        np.zeros((len(rows), 1)),
        [r["group"] for r in rows],
    )
    N = len(D)
    prices = list(test_prices)
    if not np.allclose(cost(D, 1.0)[:, 0], 1.0):
        raise ValueError("store must cost exactly the input length plus one byte")
    full = {k.split("|")[0]: v for k, v in picks.items() if k.endswith("|full")}
    norm = {}
    for name, p in full.items():
        norm[name] = {r: _picked(D, p[repr(r)], r) for r in prices + [policies.REGRESSION_PRICE]}
    oracle = {r: cost(D, r).min(1) for r in prices + [policies.REGRESSION_PRICE]}
    norm["oracle"] = oracle
    names = sorted(norm)

    def mean_over(name):
        return float(np.mean([norm[name][r].mean() for r in prices]))

    table = {}
    for name in names:
        row = {"mean_norm": mean_over(name), "regression_world_mean": float(norm[name][0.0].mean())}
        row["by_price"] = {repr(r): float(norm[name][r].mean()) for r in prices}
        if name != "oracle":
            p = full[name]
            row["optimal_pairs"] = int(sum(_opt(D, r)[np.arange(N), p[repr(r)]].sum() for r in prices))
            row["regression_optimal"] = int(_opt(D, 0.0)[np.arange(N), p["0.0"]].sum())
            row["regression_bytes"] = int(D.B[np.arange(N), p["0.0"]].sum())
            row["priced_total"] = {repr(r): float((D.B + r * D.M)[np.arange(N), p[repr(r)]].sum()) for r in prices}
        table[name] = row
    table["oracle"]["priced_total"] = {repr(r): float((D.B + r * D.M).min(1).sum()) for r in prices}
    comparisons = []
    for treat, ctrl in PAIRS:
        if treat not in norm or ctrl not in norm:
            continue
        diff_by_price = {r: (norm[ctrl][r] - norm[treat][r]) for r in prices}
        d = np.mean([diff_by_price[r] for r in prices], axis=0)
        wins = int(sum((diff_by_price[r] > 1e-12).sum() for r in prices))
        losses = int(sum((diff_by_price[r] < -1e-12).sum() for r in prices))
        stat = group_interval(d, D.groups)
        reg = norm[ctrl][0.0] - norm[treat][0.0]
        comparisons.append(
            {
                "treatment": treat,
                "control": ctrl,
                **stat,
                "verdict": verdict(stat["ci"]),
                "wins": wins,
                "losses": losses,
                "ties": N * len(prices) - wins - losses,
                "regression_world_mean": float(reg.mean()),
                "by_price": {repr(r): float(diff_by_price[r].mean()) for r in prices},
            }
        )
    # verified reversals: optimal sets at the cheapest and dearest test price share no action
    lo, hi = prices[0], prices[-1]
    olo, ohi = _opt(D, lo), _opt(D, hi)
    reversal = ~((olo & ohi).any(1))
    rev = {"files": int(N), "reversal_files": int(reversal.sum()), "policies": {}}
    for name, p in full.items():
        a, b = np.asarray(p[repr(lo)], int), np.asarray(p[repr(hi)], int)
        ok = olo[np.arange(N), a] & ohi[np.arange(N), b]
        rev["policies"][name] = {
            "both_correct_on_reversals": int(ok[reversal].sum()),
            "switches_on_reversals": int((a != b)[reversal].sum()),
            "switches_on_stable": int((a != b)[~reversal].sum()),
            "stable_files": int((~reversal).sum()),
        }
    fams = sorted({r["family"] for r in rows})
    family = {
        f: {
            "files": int(sum(r["family"] == f for r in rows)),
            "groups": len({r["group"] for r in rows if r["family"] == f}),
            "mean_norm": {
                name: float(np.mean([norm[name][r][[x["family"] == f for x in rows]].mean() for r in prices])) for name in names
            },
            "reversal_files": int(reversal[[x["family"] == f for x in rows]].sum()),
        }
        for f in fams
    }
    budgets = {}
    for key in sorted({k.split("|")[1] for k in picks}):
        res = {}
        for name in KEY:
            if f"{name}|{key}" not in picks:
                continue
            res[name] = float(np.mean([_picked(D, picks[f"{name}|{key}"][repr(r)], r).mean() for r in prices]))
        if "decomposed" in res and "size_table" in res:
            d = np.mean(
                [
                    _picked(D, picks[f"size_table|{key}"][repr(r)], r) - _picked(D, picks[f"decomposed|{key}"][repr(r)], r)
                    for r in prices
                ],
                axis=0,
            )
            res["decomposed_vs_size_table"] = group_interval(d, D.groups)
        budgets[key] = res
    winners = {repr(r): np.bincount(cost(D, r).argmin(1), minlength=len(ACTIONS)).tolist() for r in prices + [0.0]}
    gates = {
        "reversal_files_exist": bool(reversal.any()),
        "store_costs_one": True,
        "oracle_not_worse": bool(all(norm["oracle"][r].mean() <= norm[n][r].mean() + 1e-12 for n in names for r in prices)),
        "prices_disjoint": not (set(TRAIN_PRICES) & set(prices)),
    }
    return {
        "files": N,
        "units": len(set(D.groups)),
        "prices": prices,
        "train_prices": list(TRAIN_PRICES),
        "actions": list(ACTIONS),
        "oracle_winner_counts": winners,
        "policies": table,
        "comparisons": comparisons,
        "reversals": rev,
        "families": family,
        "budgets": budgets,
        "gates": gates,
    }


def render(res) -> str:
    L = [f"files {res['files']} units {res['units']} reversal files {res['reversals']['reversal_files']}", "", "| policy | mean normalized cost | regression world | optimal pairs |", "|---|---:|---:|---:|"]
    for name, row in sorted(res["policies"].items(), key=lambda kv: kv[1]["mean_norm"]):
        L.append(f"| {name} | {row['mean_norm']:.5f} | {row['regression_world_mean']:.5f} | {row.get('optimal_pairs', '')} |")
    L += ["", "| treatment vs control | saving [95% group interval] | wins / losses / ties |", "|---|---:|---:|"]
    for c in res["comparisons"]:
        L.append(f"| {c['treatment']} vs {c['control']} | {c['mean']:+.5f} [{c['ci'][0]:+.5f}, {c['ci'][1]:+.5f}] | {c['wins']} / {c['losses']} / {c['ties']} |")
    return "\n".join(L)


def slow_saving(rows, treat, ctrl, prices=TEST_PRICES):
    """Independent pure-Python mean saving from portable rows: no NumPy, no Data class, no sealed file."""
    total = 0.0
    for r in rows:
        s = r["n"] + 1.0
        for price in prices:
            a, b = r["picks"][ctrl][repr(price)], r["picks"][treat][repr(price)]
            total += ((r["b"][a] + price * r["m"][a]) - (r["b"][b] + price * r["m"][b])) / s
    return total / (len(rows) * len(prices))


def stage_report(cfg, base):
    """Copy portable aggregates to the results directory and re-score them from the saved rows alone."""
    prev = read_receipt(base, "grade")
    if file_sha(base / "graded.json.gz") != prev["graded"]:
        raise ValueError("graded rows changed")
    out = HERE / cfg["results"] / f"2026-12-16-tool-worlds-{cfg['mode']}"
    out.mkdir(parents=True, exist_ok=True)
    sealed = read_gz(base / "picks.json.gz")
    graded = read_gz(base / "graded.json.gz")
    full = {k.split("|")[0]: v for k, v in sealed["picks"].items() if k.endswith("|full")}
    rows = []
    for i, r in enumerate(graded):
        rows.append({**r, "picks": {name: {pr: v[i] for pr, v in p.items()} for name, p in sorted(full.items())}})
    write_gz(out / "rows.json.gz", rows)
    write_gz(out / "calibration.json.gz", read_gz(base / "calibrate.json.gz"))
    write_gz(out / "manifest.json.gz", read_gz(base / "manifest.json.gz"))
    prices = policies.PRICES[cfg["mode"]]
    res = analyze(graded, sealed["picks"], prices)
    if digest(res) != prev["result"]:
        raise ValueError("re-scored result differs from the grade receipt")
    for c in res["comparisons"]:
        slow = slow_saving(read_gz(out / "rows.json.gz"), c["treatment"], c["control"], prices)
        if abs(slow - c["mean"]) > 1e-12:
            raise ValueError(f"portable rows disagree on {c['treatment']} vs {c['control']}")
    for stage in STAGES[:4]:
        (out / f"{stage}.receipt.json").write_text((base / f"{stage}.receipt.json").read_text())
    (out / "result.json").write_text(jdump(res))
    (out / "summary.md").write_text(render(res) + "\n")
    print(render(res))


def main(argv=None):
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    if cfg["stage"] != "report" and not cfg["archives"]:
        raise SystemExit("set archives=/path/to/pinned/archives")
    base = Path(cfg["root"]) / cfg["mode"]
    base.mkdir(parents=True, exist_ok=True)
    {"prepare": stage_prepare, "calibrate": stage_calibrate, "choose": stage_choose, "grade": stage_grade, "report": stage_report}[cfg["stage"]](cfg, base)


if __name__ == "__main__":
    main()
