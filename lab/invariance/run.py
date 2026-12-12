"""Run fixed comparisons. See PROTOCOL.md. All logits local. No generated code execution."""

from __future__ import annotations

import json
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT, seal
from lab.decision_replay.scorer import CachedScores, ModelScores, atomic, digest, write_json

from .analysis import summarize
from .render import NAMES, VIEWS, items, prior, require

HERE = Path(__file__).parent


def locked_prior():
    saved = json.loads((HERE / "frozen_bias.json").read_text())
    require(prior() == saved, "prior changed")
    return saved


def sources():
    paths = [
        *HERE.glob("*.py"),
        HERE / "PROTOCOL.md",
        ROOT / "lab/decision_replay/scorer.py",
        ROOT / "lab/decision_replay/run.py",
        ROOT / "src/platokey/stats.py",
        ROOT / "src/platokey/models.py",
    ]
    return digest({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def batches(cases):
    # Order 5 (held-out) is separate. Freeze B and U scores first. Neither sees the later repetition.
    for stage, spec in [
        ("main", {"plain": range(5)}),
        ("held", {"plain": [5]}),
        ("views", {v: range(3) for v in VIEWS[1:]}),
        ("name", {"name": [0]}),
    ]:
        yield (
            stage,
            [(j, v, i, item.prompt(v, i)) for j, item in enumerate(cases) for v, ids in spec.items() for i in ids],
        )


def inventory(cases):
    prompts = [p for _, jobs in batches(cases) for *_, p in jobs]
    require(len(set(prompts)) == len(prompts) == 16 * len(cases), "duplicate or missing prompts")
    return digest([prompts, [(d.family, d.score, d.gold, d.orders) for d in cases]])


def collect(cases, score):
    rows = [
        {
            "family": q.family,
            "domain": q.domain,
            "pair": q.pair,
            "member": q.member,
            "gold": q.gold,
            "orders": q.orders,
            "value": q.value,
            "score": q.score,
            "destination": list(q.destination),
            "logits": {v: [] for v in VIEWS},
            "tokens": {v: [] for v in VIEWS},
        }
        for q in cases
    ]
    for stage, jobs in batches(cases):
        responses = score(stage, [p for *_, p in jobs])
        for j, v, i, p in jobs:
            values, tokens = responses[p]
            row = rows[j]
            if v == "name":
                row["name_scores"] = values
                row["name_tokens"] = tokens
            else:
                require(len(row["logits"][v]) == i, "order mismatch")
                row["logits"][v].append(values)
                row["tokens"][v].append(tokens)
    return rows


def diagnostics(rows, margin):
    from collections import defaultdict
    from math import fsum, isfinite

    from platokey.stats import paired_diff

    def pick(z):
        require(len(z) == 3 and all(map(isfinite, z)), "invalid scores")
        return z.index(max(z))

    per = defaultdict(lambda: defaultdict(list))
    cost = defaultdict(int)
    for row in rows:
        vals = row["logits"]["plain"]
        orders = row["orders"]
        tok = row["tokens"]["plain"]
        initial = orders[0][pick(vals[0])]
        main = pick([fsum(v[o.index(a)] for o, v in zip(orders[:3], vals[:3], strict=True)) for a in range(3)])
        top = sorted(vals[0])
        trigger = (top[-1] - top[-2]) <= margin
        cost["reread"] += int(trigger)
        cost["single"] += tok[0]
        cost["balanced"] += sum(tok[:3])
        cost["unbalanced"] += tok[0] + sum(tok[3:5])
        cost["name"] += row["name_tokens"]
        cost["selective"] += sum(tok[:3]) if trigger else tok[0]
        for k, pred in [
            ("single", initial),
            ("name", pick(row["name_scores"])),
            ("selective", main if trigger else initial),
            ("balanced", main),
        ]:
            per[row["family"]][k].append(int(pred == row["gold"]))

    def comp(group, other):
        def scores(name):
            return [sum(per[f][name]) / len(per[f][name]) for f in sorted(per)]

        return paired_diff(scores(group), scores(other))

    out = {}
    for name in ("single", "balanced", "name", "selective"):
        scores = [v for f in sorted(per) for v in per[f][name]]
        base = [v for f in sorted(per) for v in per[f]["single"]]
        changes = [x - y for x, y in zip(scores, base, strict=True)]
        out[name] = {
            "correct": sum(scores),
            "total": len(scores),
            "fixed": changes.count(1),
            "broken": changes.count(-1),
            "tokens": cost[name],
            "both": sum(a * b for a, b in zip(scores[::2], scores[1::2], strict=True)),
            "vs_single": comp(name, "single"),
            "vs_balanced": comp(name, "balanced"),
        }
    return {"methods": out, "reread": cost["reread"], "unbalanced_tokens": cost["unbalanced"]}


def report(rows, cal):
    return {
        "summary": summarize(rows, cal["bias"], n_families=len(rows) // 6),
        "diagnostics": diagnostics(rows, cal["thin_margin"]),
    }


def verify(out):
    meta = json.loads((out / "manifest.json").read_text())
    r = json.loads((out / "result.json").read_text())
    require(
        meta["source"] == sources() and digest(meta) == r["manifest_sha256"] and r["git"] == meta["git"],
        "provenance mismatch",
    )
    require(meta["prior"] == locked_prior(), "changed calibration")
    cases = items(meta["config"]["mode"] == "smoke")
    require(meta["inventory"] == inventory(cases), "changed prompt set")
    saved = list(map(json.loads, (out / "rows.jsonl").read_text().splitlines()))
    require(digest(saved) == r["rows_sha256"], "wrong rows")
    it = iter(batches(cases))

    def cached(stage, prompts):
        source, jobs = next(it)
        require(stage == source and prompts == [p for *_, p in jobs], "order mismatch")
        return {
            p: (
                (saved[j]["name_scores"], saved[j]["name_tokens"])
                if v == "name"
                else (saved[j]["logits"][v][i], saved[j]["tokens"][v][i])
            )
            for j, v, i, p in jobs
        }

    require(collect(cases, cached) == saved, "case mismatch")
    require(r["results"] == report(saved, meta["prior"]), "reconstruction mismatch")
    print(f"Verified {len(saved)} requests, {16 * len(saved)} prompt scores.", flush=True)


def direct_reader(host, limit):
    import torch

    model = ModelScores(host, limit)

    def enc(s):
        return host.tok.encode(s, add_special_tokens=False)

    labels = [enc(" " + n) for n in NAMES]
    require(len({tuple(z) for z in labels}) == 3 and all(len(z) == 1 for z in labels), "invalid names")
    require(
        all(enc("Destination: " + n) == enc("Destination:") + z for n, z in zip(NAMES, labels, strict=True)),
        "invalid boundary",
    )
    model.ids = torch.tensor([z[0] for z in labels], device=host.device)
    return model


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="invariance")
def main(cfg):
    start = time.monotonic()
    root = Path(cfg.root).resolve()
    require(cfg.mode in ("check", "smoke", "registered", "verify_registered", "verify_smoke"), "invalid mode")
    if cfg.mode.startswith("verify_"):
        return verify(root / cfg.mode.removeprefix("verify_"))
    h = cfg.models.host
    require(
        (h.name, h.revision, h.dtype) == REGISTERED
        and cfg.seed == 0
        and not cfg.models.donors
        and cfg.wandb.mode == "disabled",
        "wrong host or run config",
    )
    require(cfg.batch_size == 8 and cfg.max_tokens == 512, "unexpected batch or token limit")
    cases = items(cfg.mode == "smoke")
    inv = inventory(cases)
    cal = locked_prior()
    if cfg.mode == "check":
        print(len(cases), "requests; inventory", inv, "prior", cal)
        return
    import torch

    from platokey.models import load

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "need BF16 CUDA")
    require(not subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]), "dirty tree")
    sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    meta = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "inventory": inv,
        "git": sha,
        "source": sources(),
        "prior": cal,
        "versions": {k: version(k) for k in ("torch", "transformers", "numpy", "hydra-core")},
        "device": torch.cuda.get_device_name(0),
    }
    if cfg.mode == "registered":
        verify(root / "smoke")
        old = json.loads((root / "smoke/manifest.json").read_text())
        old["config"]["mode"] = "registered"
        old["inventory"] = inv
        require(meta == old, "different smoke environment")
    out = root / cfg.mode
    out.mkdir(exist_ok=True, parents=True)
    seal(out, meta)
    if (out / "result.json").exists():
        return verify(out)
    torch.manual_seed(0)
    host = load(h)
    require(host.n_layers == 32 and next(host.model.parameters()).dtype == torch.bfloat16, "unexpected model")
    letter = ModelScores(host, cfg.max_tokens)
    names = direct_reader(host, cfg.max_tokens)
    times = {}

    def score(stage, prompts):
        read = names if stage == "name" else letter
        folder = out / stage
        folder.mkdir(exist_ok=True)
        cached = CachedScores(folder, cfg.batch_size, read)
        print(stage, len(prompts), flush=True)
        result = cached(prompts)
        times[stage] = {
            "tokens": sum(n for _, n in result.values()),
            "n": len(result),
            "new": cached.fresh,
            "seconds": cached.seconds,
        }
        write_json(out / (stage + ".json"), {"score_digest": digest(result), "stage": stage, "n": len(result)})
        return result

    t0 = time.monotonic()
    rows = collect(cases, score)
    duration = time.monotonic() - t0
    result = report(rows, cal)
    atomic(out / "rows.jsonl", "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))
    write_json(
        out / "result.json",
        {
            "manifest_sha256": digest(meta),
            "git": sha,
            "pin": host.pin(),
            "config": meta["config"],
            "timings": times,
            "n_rows": len(rows),
            "rows_sha256": digest(rows),
            "results": result,
            "labels": letter.ids.tolist(),
            "names": names.ids.tolist(),
            "seconds": time.monotonic() - start,
            "score_seconds": duration,
            "peak_bytes": torch.cuda.max_memory_allocated(),
        },
    )
    verify(out)


if __name__ == "__main__":
    main()
