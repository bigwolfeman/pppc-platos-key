"""One stage per invocation. See RUN.md for the human gates between stages."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from .evaluate import evaluate, preflight, summarize
from .protocol import HISTORY, active, stream
from .scorer import CachedScores, ModelScores, atomic, digest, write_json

ROOT = Path(__file__).resolve().parents[2]
REGISTERED = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "bfloat16")


def sources():
    files = [*Path(__file__).parent.glob("*.py"), ROOT / "src/platokey/models.py", ROOT / "src/platokey/stats.py"]
    return digest({p.name: p.read_text() for p in files})


def check(cfg):
    if cfg.stage not in ("preflight", "smoke", "transfer", "selection"):
        raise ValueError("unknown stage")
    if cfg.batch_size < 1 or cfg.max_tokens <= 0 or cfg.wandb.mode != "disabled" or cfg.models.donors:
        raise ValueError("expected a positive batch and limit, local logging, and no donor")
    host = cfg.models.host
    if not re.fullmatch("[0-9a-f]{40}", str(host.revision)):
        raise ValueError("pin the model revision")
    if cfg.stage in ("transfer", "selection") and (
        (host.name, host.revision, host.dtype) != REGISTERED or cfg.seed != 0
    ):
        raise ValueError("unregistered host or seed; use smoke or preregister a new protocol")


def seal(out, contract):
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != contract:
            raise ValueError("resume mismatch: use a separate output folder")
    else:
        if any(out.iterdir()):
            raise ValueError("refusing non-empty unsealed output directory")
        write_json(path, contract)


def prerequisite(out, contract):
    stage = contract["config"]["stage"]
    if stage == "smoke":
        return None
    previous = {"transfer": "smoke", "selection": "transfer"}[stage]
    prior = out.parent / previous
    if not (prior / "result.json").exists():
        raise ValueError(f"run and verify {previous} first under the same root")
    verify(prior)
    expected = {**contract, "config": {**contract["config"], "stage": previous}}
    if json.loads((prior / "manifest.json").read_text()) != expected:
        raise ValueError("previous stage used another host, config, environment or source revision")
    return prior


def smoke_prompts(seed):
    # Rehearse short and full-bank reads on pre-audit work only. Never peek at audit decisions.
    ledger, items = stream(seed)
    result = []
    for p in sorted({i.project for i in items}):
        notes = "\n".join(r.note for r in active(ledger, p, HISTORY))
        for i in [i for i in items if i.project == p and i.variant == "replay1"][:2]:
            result.extend([i.prompt(""), i.prompt(i.case.lesson), i.prompt(notes)])
    return result


def render(rows, selection):
    summary = summarize(rows)
    lines = [
        "# Decision replay counts",
        "",
        (
            "Correct choices only. See result.json for token costs, family "
            "deltas and all paired contrasts. A check is not a verdict."
        ),
    ]
    for group, s in summary.items():
        lines += ["", "## " + group, "", "|Policy|Correct|Both twins right|Prompt tokens|", "|---|---:|---:|---:|"]
        for arm, c in s["arms"].items():
            lines.append(f"|{arm}|{c['correct']}/{c['n']}|{c['both_twins']}/{c['pairs']}|{c['prompt_tokens']}|")
        lines.append("")
        for name, pair in s["contrasts"].items():
            ci = pair["paired"]
            lines.append(
                f"- {name}: gained {pair['gained']}, lost {pair['lost']} of {ci['n']}; "
                f"paired change {ci['mean']:+.1%} [{ci['lo']:+.1%}, {ci['hi']:+.1%}]."
            )
    if selection:
        lines += [
            "",
            "Intervals condition on these banks, not new streams. Overlap with uplift (slots):",
            "",
            json.dumps(selection["overlap_with_uplift"], sort_keys=True),
        ]
        lines += [
            "",
            "## Diagnostic only: perfect routing within the retained bank",
            "",
            "Use the forced rule if retained, otherwise no memory. No new calls or independent observations.",
        ]
        for group, diag in selection["ideal"].items():
            lines += ["", f"### {group}", ""]
            for name, counts in diag["arms"].items():
                routing = diag["contrasts"][f"{name}-{name.removeprefix('ideal_')}"]
                lines.append(
                    f"- {name}: {counts['correct']}/{counts['n']}; perfect vs lexical "
                    f"gained {routing['gained']}, lost {routing['lost']}."
                )
            for other in ("recency", "random", "surprise"):
                diff = diag["contrasts"][f"ideal_uplift-ideal_{other}"]
                lines.append(f"- Replay vs {other} with perfect routing: gained {diff['gained']}, lost {diff['lost']}.")
            u = diag["uniform_banks"]
            lines += [
                "",
                (
                    f"Replay beat {u['uplift_strict_wins']}/{u['count']} possible uniform bank pairs, "
                    f"tied {u['ties']}, lost to {u['uplift_strict_losses']}. Conditional reference, not a p-value."
                ),
            ]
    return summary, "\n".join(lines) + "\n"


def grid(stage, seed, cache):
    if stage == "smoke":
        prompts = smoke_prompts(seed)
        scores = cache(prompts)
        return (
            [],
            {},
            {"checked_prompts": len(scores), "max_tokens": max(t for _, t in scores.values())},
            "# Plumbing only\n\nReplay inputs passed. No audit scores.\n",
        )
    rows, selection = evaluate(seed, 12, stage, cache)
    summary, text = render(rows, selection)
    return rows, selection, summary, text


def ledger_json(seed):
    records, _ = stream(seed)
    return "".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in sorted(records, key=lambda r: r.available))


def verify(path):
    """Offline reconstruction: compare every scored row and the inferred bank against the sealed cache."""
    out = Path(path)
    manifest = json.loads((out / "manifest.json").read_text())
    cfg = OmegaConf.create(manifest["config"])
    check(cfg)
    if manifest["sources"] != sources() or manifest["fixture"] != preflight(cfg.seed, 12):
        raise ValueError("code or fixture mismatch; use the original checkout")
    result = json.loads((out / "result.json").read_text())
    if (
        result["config"] != manifest["config"]
        or result["git"] != manifest["git"]
        or result["manifest_sha256"] != digest(manifest)
    ):
        raise ValueError("manifest mismatch")
    rows, selection, summary, text = grid(cfg.stage, cfg.seed, CachedScores(out, cfg.batch_size, None))
    saved = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    if (
        (out / "ledger.jsonl").read_text() != ledger_json(cfg.seed)
        or rows != saved
        or result["summary"] != summary
        or selection != result["selection"]
        or text != (out / "summary.md").read_text()
    ):
        raise ValueError("rows or summary mismatch")
    print(f"{cfg.stage}: reconstructed {len(rows)} paired-grid rows from scores; integrity ok")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="decision_replay")
def main(cfg):
    start = time.monotonic()
    check(cfg)
    fixture = preflight(cfg.seed, 12)
    if cfg.stage == "preflight":
        print(json.dumps(fixture, indent=2))
        return
    import torch

    from platokey.models import load

    out = Path(cfg.root).resolve() / cfg.stage
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        verify(out)
        if json.loads((out / "manifest.json").read_text())["config"] != OmegaConf.to_container(cfg, resolve=True):
            raise ValueError("existing result has a different config")
        return
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.models.host.device)
    is_gpu = device.type == "cuda"
    if is_gpu and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device; preflight needs none, or use models=cpu_qwen35_08b stage=smoke")
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    sha = git.stdout.strip() if git.returncode == 0 else "unknown"
    dirty = git.returncode != 0 or bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]))
    if dirty and cfg.stage != "smoke":
        raise RuntimeError("registered runs require a clean checkout")
    manifest = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "git": sha,
        "dirty": dirty,
        "versions": {k: version(k) for k in ["torch", "transformers", "numpy", "hydra-core"]},
        "device": torch.cuda.get_device_name(device) if is_gpu else "cpu",
        "sources": sources(),
        "fixture": fixture,
    }
    previous = prerequisite(out, manifest)
    seal(out, manifest)
    atomic(out / "ledger.jsonl", ledger_json(cfg.seed))
    if cfg.stage == "selection":
        # Never remeasure common controls on a different batch. Continue to reconstruct E2 from its own copy.
        dest = out / "scores"
        dest.mkdir(exist_ok=True)
        for file in (previous / "scores").glob("*.json"):
            atomic(dest / file.name, file.read_text())
    print(f"{cfg.stage}: {out} @ {sha}, {manifest['device']}", flush=True)
    host = load(cfg.models.host)
    scorer = ModelScores(host, cfg.max_tokens)
    cache = CachedScores(out, cfg.batch_size, scorer)
    # Check two very different lengths in a batch vs singletons, on pre-audit inputs only.
    probes = smoke_prompts(cfg.seed)[:3:2]
    batch_scores = scorer(probes) if cfg.batch_size > 1 else [scorer([t])[0] for t in probes]
    for p, (values, _) in zip(probes, batch_scores, strict=True):
        if values.index(max(values)) != torch.tensor(scorer([p])[0][0]).argmax().item():
            raise ValueError("batch and singleton disagree on replay gate; stop and test batch_size=1")
    rows, selection, summary, text = grid(cfg.stage, cfg.seed, cache)
    seconds = time.monotonic() - start
    perf = {
        "invocation_seconds": seconds,
        "new_prompts": cache.fresh,
        "new_tokens": cache.tokens,
        "scoring_seconds": cache.seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if is_gpu else None,
    }
    atomic(out / "rows.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    atomic(out / "summary.md", text)
    write_json(
        out / "result.json",
        {
            "manifest_sha256": digest(manifest),
            "pins": host.pin(),
            "config": manifest["config"],
            "git": sha,
            "performance": perf,
            "summary": summary,
            "selection": selection,
        },
    )
    verify(out)
    print(json.dumps(perf))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify":
        verify(sys.argv[2])
    else:
        main()
