"""Hydra independent-history phases; see PROTOCOL.md. Replay requires no GPU."""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT, seal
from lab.decision_replay.scorer import CachedScores, ModelScores, atomic, digest, write_json
from lab.invariance.render import NAMES, require
from lab.invariance.run import locked_prior

from .analysis import exposure, freeze, summarize
from .world import CHAT_PREFIX, CHAT_SUFFIX, batches, family_set, fingerprint, requests, tool_solution

HERE = Path(__file__).parent
LABELS = {"name": [" " + v for v in NAMES], "chat": list(NAMES), "letter": [" A", " B", " C"]}


def sources():
    paths = [
        *HERE.glob("*.py"),
        HERE / "PROTOCOL.md",
        ROOT / "configs/local_reference.yaml",
        *[
            ROOT / "lab" / q
            for q in (
                "decision_replay/run.py",
                "decision_replay/scorer.py",
                "invariance/render.py",
                "invariance/run.py",
                "invariance/frozen_bias.json",
            )
        ],
        ROOT / "src/platokey/stats.py",
        ROOT / "src/platokey/models.py",
    ]
    return digest({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def record(cases, fetch):
    rows = [{**q.record(), "logits": {}, "tokens": {}} for q in cases]
    for interface, jobs in batches(cases).items():
        scores = fetch(interface, [p for j, m, p in jobs])
        for j, m, p in jobs:
            values, n = scores[p]
            require(len(values) == 3 and all(map(math.isfinite, values)) and 0 < n <= 512, "invalid score")
            rows[j]["logits"][m] = values
            rows[j]["tokens"][m] = n
    return rows


def grid(cases):
    return digest(batches(cases))


def boundaries(tok, k, texts):
    def encode(x):
        return tok.encode(x, add_special_tokens=False)

    labels = list(map(encode, LABELS[k]))
    require(all(len(z) == 1 for z in labels) and len({a[0] for a in labels}) == 3, "bad labels")
    for i in range(0, len(texts), 256):
        batch = texts[i : i + 256]
        if k == "chat":
            for text in batch:
                actual = tok.apply_chat_template(
                    [{"role": "user", "content": text.removeprefix(CHAT_PREFIX).removesuffix(CHAT_SUFFIX)}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                require(text == actual, "wrong chat template")
        ids = tok(batch, add_special_tokens=False)["input_ids"]
        require(max(map(len, ids)) <= 512, "prompt too long")
        for label, word in zip(labels, LABELS[k], strict=True):
            padded = tok([x + word for x in batch], add_special_tokens=False)["input_ids"]
            require(all(a + label == b for a, b in zip(ids, padded, strict=True)), "boundary error")
    return [a[0] for a in labels]


def preflight(tok=None):
    for smoke in (True, False):
        families = family_set(smoke)
        for history in (True, False):
            dev = list(requests(families, history, dev=True))
            g = batches(dev)
            if tok:
                for k, slots in g.items():
                    print(k, boundaries(tok, k, [p for _, _, p in slots]))
            print(
                "dev-only",
                len(families),
                fingerprint(families),
                len(dev),
                "requests",
                sum(map(len, g.values())),
                "slots",
            )
    locked_prior()


def analysis(rows, memory, history, families):
    solutions = [tool_solution(families, r) == r["gold"] for r in rows if r["group"] == "primary"]
    require(all(solutions) and len(solutions) == 8 * len(families), "tool decision disagrees")
    return {
        "tool_correct": sum(solutions),
        "outcome": summarize(rows, memory["means"], locked_prior()["bias"]),
        "exposure": exposure(history, rows, families),
    }


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return list(map(json.loads, (path / "rows.jsonl").read_text().splitlines()))


def memory_of(meta, rows):
    return {"version": digest(meta), "means": freeze(rows)}


def verify(out, phase, contract=None, cache=False):
    meta = read_json(out / "manifest.json")
    r = read_json(out / "result.json")
    require(
        meta["source"] == sources() and digest(meta) == r["manifest"] and meta["phase"] == phase, "provenance mismatch"
    )
    if contract is not None:
        require(contract == meta["contract"], "different execution context")
    smoke = phase.startswith("smoke")
    history = phase.endswith("history")
    families = family_set(smoke)
    require(meta["inventory"] == fingerprint(families), "inventory changed")
    if not history:
        previous = phase.replace("future", "history")
        prior = out.parent / previous
        memory = verify(prior, previous, meta["contract"], cache)
        require(meta["memory"] == digest(memory), "history payload mismatch")
    cases = list(requests(families, history))
    rows = read_rows(out)
    require(meta["prompts"] == grid(cases) and r["scores"] == digest(rows) and len(rows) == len(cases), "grid mismatch")
    for row, case in zip(rows, cases, strict=True):
        require({k: v for k, v in row.items() if k not in ("logits", "tokens")} == case.record(), "case mismatch")
    checkpoints = batches(cases)
    for k, jobs in checkpoints.items():
        table = {p: (rows[j]["logits"][m], rows[j]["tokens"][m]) for j, m, p in jobs}
        require(digest(table) == r["stages"][k]["checksum"], "prompt/score mismatch")
        if cache:
            require(digest(CachedScores(out / k, 16, None)(list(table))) == digest(table), "bad cache")
    require(len(rows) == r["n"] and r["slots"] == sum(map(len, checkpoints.values())), "missing cases")
    if history:
        memory = read_json(out / "memory.json")
        require(memory == memory_of(meta, rows) and r["memory"] == digest(memory), "bad memory")
    else:
        require(analysis(rows, memory, read_rows(prior), families) == r["results"], "changed metrics")
    print("verified", phase, len(rows), r["slots"], flush=True)
    return memory


def run_stage(root, phase, host, contract):
    smoke = phase.startswith("smoke")
    history = phase.endswith("history")
    families = family_set(smoke)
    if phase == "history":
        verify(root / "smoke_future", "smoke_future", contract)
    prior_hash = None
    if not history:
        previous = phase.replace("future", "history")
        prior = root / previous
        memory = verify(prior, previous, contract)
        prior_hash = digest(memory)
        if not smoke:
            require(prior_hash == os.environ.get("EXPORTED_MEMORY"), "history not externally sealed")
    # Do not instantiate future cases before the above boundary.
    cases = list(requests(families, history))
    out = root / phase
    out.mkdir(exist_ok=True, parents=True)
    meta = {
        "contract": contract,
        "phase": phase,
        "memory": prior_hash,
        "prompts": grid(cases),
        "inventory": fingerprint(families),
        "source": sources(),
    }
    seal(out, meta)
    if (out / "result.json").exists():
        return verify(out, phase, contract)
    import torch

    stages = {}
    slots = batches(cases)
    labels = {k: boundaries(host.tok, k, [p for _, _, p in jobs]) for k, jobs in slots.items()}
    started_at = time.time()
    print("scoring", phase, started_at, flush=True)
    start = time.monotonic()

    def fetch(k, prompts):
        reader = ModelScores(host, 512)
        reader.ids = torch.tensor(labels[k], device=host.device)
        (out / k).mkdir(exist_ok=True)
        cache = CachedScores(out / k, 16, reader)
        table = cache(prompts)
        stages[k] = {
            "unique": len(table),
            "fresh": cache.fresh,
            "seconds": cache.seconds,
            "tokens": cache.tokens,
            "checksum": digest(table),
            "ids": labels[k],
        }
        return table

    rows = record(cases, fetch)
    secs = time.monotonic() - start
    print("scored", phase, time.time(), secs, flush=True)
    result = {
        "manifest": digest(meta),
        "scores": digest(rows),
        "stages": stages,
        "n": len(rows),
        "slots": sum(map(len, slots.values())),
        "seconds": secs,
        "started_at": started_at,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "model": host.pin(),
    }
    atomic(out / "rows.jsonl", "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))
    if history:
        memory = memory_of(meta, rows)
        write_json(out / "memory.json", memory)
        result["memory"] = digest(memory)
    else:
        result["results"] = analysis(rows, memory, read_rows(prior), families)
    write_json(out / "result.json", result)
    verify(out, phase, contract)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="local_reference")
def main(cfg):
    root = Path(cfg.root).resolve()
    mode = cfg.mode
    require(mode in ("check", "smoke", "history", "future", "verify"), "unexpected phase")
    if mode == "check":
        return preflight()
    if mode == "verify":
        for phase in ("smoke_future", "future"):
            verify(root / phase, phase)
        return
    import torch

    from platokey.models import load

    h = cfg.models.host
    require(
        (h.name, h.revision, h.dtype) == REGISTERED
        and cfg.seed == 0
        and h.device == "cuda:0"
        and not cfg.models.donors
        and cfg.wandb.mode == "disabled"
        and cfg.max_tokens == 512
        and cfg.batch_size == 16,
        "wrong config",
    )
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 required")
    require(not subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]), "dirty tree")
    config = OmegaConf.to_container(cfg, resolve=True)
    del config["mode"]
    contract = {
        "config": config,
        "device": torch.cuda.get_device_name(0),
        "git": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "versions": {k: version(k) for k in ("torch", "numpy", "transformers", "hydra-core")},
    }
    torch.manual_seed(0)
    host = load(h)
    require(host.n_layers == 32 and next(host.model.parameters()).dtype == torch.bfloat16, "wrong model")
    for phase in ["smoke_history", "smoke_future"] if mode == "smoke" else [mode]:
        run_stage(root, phase, host, contract)


if __name__ == "__main__":
    main()
