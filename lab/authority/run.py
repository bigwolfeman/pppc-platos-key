"""Run separate write, check, smoke, registered and verify stages. See PROTOCOL.md."""

from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT, seal
from lab.decision_replay.scorer import CachedScores, ModelScores, atomic, digest, write_json
from lab.invariance.render import require
from lab.local_reference.world import CHAT_PREFIX, CHAT_SUFFIX

from . import analysis, history, writer
from .world import worlds

HERE = Path(__file__).parent


def sources():
    paths = [
        *HERE.glob("*.py"),
        HERE / "PROTOCOL.md",
        ROOT / "configs/authority.yaml",
        *[
            ROOT / f
            for f in (
                "lab/local_reference/world.py",
                "lab/decision_replay/scorer.py",
                "lab/decision_replay/run.py",
                "lab/invariance/render.py",
                "src/platokey/models.py",
                "src/platokey/stats.py",
            )
        ],
    ]
    return digest({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def read(p):
    return json.loads(p.read_text())


def write_stage(root):
    weights = writer.fit()
    root.mkdir(exist_ok=True, parents=True)
    for smoke in (True, False):
        memory = history.freeze(smoke, weights, writer.extract)
        obj = {"source": sources(), "memory": memory, "sha": digest(memory)}
        out = root / (memory["stage"] + ".json")
        if out.exists():
            require(read(out) == obj, "refusing to overwrite distinct writer state")
        else:
            write_json(out, obj)
        print("sealed", out, obj["sha"])


def restore(folder, smoke):
    name = "smoke" if smoke else "registered"
    obj = read(folder / (name + ".json"))
    mem = obj["memory"]
    require(obj["sha"] == digest(mem) and obj["source"] == sources() and mem["stage"] == name, "bad writer seal")
    require(digest(mem) == digest(history.freeze(smoke, mem["writer"], writer.extract)), "writer replay failed")
    return mem


def materialize(mem):
    cases = worlds(mem)
    prompts = defaultdict(list)
    twins = {}
    for q in cases:
        r = q.row
        key = (r["family"], r["view"], r["move"])
        t = twins.setdefault(key, q)
        if t is not q:
            require(t.row["source"] != r["source"] and t.row["gold"] == r["other"], "broken twins")
            for a in ("pointer", "incident", "answer", "detail"):
                require(t.prompts[a] == q.prompts[a], "policy leaked")
            require(
                q.prompts["criterion"] == t.prompts["opposite"] and q.prompts["opposite"] == t.prompts["criterion"],
                "crossed criteria differ",
            )
        prompts[history.ACTIONS].extend(q.prompts.values())
        prompts[q.source_labels].append(q.source_prompt)
    require(len(cases) == len(twins) * 2 == len(mem["records"]) * 8, "wrong count")
    return cases, prompts


def audit(folder, smoke):
    mem = restore(folder, smoke)
    cases, prompts = materialize(mem)
    summary = analysis.writer_audit(mem, cases)
    require(
        summary["verified_both"] == summary["pairs"] and not summary["constant_pointer_both"], "bad reference agent"
    )
    return (
        {
            "source": sources(),
            "memory_sha": digest(mem),
            "inventory": digest([asdict(q) for q in cases]),
            "writer": summary,
            "slots": sum(map(len, prompts.values())),
            "unique": sum(len(set(v)) for v in prompts.values()),
        },
        cases,
        prompts,
    )


def check_stage(folder):
    locked = {}
    seen = set()
    for smoke in (True, False):
        desc, _, prompts = audit(folder, smoke)
        texts = {p for group in prompts.values() for p in group}
        require(seen.isdisjoint(texts), "smoke overlap")
        seen.update(texts)
        locked["smoke" if smoke else "registered"] = desc
        print(json.dumps(desc, sort_keys=True))
    f = folder / "audit.json"
    if f.exists():
        require(read(f) == locked, "changed corpus or source")
    else:
        write_json(f, locked)


def boundaries(tok, names, texts):
    labels = [tok.encode(w, add_special_tokens=False) for w in names]
    require(len(set(map(tuple, labels))) == len(names) and all(len(z) == 1 for z in labels), "label tokens")
    maximum = 0
    for i in range(0, len(texts), 128):
        batch = texts[i : i + 128]
        tokens = tok(batch, add_special_tokens=False)["input_ids"]
        maximum = max(maximum, max(map(len, tokens)))
        for text in batch:
            body = text.removeprefix(CHAT_PREFIX).removesuffix(CHAT_SUFFIX)
            require(
                text
                == tok.apply_chat_template(
                    [{"role": "user", "content": body}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                "chat template mismatch",
            )
        for w, z in zip(names, labels, strict=True):
            extended = tok([text + w for text in batch], add_special_tokens=False)["input_ids"]
            require(all(a + z == b for a, b in zip(tokens, extended, strict=True)), "token boundary")
    require(maximum <= 512, "refuse truncation")
    return [z[0] for z in labels], maximum


def collect(cases, table):
    rows = []
    for q in cases:
        scores = {}
        tokens = {}
        for k, text in {**q.prompts, "direct": q.source_prompt}.items():
            z, n = table[text]
            scores[k] = z[:2] if k == "direct" else z
            tokens[k] = n
            require(0 < n <= 512, "bad length")
        rows.append({**q.row, "logits": scores, "tokens": tokens})
    return rows


def verify(root, folder, mode, cache=False):
    out = root / mode
    meta = read(out / "manifest.json")
    r = read(out / "result.json")
    desc, cases, prompts = audit(folder, mode == "smoke")
    require(
        meta["inventory"] == desc == read(folder / "audit.json")[mode] and digest(meta) == r["manifest"], "bad manifest"
    )
    rows = list(map(json.loads, (out / "rows.jsonl").read_text().splitlines()))
    require(digest(rows) == r["rows"], "bad rows")
    table = {}
    for q, row in zip(cases, rows, strict=True):
        for a, p in {**q.prompts, "direct": q.source_prompt}.items():
            table[p] = (row["logits"][a], row["tokens"][a])
    require(digest(table) == r["lookup"] and collect(cases, table) == rows, "score identity failed")
    if cache:
        checked = {}
        for names, texts in prompts.items():
            checked.update(CachedScores(out / names[0], 16, None)(texts))
        require(collect(cases, checked) == rows, "cache verification failed")
    require(analysis.summarize(rows) == r["outcome"], "summary mismatch")
    print("verified", mode, len(rows), len(table), flush=True)
    return meta["contract"]


def execute(host, contract, root, folder, mode):
    import torch

    if mode == "registered":
        require(verify(root, folder, "smoke") == contract, "different smoke")
    out = root / mode
    out.mkdir(exist_ok=True, parents=True)
    desc, cases, prompts = audit(folder, mode == "smoke")
    require(desc == read(folder / "audit.json")[mode], "not sealed")
    labels = {names[0]: boundaries(host.tok, names, sorted(set(texts))) for names, texts in prompts.items()}
    meta = {"contract": contract, "inventory": desc, "labels": {n: [v, m] for n, (v, m) in labels.items()}}
    seal(out, meta)
    if (out / "result.json").exists():
        return verify(root, folder, mode)
    table = {}
    start = time.time()
    unique = 0
    tokens = 0
    for names, texts in prompts.items():
        ids = labels[names[0]][0]
        # CachedScores stores triples. For the binary report probe a repeated final index is
        # padding only, removed before any decision; never a candidate or a probability.
        readout = ModelScores(host, 512)
        readout.ids = torch.tensor([*ids, *([ids[-1]] if len(ids) == 2 else [])], device=host.device)
        loc = out / names[0]
        loc.mkdir(exist_ok=True)
        cache = CachedScores(loc, 16, readout)
        results = cache(texts)
        require(table.keys().isdisjoint(results), "probe alias")
        table.update({p: (z[: len(names)], n) for p, (z, n) in results.items()})
        unique += cache.fresh
        tokens += cache.tokens
    end = time.time()
    rows = collect(cases, table)
    outcome = analysis.summarize(rows)
    atomic(out / "rows.jsonl", "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))
    write_json(
        out / "result.json",
        {
            "outcome": outcome,
            "manifest": digest(meta),
            "rows": digest(rows),
            "lookup": digest(table),
            "fresh": unique,
            "tokens": tokens,
            "start": start,
            "end": end,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "pin": host.pin(),
        },
    )
    verify(root, folder, mode)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="authority")
def main(cfg):
    mode = cfg.mode
    root = Path(cfg.root).resolve()
    folder = root / "prior"
    require(mode in ("write", "check", "verify", "smoke", "registered"), "bad stage")
    if mode == "write":
        return write_stage(folder)
    if mode == "check":
        return check_stage(folder)
    if mode == "verify":
        require(verify(root, folder, "smoke") == verify(root, folder, "registered"), "contract mismatch")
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
    execute(host, contract, root, folder, mode)


if __name__ == "__main__":
    main()
