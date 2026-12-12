"""Two fixed tests plus a privileged activation diagnostic. See PROTOCOL.md."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import asdict, replace
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT, seal
from lab.decision_replay.scorer import CachedScores, ModelScores, atomic, digest, write_json
from lab.invariance.render import require
from lab.local_reference.world import CHAT_PREFIX, CHAT_SUFFIX

from . import analysis, latent
from .world import ARMS, NAMES, TAIL, chat, trials

HERE = Path(__file__).parent


def sources():
    paths = [
        *HERE.glob("*.py"),
        HERE / "PROTOCOL.md",
        ROOT / "configs/why.yaml",
        *[
            ROOT / path
            for path in (
                "lab/invariance/render.py",
                "lab/decision_replay/scorer.py",
                "lab/decision_replay/run.py",
                "lab/local_reference/world.py",
                "lab/latent_scope/intervention.py",
                "src/platokey/models.py",
                "src/platokey/hooks.py",
                "src/platokey/stats.py",
            )
        ],
    ]
    return digest({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def mixed_controls(mirrors):
    from .mirror import DOMAIN, _holds

    seen = set()

    for m in mirrors:
        if m.side not in ("high", "low") or m.form != "chain" or m.direction != "asc":
            continue
        text, n = re.subn(rf"(?i)(if ){m.hi} < (\w+)", rf"\1\2 > {m.hi}", m.text)
        require(n == 1, "unmatched mixed clause")
        control = replace(m, direction="mixed", text=text)
        # The original 3-clause partition was already validated. Check the changed predicate independently.
        ident = re.search(rf"(?i)if (\w+) > {m.hi}\b", text).group(1)
        if (ident, m.hi) not in seen:
            require(
                all(
                    _holds(f"{ident} > {m.hi}", ident, v)[0] == _holds(f"{m.hi} < {ident}", ident, v)[0] for v in DOMAIN
                ),
                "mixed semantic change",
            )
            seen.add((ident, m.hi))
        yield control


@lru_cache(maxsize=2)
def inventory(smoke):
    from .mirror import cases

    tasks = trials(smoke)
    mirrors = cases(smoke)
    probes = [t for t in tasks if t.step == 1]
    require((len(tasks), len(mirrors), len(probes)) == ((24, 208, 8) if smoke else (384, 4992, 128)), "wrong inventory")
    mirrors = mirrors + list(mixed_controls(mirrors))
    require(len(mirrors) == (256 if smoke else 6144), "mixed inventory")
    prompts = [t.prompt(a) for t in tasks for a in ARMS] + [chat(m.text) for m in mirrors]
    extras = []
    for case in probes:
        pre, fields, tail = case.latent()
        extras.extend(pre + x + TAIL + tail for x in fields)
    require(not set(prompts).intersection(extras), "overlap")
    sha = digest([prompts, extras, [t.record() for t in tasks], [asdict(m) for m in mirrors]])
    return tasks, mirrors, probes, prompts, extras, sha


def validate(tok, smoke):
    _, _, probes, prompts, extras, _ = inventory(smoke)
    enc = lambda a: tok.encode(a, add_special_tokens=False)
    labels = [enc(x) for x in NAMES]
    require(all(len(z) == 1 for z in labels) and len(set(map(tuple, labels))) == 3, "bad destination labels")
    maximum = 0
    texts = sorted(set(prompts + extras))
    for i in range(0, len(texts), 256):
        batch = texts[i : i + 256]
        for s in batch:
            body = s.removeprefix(CHAT_PREFIX).removesuffix(CHAT_SUFFIX)
            actual = tok.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            require(actual == s, "chat template mismatch")
        ids = tok(batch, add_special_tokens=False)["input_ids"]
        maximum = max(maximum, max(map(len, ids)))
        for word, label in zip(NAMES, labels, strict=True):
            complete = tok([t + word for t in batch], add_special_tokens=False)["input_ids"]
            require(all(a + label == b for a, b in zip(ids, complete, strict=True)), "bad continuation")
    for t in probes:
        latent.aligned(tok, t)
    require(maximum <= 512, "refuse truncation")
    return [z[0] for z in labels], maximum


def build(smoke, table):
    tasks, mirrors, *_ = inventory(smoke)
    data = []
    reflected = []
    for t in tasks:
        scores = {}
        tokens = {}
        for a in ARMS:
            scores[a], tokens[a] = table[t.prompt(a)]
        data.append({**t.record(), "logits": scores, "tokens": tokens})
    for case in mirrors:
        d = asdict(case)
        text = d.pop("text")
        values, length = table[chat(text)]
        reflected.append({**d, "logits": values, "tokens": length})
    return data, reflected


def summarize(rows, mirrors, states):
    return {
        "feedback": analysis.transfer(rows),
        "boundary": analysis.boundary(mirrors),
        "latent": analysis.latent(states),
    }


def read(path):
    return json.loads(path.read_text())


def verify(out, cache=False):
    meta = read(out / "manifest.json")
    r = read(out / "result.json")
    smoke = meta["smoke"]
    tasks, mirrors, probes, prompts, _, sha = inventory(smoke)
    require(
        r["manifest"] == digest(meta) and meta["source"] == sources() and meta["inventory"] == sha,
        "source or protocol changed",
    )
    data = {
        k: list(map(json.loads, (out / (k + ".jsonl")).read_text().splitlines()))
        for k in ("feedback", "boundary", "latent")
    }
    require(digest(data) == r["rows"], "damaged score grid")
    table = {}
    for t, row in zip(tasks, data["feedback"], strict=True):
        for a in ARMS:
            table[t.prompt(a)] = (row["logits"][a], row["tokens"][a])
    for m, row in zip(mirrors, data["boundary"], strict=True):
        table[chat(m.text)] = (row["logits"], row["tokens"])
    require(
        r["text_sha"] == digest(table) and digest(build(smoke, table)) == digest([data["feedback"], data["boundary"]]),
        "text mapping changed",
    )
    if cache:
        require(digest(CachedScores(out, 16, None)(prompts)) == digest(table), "cache mismatch")
    for t, row in zip(probes, data["latent"], strict=True):
        require(
            all(row[k] == v for k, v in t.record().items()) and row["end"] - row["start"] > 7 and row["tokens"] <= 512,
            "latent mismatch",
        )
    require(r["results"] == summarize(data["feedback"], data["boundary"], data["latent"]), "summary changed")
    print("verified", smoke, {k: len(v) for k, v in data.items()}, "unique", len(table), flush=True)
    return meta


def execute(root, smoke, host, contract):
    if not smoke:
        prev = verify(root / "smoke")
        require(prev["smoke"] and prev["contract"] == contract, "different smoke")
    _tasks, _mirrors, probes, prompts, _extras, sha = inventory(smoke)
    labels, maximum = validate(host.tok, smoke)
    meta = {
        "source": sources(),
        "inventory": sha,
        "smoke": smoke,
        "contract": contract,
        "ids": labels,
        "max_tokens_seen": maximum,
    }
    out = root / ("smoke" if smoke else "registered")
    out.mkdir(exist_ok=True, parents=True)
    seal(out, meta)
    if (out / "result.json").exists():
        return verify(out)
    reader = ModelScores(host, 512)
    reader.ids = torch.tensor(labels, device=host.device)
    cached = CachedScores(out, 16, reader)
    start = time.time()
    table = cached(prompts)
    mid = time.time()
    states = latent.measure(host, probes, labels)
    end = time.time()
    data, reflect = build(smoke, table)
    rows = {"feedback": data, "boundary": reflect, "latent": states}
    for k, v in rows.items():
        atomic(out / (k + ".jsonl"), "".join(json.dumps(z, allow_nan=False, sort_keys=True) + "\n" for z in v))
    write_json(
        out / "result.json",
        {
            "manifest": digest(meta),
            "host": host.pin(),
            "text_sha": digest(table),
            "unique": len(table),
            "fresh": cached.fresh,
            "tokens": cached.tokens,
            "slots": len(prompts),
            "probes": len(probes),
            "rows": digest(rows),
            "text_start": start,
            "latent_start": mid,
            "end": end,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "results": summarize(data, reflect, states),
        },
    )
    return verify(out)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="why")
def main(cfg):
    mode = cfg.mode
    root = Path(cfg.root).resolve()
    require(mode in ("check", "smoke", "registered", "verify"), "bad mode")
    if mode == "verify":
        for name in ("smoke", "registered"):
            verify(root / name)
        return
    if mode == "check":
        first = inventory(True)
        second = inventory(False)
        require(set(first[3] + first[4]).isdisjoint(second[3] + second[4]), "smoke overlap")
        for x in (first, second):
            print("inventory", x[-1], len(x[3]), len(set(x[3])), len(x[4]))
        return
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
    execute(root, mode == "smoke", host, contract)


if __name__ == "__main__":
    main()
