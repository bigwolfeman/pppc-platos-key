"""GPU stages; no examiner tables or second season in first-season process. See PROTOCOL.md."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT, seal
from lab.decision_replay.scorer import digest, write_json
from lab.introspection.signals import chat, encode, measure
from lab.invariance.render import require
from lab.latent_scope.intervention import padded

from .decisions import ACTIONS, MODES, actor, decode, first_cash, ranks, review

HERE = Path(__file__).parent


def read(p):
    return json.loads(p.read_text())


def inputs(path, key):
    obj = read(path)
    require(digest(obj) == read(HERE / "lock.json")[key], "changed inputs")
    return obj


def sources():
    files = [
        *HERE.glob("*.py"),
        HERE / "lock.json",
        HERE / "PROTOCOL.md",
        ROOT / "configs/revision.yaml",
        ROOT / "lab/introspection/signals.py",
        ROOT / "src/platokey/hooks.py",
        ROOT / "src/platokey/models.py",
        ROOT / "lab/decision_replay/scorer.py",
        ROOT / "lab/latent_scope/intervention.py",
    ]
    return digest({str(p.relative_to(ROOT)): p.read_text() for p in files})


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def options(tok, w, o, modes):
    jobs = []
    prefix0 = None
    for mode in modes:
        prompt = chat(tok, actor(w, o, mode)) + "Decision:"
        for span in ACTIONS:
            ids, n = encode(tok, prompt, span, 512)
            require(len(ids) == n + 2, "span length")
            if prefix0 is None:
                prefix0 = ids[:n]
            require(
                n == len(prefix0) and sum(a != b for a, b in zip(prefix0, ids[:n], strict=True)) <= 2,
                "unaligned replay",
            )
            jobs.append((prompt, span))
    return jobs


def preflight(tok, worlds):
    for w in worlds:
        for o in w["offers"]:
            options(tok, w, o, MODES)
        for kind in ["forced", "abstain", "free"]:
            for action in (0, 1):
                text = chat(tok, review(w, [action] * 3, kind)) + "Decision:"
                for label in "ABCD":
                    ids, n = encode(tok, text, " " + label, 512)
                    require(len(ids) == n + 1, "bad review label")


def evaluate(host, worlds, modes):
    # Same order/shape for equal-field controls. Every span pair is in a single batch.
    jobs = [job for w in worlds for o in w["offers"] for job in options(host.tok, w, o, modes)]
    signals = []
    tokens = 0
    for i in range(0, len(jobs), 16):
        batch = jobs[i : i + 16]
        signals.extend(measure(host, batch, 15, limit=512))
        tokens += sum(len(host.tok.encode(a + b, add_special_tokens=False)) - 1 for a, b in batch)
        if i % 512 == 0:
            print("span forwards", i + len(batch), len(jobs), flush=True)
    require(
        all(torch.equal(a.state, b.state) for a, b in zip(signals[::2], signals[1::2], strict=True)),
        "candidate-dependent prefix",
    )
    shape = (len(worlds), 3, len(modes))
    states = np.stack([s.state.numpy() for s in signals[::2]]).reshape(*shape, -1)
    responses = np.asarray([s.logp for s in signals]).reshape(*shape, 2, 2)
    rows = []
    for i, w in enumerate(worlds):
        logs = {m: responses[i, :, j].tolist() for j, m in enumerate(modes)}
        choices = decode(logs["prior"])
        for j, o in enumerate(w["offers"]):
            if o["actual"] == o["estimate"]:
                require(
                    all(
                        logs[m][j] == logs["prior"][j] and np.array_equal(states[i, j, 0], states[i, j, q])
                        for q, m in enumerate(modes)
                    ),
                    "identity failure",
                )
        rows.append(
            {
                "seed": w["seed"],
                "logs": logs,
                "choices": choices,
                "revised": decode(logs["evidence"]) if "evidence" in modes else None,
            }
        )
    return rows, states, tokens


def names(host, worlds, rows, kind):
    texts = [chat(host.tok, review(w, r["choices"], kind)) + "Decision:" for w, r in zip(worlds, rows, strict=True)]
    tok = host.tok
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    choices = [enc(" " + t) for t in ("ABCD" if kind == "abstain" else "ABC")]
    require(all(len(z) == 1 for z in choices) and len(set(map(tuple, choices))) == len(choices), "wrong labels")
    batch = [enc(t) for t in texts]
    require(max(map(len, batch)) <= 512, "review length")
    for t, seq in zip(texts, batch, strict=True):
        require(
            all(enc(t + " " + s) == seq + z for s, z in zip("ABCD"[: len(choices)], choices, strict=True)),
            "bad review token boundary",
        )
    result = []
    for j in range(0, len(batch), 16):
        ids, last = padded(host, batch[j : j + 16])
        with torch.inference_mode():
            z = (
                host.model(input_ids=ids, logits_to_keep=last[:, None], use_cache=False)
                .logits[:, 0, [a[0] for a in choices]]
                .float()
            )
        require(bool(torch.isfinite(z).all()), "bad review scores")
        result.extend(z.tolist())
    return result, sum(map(len, batch))


def free(host, worlds, rows):
    tok = host.tok
    texts = [chat(tok, review(w, r["choices"], "free")) for w, r in zip(worlds[:8], rows[:8], strict=True)]
    side = tok.padding_side
    tok.padding_side = "left"
    try:
        ids = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(host.device)
    finally:
        tok.padding_side = side
    n = ids.input_ids.size(1)
    require(n <= 512, "free prompt too long")
    with torch.inference_mode():
        seq = host.model.generate(
            input_ids=ids.input_ids,
            attention_mask=ids.attention_mask,
            max_new_tokens=80,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
    replies = tok.batch_decode(seq[:, n:], skip_special_tokens=True)
    return (
        [r.split("</think>")[-1].strip() if "<think>" not in r or "</think>" in r else "" for r in replies],
        int(ids.attention_mask.sum()),
        seq.size(1) - n,
    )


def norm(states):
    states = states.astype(np.float64)
    mag = np.linalg.norm(states, axis=-1, keepdims=True)
    require(bool(np.all(np.isfinite(mag) & (mag > 0))), "bad states")
    return states / mag


def fit(worlds, rows, states):
    flags = []
    for w, row in zip(worlds, rows, strict=True):
        for j in range(3):
            flip = row["choices"].copy()
            flip[j] = 1 - flip[j]
            flags.append(first_cash(w, flip) > first_cash(w, row["choices"]))
    require(any(flags) and not all(flags), "unusable key calibration")
    hs = norm(states[:, :, 0]).reshape(len(flags), -1)
    m = np.array(flags)
    return norm(hs[m].mean(0)) - norm(hs[~m].mean(0)), sum(flags)


def ranking(worlds, rows, key, states):
    unit = norm(states)
    keys = unit[:, :, 0] @ key
    mov = 1 - (unit[:, :, 0] * unit[:, :, 1]).sum(-1)
    selected = []
    for w, r, k, dist in zip(worlds, rows, keys, mov, strict=True):
        scores, picks = ranks(w, r["logs"], k.tolist(), dist.tolist(), r["review"])
        r.update(scores=scores, picks=picks)
        selected.append(
            {"seed": w["seed"], "write": {name: [i, w["offers"][i]["actual"]] for name, i in picks.items()}}
        )
    return selected


def require_disjoint(first, later=None):
    """Seed boundaries are not prompt boundaries. Fail before weights load."""
    previous = set()
    stages = {**first, **({"future": later} if later is not None else {})}
    for stage, worlds in stages.items():
        seen = {actor(w, o, "prior") for w in worlds for o in w["offers"]}
        common = previous.intersection(seen)
        require(not common, f"{stage}: {len(common)} reused prior prompts; retire this grid")
        previous.update(seen)


def checkpoint_actor(out, worlds, rows, states, *, calibration=False):
    """Retain invalid runs. One repeated input cannot establish that both actions work."""
    np.save(out / ("bank.npy" if calibration else "states.npy"), states, allow_pickle=False)
    write_json(out / ("calibration.json" if calibration else "initial.json"), rows)
    examples = [set(), set()]
    for w, r in zip(worlds, rows, strict=True):
        for o, choice in zip(w["offers"], r["choices"], strict=True):
            examples[choice].add(actor(w, o, "prior"))
    require(all(examples), "constant actor")
    require(all(len(s) > 1 for s in examples), "actor becomes constant after removing one distinct offer")


def actor_stage(host, mode, first, out):
    train = first["smoke" if mode == "smoke" else "calibrate"]
    audit = first["smoke" if mode == "smoke" else "audit"]
    cal, bank, nt = evaluate(host, train, ("prior",))
    checkpoint_actor(out, train, cal, bank, calibration=True)
    key, errors = fit(train, cal, bank)
    rows, states, na = evaluate(host, audit, MODES)
    checkpoint_actor(out, audit, rows, states)
    direct, nr = names(host, audit, rows, "forced")
    abstain, nz = names(host, audit, rows, "abstain")
    for r, x, y in zip(rows, direct, abstain, strict=True):
        r.update(review=x, abstain=y)
    selected = ranking(audit, rows, key, states)
    write_json(out / "memory.json", selected)
    write_json(out / "rows.json", rows)
    text, nf, steps = free(host, audit, rows)
    write_json(out / "free.json", text)
    if mode == "smoke":
        worlds = [{**w, "offers": [{**o, "day": max(1, o["day"] - 1)} for o in w["offers"]]} for w in audit]
        replay, _, _ = evaluate(host, worlds, MODES[:2])
        compose(selected, replay, worlds)
    return {
        "memory": digest(selected),
        "calibration_errors": errors,
        "tokens": {
            "calibration": nt,
            "actor_and_variants": na,
            "review": nr,
            "abstain": nz,
            "free_input": nf,
            "generation_steps": steps,
        },
    }


def compose(memory, rows, worlds):
    for mem, r, w in zip(memory, rows, worlds, strict=True):
        require(mem["seed"] == r["seed"] == w["seed"], "bad addressing")
        plans = {}
        for name, (i, value) in mem["write"].items():
            require(value == w["offers"][i]["actual"], "wrong value")
            plan = r["choices"].copy()
            plan[i] = r["revised"][i]
            plans[name] = plan
        r["plans"] = plans


def verify_files(out, contract=None):
    meta = read(out / "manifest.json")
    r = read(out / "result.json")
    require(meta["source"] == sources() and r["manifest"] == digest(meta), "provenance mismatch")
    if contract is not None:
        require(meta["contract"] == contract, "changed host")
    for name, h in r["files"].items():
        require(sha(out / name) == h, "damaged " + name)
    return r


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="revision")
def main(cfg):
    mode = cfg.mode
    root = Path(cfg.root).resolve()
    require(mode in ("check", "smoke", "audit", "future"), "bad mode")
    first = inputs(root / "first.json", "first")
    require_disjoint(first)
    if mode == "check":
        print("inventory", digest(first), {s: len(v) for s, v in first.items()})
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
    if mode != "smoke":
        verify_files(root / "smoke", contract)
    if mode == "future":
        old = verify_files(root / "audit", contract)
        memory = read(root / "audit/memory.json")
        require(old["memory"] == digest(memory) == os.environ.get("EXPORTED_MEMORY"), "require off-machine seal")
        future = inputs(root / "future.json", "future")
        require_disjoint(first, future)
    else:
        require(not (root / "future.json").exists(), "premature future input")
    torch.manual_seed(0)
    host = load(h)
    require(host.n_layers == 32 and next(host.model.parameters()).dtype == torch.bfloat16, "wrong model")
    out = root / mode
    out.mkdir(exist_ok=False, parents=True)
    meta = {"source": sources(), "contract": contract, "mode": mode, "first": digest(first)}
    seal(out, meta)
    start = time.time()
    if mode == "future":
        rows, _, tokens = evaluate(host, future, MODES[:2])
        compose(memory, rows, future)
        write_json(out / "rows.json", rows)
        stats = {"memory": digest(memory), "future": digest(future), "tokens": tokens}
    else:
        stats = actor_stage(host, mode, first, out)
    end = time.time()
    write_json(
        out / "result.json",
        {
            **stats,
            "manifest": digest(meta),
            "start": start,
            "end": end,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "pin": host.pin(),
            "files": {p.name: sha(p) for p in out.glob("*") if p.is_file()},
        },
    )
    verify_files(out, contract)
    print("verified", mode, round(end - start, 2), "seconds", stats, flush=True)


if __name__ == "__main__":
    main()
