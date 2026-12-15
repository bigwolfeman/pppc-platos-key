"""Field crossover. See PROTOCOL.md. The registered answer key stays outside GPU stages."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from lab.binding import bridge
from lab.decision_replay.run import REGISTERED, ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.run import snapshot_verified
from lab.voice_transfer.writer import Engine, frozen_hash, sha

from . import data, learner
from .data import HERE, LABELS

INTERFACE = "3c02689b34c5ce5f234a16413adac4e449aa9d906866f918d31dbf0248e98df9"
BASE = "9678f43119766dc0f06705c306b56cd3bbed856bbac54514a582d5ec2c23fff0"


def source():
    files = [
        *HERE.glob("*.py"),
        *HERE.glob("*.json"),
        HERE / "PROTOCOL.md",
        *[
            ROOT / k
            for k in (
                "configs/field_views.yaml",
                "lab/evidence_width/learner.py",
                "configs/models/host_qwen35_9b.yaml",
                "lab/meaning/cases.py",
                "lab/meaning/learner.py",
                "lab/meaning/score.py",
                "lab/voice_transfer/prepare.py",
                "lab/voice_transfer/writer.py",
                "lab/voice_transfer/run.py",
                "lab/binding/data.py",
                "lab/binding/neural.py",
                "lab/binding/bridge.py",
                "lab/lexical_binding/compare.py",
                "lab/decision_replay/run.py",
                "lab/decision_replay/scorer.py",
                "src/platokey/hooks.py",
                "src/platokey/models.py",
                "lab/spikes/fast_voice/voice.py",
            )
        ],
    ]
    return digest({str(p.relative_to(ROOT)): sha(p) for p in files})


def sealed(root, name):
    v = read(root / (name + ".json"))
    require(digest(v) == read(HERE / "lock.json")["inputs"][name], "wrong " + name)
    return v


def ordered(rows):
    return sorted([r for r in rows if r["distinct"]], key=lambda r: (r["stream"], (r["t"] - 1) // 20, len(r["prompt"])))


def train(e, rows, params, out, smoke=False):
    work = ordered(rows)
    f, rec, log = learner.extract(e, work, params, 4, smoke)
    states, stats = learner.writer(work, f, rows)
    write_json(out / "rows.json", rec)
    write_json(out / "fit.json", stats)
    torch.save(states, out / "states.pt")
    restored, check = learner.restore(out / "states.pt", e.host.d_model)
    require(check == digest({k: v["reconstructed"] for k, v in stats.items()}), "reload")
    return restored, check, stats, rec, log


def serve(e, rows, params, states, multi):
    work = ordered(rows)
    require(all("reward" not in r for r in rows), "label in reader")
    f, rec, log = learner.extract(e, work, params, 4 if multi else 1)
    outputs = learner.predict(e, work, f, rec, states, multi)
    return outputs, log


def development(e, rows, params, out):
    states, check, stats, rec, _ = train(e, rows, params, out, True)
    curve = stats["smoke-20"]["loss"]
    require(sum(curve[-1]) < sum(curve[0]), "loss did not decrease")
    y = {r["id"]: r["reward"][1] for r in rows}
    p = [int(r["margins"]["native"] > 0) for r in rec]
    k = sum(a == y[r["id"]] for a, r in zip(p, rec, strict=True))
    require(e.fixture or (len(set(p)) == 2 and k > 10), "native smoke")
    clean = [{"id": r["id"], "stream": "smoke", "t": 20, "distinct": True, "prompt": r["prompt"]} for r in rows]
    one, _ = serve(e, clean, params, states, False)
    multi, _ = serve(e, clean, params, states, True)
    require([r["native"] for r in one] == [r["native"] for r in multi], "independent reads")
    padded = [
        dict(r, prompt=r["prompt"].replace("Context: ", "Context: " + ("One plain blue marker. " * 78)))
        for r in clean[:16]
    ]
    _, cost = serve(e, padded, params, states, False)
    return {"correct": k, "total": len(rows), "loss_start": curve[0], "loss_end": curve[-1], "resume": check}, cost


def enter(cfg, root):
    from platokey.models import load as host_load

    m = cfg.mode
    out = root / m
    out.mkdir(exist_ok=False)
    require(not (root / "truth.json").exists(), "examiner present")
    meta = {
        "mode": m,
        "source": source(),
        "git": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "versions": {k: version(k) for k in ("hydra-core", "torch", "transformers", "numpy", "accelerate")},
    }
    require(
        not subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip(),
        "source changed",
    )
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "GPU")
    if m != "smoke":
        prev = {"write": "smoke", "read": "write", "multi": "read"}[m]
        past = read(root / (prev + "-seal.json"))
        require(
            past["mode"] == prev
            and past["passed"]
            and digest(past) == os.environ.get("PREVIOUS_SEAL")
            and past["git"] == meta["git"]
            and past["source"] == meta["source"],
            "invalid preceding stage",
        )
        meta["previous"] = digest(past)
    name = {"smoke": "smoke", "write": "practice", "read": "questions", "multi": "questions"}[m]
    allowed = {name + ".json"}
    if m != "smoke":
        allowed.add(prev + "-seal.json")
    require({p.name for p in root.glob("*.json")} == allowed, "unintended exposure")
    rows = sealed(root, name)
    write_json(out / "start.json", meta)
    start = time.monotonic()
    torch.manual_seed(0)
    host = host_load(cfg.models.host)
    e = Engine(host)
    e.labels = [host.tok.encode(l, add_special_tokens=False)[0] for l in LABELS]
    require(
        host.pin()["commit"] in (None, REGISTERED[1])
        and snapshot_verified()
        and e.labels == read(HERE / "lock.json")["labels"],
        "pin",
    )
    meta.update(
        host=host.pin(),
        parent=frozen_hash(host),
        gpu=torch.cuda.get_device_name(),
        setup_seconds=time.monotonic() - start,
    )
    if m != "smoke":
        require(meta["parent"] == past["parent"], "different parent")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    require(meta["parent"] == BASE, "not the original parent")
    path = ROOT / "ignored/interface.pt"
    require(sha(path) == INTERFACE, "wrong learned interface")
    params = torch.load(path, map_location=e.device, weights_only=True)
    require(
        set(params) == {"cold", "warm"} and all(set(v) == {"C", "E", "mu"} for v in params.values()),
        "no prior fast state",
    )
    if m == "smoke":
        meta["gates"], meta["load_test"] = development(e, rows, params["warm"], out)
    elif m == "write":
        _, meta["diagnostic"], stats, _, meta["cost"] = train(e, rows, params["warm"], out)
        meta["weights"] = sha(out / "states.pt")
        require(len(stats) == 56, "snapshot count")
    else:
        meta["weights"] = sha(root / "states.pt")
        require(meta["weights"] == past["weights"], "state mismatch")
        states, meta["diagnostic"] = learner.restore(root / "states.pt", host.d_model)
        require(meta["diagnostic"] == past["diagnostic"], "restart mismatch")
        rec, meta["cost"] = serve(e, rows, params["warm"], states, m == "multi")
        require(meta["cost"]["prefills"] == (4 if m == "multi" else 1) * 479, "wrong serving cost")
        write_json(out / "rows.json", rec)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated()
    meta.update(
        seconds=elapsed,
        peak=peak,
        total=torch.cuda.get_device_properties(0).total_memory,
        tokens=e.tokens,
        calls=e.calls,
        interface=INTERFACE,
    )
    require(meta["parent"] == frozen_hash(host) and peak < meta["total"], "mutation or no headroom")
    if m == "smoke":
        meta["estimate"] = round(180 * meta["load_test"]["seconds"] + 480, 1)
    meta["files"] = {f.name: sha(f) for f in out.glob("*.json")}
    meta["passed"] = True
    write_json(out / "manifest.json", meta)
    print("complete", m, round(elapsed, 1), "seconds peak GiB", round(peak / 2**30, 2), flush=True)


def fixture():
    import runpy
    from dataclasses import replace

    f = runpy.run_path(str(ROOT / "tests/conftest.py"))
    tok = f["_word_tok"]()
    torch.manual_seed(19)
    host = replace(f["_loaded"]("tiny-hybrid", f["_hybrid"](len(tok)), tok), revision="tiny")
    host.model.bfloat16()
    params = bridge.initialize({"c": torch.randn(2, 6, 2, host.d_model)})
    parent = frozen_hash(host)
    with tempfile.TemporaryDirectory() as d:
        development(Engine(host, True), data.smoke(), params, Path(d))
    require(parent == frozen_hash(host), "host")
    print("fixture ok")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="field_views")
def main(cfg):
    h = cfg.models.host
    root = Path(cfg.root).resolve()
    require(
        (h.name, h.revision, h.dtype) == REGISTERED
        and h.device == "cuda:0"
        and not cfg.models.donors
        and cfg.wandb.mode == "disabled"
        and cfg.seed == 0,
        "wrong settings",
    )
    if cfg.mode == "check":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(h.name, revision=h.revision)
        locked = data.check(root, tok)
        require(locked == read(HERE / "lock.json"), "unsealed")
        print(locked)
        return
    if cfg.mode == "fixture":
        return fixture()

    enter(cfg, root)


if __name__ == "__main__":
    main()
