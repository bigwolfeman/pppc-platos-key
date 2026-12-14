"""Width and multiple-view pilot. See PROTOCOL.md. The registered answer key stays outside GPU stages."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.binding import bridge
from lab.decision_replay.run import REGISTERED, ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.lexical_binding.compare import basis, vector
from lab.meaning.learner import choose_gate as calibrate
from lab.meaning.learner import margin, references
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.run import snapshot_verified
from lab.voice_transfer.writer import Engine, frozen_hash, sha

from . import cases, learner, score
from .cases import HERE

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
                "configs/evidence_width.yaml",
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


def restore(path, e, n):
    o = torch.load(path, map_location=e.device, weights_only=True)
    require(
        set(o) == {"matrices", "gate"}
        and set(o["gate"]) == {"low", "high", "threshold"}
        and set(o["matrices"]) == set(learner.KEYS),
        "unexpected payload",
    )
    require(
        all(
            x.dtype == torch.float32
            and x.shape == (n, 32 if k in ("random", "learned", "views32") else e.host.d_model, 32)
            and torch.isfinite(x).all()
            for k, x in o["matrices"].items()
        ),
        "invalid fast states",
    )
    return o


def diag(e, params, mats, gate, n):
    p = [
        {
            "family": f,
            "id": str((f, j)),
            "prompt": f"Project Example: Which example is larger in sample {j}?\nNorth: a tall building; ten floors; tag lime.\nEast: a tiny shed; one floor; tag wheat.\nReply with North or East.",
        }
        for f in range(n)
        for j in (0, 1)
    ]
    return learner.reader(e, p, params, mats, gate, 1)[1]


def write(e, practice, params, gate, out):
    mats, log = learner.writer(e, practice, params)
    write_json(out / "practice.json", log)
    n = len(practice) // 32
    h = diag(e, params, mats, gate, n)
    torch.save({"matrices": mats, "gate": gate}, out / "states.pt")
    state = restore(out / "states.pt", e, n)
    require(diag(e, params, state["matrices"], state["gate"], n) == h, "resume mismatch")
    return state["matrices"], log, h


def lexical(p, log, questions, outputs):
    # Offline: write two orthogonal project columns using the exact same labels and same native priors.
    out = {}
    test = {r["id"]: margin(r["scores"]["native"]) for r in outputs}
    for i in range(0, len(p), 32):
        items = p[i : i + 32]
        z = log["native"][i : i + 32]
        f = items[0]["family"]
        require(len(items) == 32 and all(r["family"] == f for r in items), "lexical history")
        book = basis(items)
        x = torch.stack([vector(r["prompt"], book) for r in items])
        y = torch.tensor([r["gold"] for r in items], dtype=torch.float32)
        m = torch.tensor([margin(v) for v in z])
        w = torch.zeros(x.shape[1])
        for _ in range(8):
            grad = x.T @ (torch.sigmoid(m + x @ w) - y) / len(items)
            w = w - 16 * grad
        for q in questions:
            if q["family"] == f:
                out[q["id"]] = test[q["id"]] + 2 * float(vector(q["prompt"], book) @ w)
    return out


def combine(data, practice, outputs, refs, small):
    neural = {x["id"]: x for x in outputs}
    notes = {x["id"]: x["note"] for x in refs}
    truth = data["truth"]
    require(
        len(outputs) == len(refs) == len(neural) == len(notes) == len(truth)
        and set(notes) == set(neural) == {r["id"] for r in truth},
        "incomplete reads",
    )
    words = lexical(data["practice"], practice, data["questions"], outputs)
    rows = []
    for t in truth:
        i = t["id"]
        s = neural[i]["scores"]
        require(s["native"] == s["repeat"], "native repeat failed")
        scores = {a: margin(g) for a, g in s.items()}
        vote = neural[i]["vote"]
        scores.update(
            note=margin(notes[i]), lexical=words[i], vote=vote, combined=vote + scores["views"] - scores["native"]
        )
        rows.append({**t, "scores": scores})
    return score.compare(rows, smoke=small), rows


def choose_gate(outputs, truth):
    rows = [{"id": r["id"], "scores": r["scores"], "ideal": {"rewrite": r["ideal"]["full"]}} for r in outputs]
    return calibrate(rows, truth)


def development(e, data, params, out, is_smoke, fixture=False):
    fixed = {"low": 1, "high": 1, "threshold": 0.0}
    mats, log, h = write(e, data["practice"], params, fixed, out)
    outputs, _, _ = learner.reader(e, data["questions"], params, mats, fixed)
    write_json(out / "calibration.json", outputs)
    gate = choose_gate(outputs, data["truth"])
    write_json(out / "gate.json", gate)
    if not is_smoke:
        return gate
    refs = references(e, data["context"])
    write_json(out / "reference.json", refs)
    report, _ = combine(data, log, outputs, refs, True)
    write_json(out / "result.json", report)
    labels = {r["id"]: r["gold"] for r in data["truth"] if r["group"].startswith("novel")}
    pred = {r["id"]: int(margin(r["note"]) > 0) for r in refs if r["id"] in labels}
    require(len(labels) == len(pred) == 32 and sum(labels.values()) == 16, "smoke label balance")
    k = sum(pred[i] == y for i, y in labels.items())
    loss = {key: [float(np.mean(log["losses"][key][j])) for j in (0, -1)] for key in ("learned", "full")}
    gates = {
        "note": k,
        "of": len(pred),
        "labels": sorted(set(pred.values())),
        "loss": loss,
        "diagnostic": h,
        "resume": True,
    }
    write_json(out / "gates.json", gates)
    print(gates, flush=True)
    if not fixture:
        require(
            len(gates["labels"]) == 2 and k > 16 and all(last < first for first, last in loss.values()),
            "smoke gate failed",
        )
    return gates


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
        prev = {"calibration": "smoke", "write": "calibration", "read": "write", "reference": "read"}[m]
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
    name = {
        "smoke": "smoke",
        "calibration": "calibration",
        "write": "practice",
        "read": "questions",
        "reference": "context",
    }[m]
    allowed = {name + ".json"}
    if m != "smoke":
        allowed.add(prev + "-seal.json")
    require({p.name for p in root.glob("*.json")} == allowed, "unintended exposure")
    data = sealed(root, name)
    write_json(out / "start.json", meta)
    start = time.monotonic()
    torch.manual_seed(0)
    host = host_load(cfg.models.host)
    e = Engine(host)
    require(
        host.pin()["commit"] in (None, REGISTERED[1])
        and snapshot_verified()
        and e.labels == read(HERE / "lock.json")["tokenizer"]["labels"],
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
        meta["gates"] = development(e, data, params, out, True)
    elif m == "calibration":
        meta["gate"] = development(e, data, params, out, False)
    elif m == "write":
        _, _, meta["diagnostic"] = write(e, data, params, past["gate"], out)
        meta["weights"] = sha(out / "states.pt")
        meta["gate"] = past["gate"]
    elif m == "read":
        require(sha(root / "states.pt") == past["weights"], "wrong states")
        state = restore(root / "states.pt", e, 32)
        require(state["gate"] == past["gate"], "wrong gate")
        meta["diagnostic"] = diag(e, params, state["matrices"], state["gate"], 32)
        require(meta["diagnostic"] == past["diagnostic"], "clean restart mismatch")
        outputs, _, meta["read_seconds"] = learner.reader(e, data, params, state["matrices"], state["gate"])
        write_json(out / "rows.json", outputs)
    elif m == "reference":
        write_json(out / "reference.json", references(e, data))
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
        meta["estimate"] = round(10 * elapsed + 420, 1)
    meta["files"] = {f.name: sha(f) for f in out.glob("*.json")}
    meta["passed"] = True
    write_json(out / "manifest.json", meta)
    print("complete", m, round(elapsed, 1), "seconds peak GiB", round(peak / 2**30, 2), flush=True)


def verify(root):
    data = cases.materials()
    require({k: digest(v) for k, v in data.items()} == read(HERE / "lock.json")["inputs"], "changed data")
    old = None
    stages = {}
    for phase in ("smoke", "calibration", "write", "read", "reference"):
        folder = root / phase
        s = read(folder / "manifest.json")
        stages[phase] = s
        require(
            s["mode"] == phase
            and s["passed"]
            and s["source"] == source()
            and s["parent"] == BASE
            and s["interface"] == INTERFACE,
            "source mismatch",
        )
        if old:
            require(s["previous"] == digest(old) and s["git"] == old["git"], "broken external seal")
        for k, v in s["files"].items():
            require(sha(folder / k) == v, "raw file changed")
        old = s
    require(stages["read"]["diagnostic"] == stages["write"]["diagnostic"], "checkpoint drift")
    if (root / "write/states.pt").exists():
        require(sha(root / "write/states.pt") == stages["write"]["weights"], "weights")
    gate = choose_gate(read(root / "calibration/calibration.json"), data["calibration"]["truth"])
    require(gate == stages["write"]["gate"] == stages["calibration"]["gate"], "calibration drift")
    log = read(root / "write/practice.json")
    outputs = read(root / "read/rows.json")
    result, rows = combine(data, log, outputs, read(root / "reference/reference.json"), False)
    result["calibrated_gain"] = gate
    for k, x in [("rows", rows), ("result", result)]:
        path = root / (k + ".json")
        if path.exists():
            require(digest(read(path)) == digest(x), "summary drift")
        else:
            write_json(path, x)
    print("verified", result["primary"], gate)


def fixture():
    import runpy
    from dataclasses import replace

    f = runpy.run_path(str(ROOT / "tests/conftest.py"))
    tok = f["_word_tok"]()
    torch.manual_seed(19)
    host = replace(f["_loaded"]("tiny-hybrid", f["_hybrid"](len(tok)), tok), revision="tiny")
    host.model.bfloat16()
    parent = frozen_hash(host)
    params = {k: bridge.initialize({"c": torch.randn(2, 6, 2, host.d_model)}) for k in ("cold", "warm")}
    with tempfile.TemporaryDirectory() as d:
        development(Engine(host, True), cases.materials()["smoke"], params, Path(d), True, True)
        require(frozen_hash(host) == parent, "host")
    print("fixture ok")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="evidence_width")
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
        locked = cases.prepare(root, tok)
        require(locked == read(HERE / "lock.json"), "unsealed")
        print(locked)
        return
    if cfg.mode == "fixture":
        return fixture()
    if cfg.mode == "verify":
        return verify(root)
    enter(cfg, root)


if __name__ == "__main__":
    main()
