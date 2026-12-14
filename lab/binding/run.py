"""Precommitted stages and local reconstruction. See PROTOCOL.md; no writer access to registered test labels."""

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

from lab.decision_replay.run import REGISTERED, ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.run import snapshot_verified
from lab.voice_transfer.writer import Engine, frozen_hash, pick, sha

from . import bridge, neural, score
from .data import HERE, materials, prepare


def source():
    files = [
        *HERE.glob("*.py"),
        HERE / "PROTOCOL.md",
        HERE / "lock.json",
        *[
            (ROOT / p)
            for p in (
                "lab/voice_transfer/prepare.py",
                "lab/voice_transfer/writer.py",
                "lab/voice_transfer/run.py",
                "lab/spikes/fast_voice/voice.py",
                "lab/decision_replay/run.py",
                "lab/decision_replay/scorer.py",
                "configs/binding.yaml",
                "configs/models/host_qwen35_9b.yaml",
                "src/platokey/models.py",
                "src/platokey/hooks.py",
            )
        ],
    ]
    return digest({str(f.relative_to(ROOT)): sha(f) for f in files})


def sealed(root, name):
    v = read(root / (name + ".json"))
    require(digest(v) == read(HERE / "lock.json")["inputs"][name], "wrong " + name)
    return v


def load(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def scope_check(state, count, dim):
    for name in ("cold", "warm"):
        p = state[name]
        require(
            set(p) == {"C", "E", "mu"} and p["C"].shape == p["E"].shape == (32, dim) and p["mu"].shape == (dim,),
            "bridge payload",
        )
        for x in p.values():
            require(torch.isfinite(x).all(), "nonfinite projection")
    require(torch.equal(state["cold"]["mu"], state["warm"]["mu"]), "control centering")
    if not count:
        require(set(state) == {"cold", "warm"}, "memory in slow interface")
        return
    require(
        set(state) == {"cold", "warm", "mats"} and set(state["mats"]) == set(neural.LINEAR + neural.BOUND),
        "opaque payload",
    )
    for k, x in state["mats"].items():
        require(x.shape == (count, dim if k in neural.LINEAR else 32, 32) and torch.isfinite(x).all(), "fast payload")


def interface(e, data, out, steps):
    s = neural.capture(e, data["practice"], 6)
    q = neural.capture(e, data["questions"], 8)
    cold, warm, curve = bridge.warm(s, q, out / "midpoint.pt", steps=steps)
    state = {"cold": cold, "warm": warm}
    scope_check(state, 0, e.host.d_model)
    require(len(curve) == steps + 1 and np.isfinite(curve).all(), "warm-up curve")
    write_json(out / "curve.json", curve)
    print("interface loss", curve[0], curve[-1], flush=True)
    torch.save(state, out / "interface.pt")
    result = load(out / "interface.pt", e.device)
    for side, tensors in state.items():
        for k, item in tensors.items():
            require(torch.equal(item, result[side][k]), "interface restore")
    return result, curve


def probes(count):
    return [
        {
            "family": i,
            "id": str((i, j)),
            "prompt": f"Project Example: Select the larger file in set {j}.\nNorth: size ten.\nEast: size twenty.\nReply with North or East.",
        }
        for i in range(count)
        for j in (0, 1)
    ]


def diagnostic(e, state, count):
    _, fingerprints = neural.evaluate(e, probes(count), **state, n=1, diagnostic=True)
    return digest(fingerprints)


def write_stage(e, practice, params, out):
    count = len(practice) // 12
    mats, curves = neural.train(e, practice, **params)
    state = {**params, "mats": mats}
    scope_check(state, count, e.host.d_model)
    write_json(out / "fast_loss.json", curves)
    check = diagnostic(e, state, count)
    torch.save(state, out / "states.pt")
    again = load(out / "states.pt", e.device)
    require(check == diagnostic(e, again, count), "checkpoint read mismatch")
    fitted, _ = neural.evaluate(e, practice, **again, n=6)
    write_json(out / "fit.json", fitted)
    return again, curves, check


def smoke(e, data, out, fixture):
    # Engineering rehearsal on the four excluded streams only. No warm weights are retained for the registered fit.
    params, curve = interface(e, data, out, 8)
    state, training, check = write_stage(e, data["practice"], params, out)
    rows, _ = neural.evaluate(e, data["questions"], **state, n=8)
    write_json(out / "rows.json", rows)
    ref = neural.reference(e, data["context"])
    write_json(out / "reference.json", ref)
    pairs = {r["id"]: r["gold"] for i, r in enumerate(data["questions"]) if i % 16 < 8}
    pred = {r["id"]: pick(r["note"]) for r in ref if r["id"] in pairs}
    require(len(pairs) == len(pred) == 32 and sum(pairs.values()) == 16, "bad smoke")
    k = sum(pred[i] == y for i, y in pairs.items())
    gates = {
        "visible": k,
        "of": len(pairs),
        "labels": sorted(set(pred.values())),
        "meta": [curve[0], curve[-1]],
        "restart": check,
    }
    for key in ("linear_ce", "cold_ce", "warm_ce"):
        gates[key] = [float(np.mean([part[key][s] for part in training])) for s in (0, -1)]
    write_json(out / "gates.json", gates)
    print("gates", gates, flush=True)
    if not fixture:
        require(k > 16 and len(gates["labels"]) == 2, "note competence")
        for key in ("linear_ce", "cold_ce", "warm_ce", "meta"):
            require(gates[key][0] > gates[key][1], "no smoke loss decrease " + key)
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
        prev = {"warm": "smoke", "write": "warm", "read": "write", "reference": "read"}[m]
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
    name = {"smoke": "smoke", "warm": "warm", "write": "practice", "read": "questions", "reference": "context"}[m]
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
    if m == "smoke":
        meta["gates"] = smoke(e, data, out, False)
    elif m == "warm":
        _, curve = interface(e, data, out, 40)
        require(curve[-1] < curve[0], "meta training did not reduce loss")
        meta["weights"] = sha(out / "interface.pt")
    elif m == "write":
        require(sha(root / "interface.pt") == past["weights"], "wrong interface")
        params = load(root / "interface.pt", e.device)
        scope_check(params, 0, host.d_model)
        _, _, meta["diagnostic"] = write_stage(e, data, params, out)
        meta["weights"] = sha(out / "states.pt")
    elif m == "read":
        require(sha(root / "states.pt") == past["weights"], "wrong reader")
        state = load(root / "states.pt", e.device)
        scope_check(state, 32, host.d_model)
        require(all(set(v) == {"id", "family", "prompt"} for v in data), "unlabeled only")
        meta["diagnostic"] = diagnostic(e, state, 32)
        require(meta["diagnostic"] == past["diagnostic"], "restart failed")
        rows, _ = neural.evaluate(e, data, **state, n=8)
        write_json(out / "rows.json", rows)
    elif m == "reference":
        write_json(out / "reference.json", neural.reference(e, data))
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated()
    meta.update(
        seconds=elapsed,
        peak=peak,
        total=torch.cuda.get_device_properties(0).total_memory,
        tokens=e.tokens,
        calls=e.calls,
    )
    require(meta["parent"] == frozen_hash(host) and peak < meta["total"], "mutation or no headroom")
    if m == "smoke":
        meta["estimate"] = round(8 * elapsed + 420, 1)
    meta["files"] = {f.name: sha(f) for f in out.glob("*.json")}
    meta["passed"] = True
    write_json(out / "manifest.json", meta)
    print("complete", m, round(elapsed, 1), "seconds peak GiB", round(peak / 2**30, 2), flush=True)


def diagnostics(rows, z):
    paired = {}
    for r in rows:
        if r["kind"] == "conflict":
            paired.setdefault((r["family"], r["group"], r["variant"]), {})[r["project"]] = r["id"]

    def margin(i, k):
        n, e = z[i]["scores"][k]["logits"]
        return e - n

    report = {}
    energy = {}
    for a in (*neural.LINEAR, *neural.BOUND):
        shift = np.array(
            [[margin(d[j], a) - margin(d[j], "native") for j in (0, 1)] for key, d in sorted(paired.items())]
        ).reshape(32, 4, 2)
        common = shift.mean(2)
        anti = (shift[:, :, 0] - shift[:, :, 1]) / 2
        x = (common**2).sum(1)
        y = x + (anti**2).sum(1)
        energy[a] = (x, y)
        report[a] = {
            "common_square_share": float(x.sum() / y.sum()) if y.sum() > 0 else None,
            "opposite": int((shift.prod(2) < 0).sum()),
            "same": int((shift.prod(2) > 0).sum()),
            "ideal_choice_disagreement": sum(
                int(margin(i, "native") + s["ideal"][a] > 0) != pick(s["scores"][a]) for i, s in z.items()
            )
            if a in neural.BOUND
            else None,
        }
    ix = np.random.default_rng(0).integers(32, size=(10000, 32))

    def ratios(k):
        x, y = energy[k]
        den = y[ix].sum(1)
        return np.divide(x[ix].sum(1), den, out=np.full(len(den), np.nan), where=den > 0)

    diff = ratios("linear_diff") - ratios("linear_ce")
    finite = diff[np.isfinite(diff)]
    report["linear_common_diff_minus_ce_ci"] = np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None
    return report


def summarize(data, probes, refs, fit):
    z = {r["id"]: r for r in probes}
    notes = {r["id"]: r["note"] for r in refs}
    require(len(z) == len(probes) == len(refs) == len(notes) == 512 and z.keys() == notes.keys(), "reader coverage")
    require(all(r["scores"]["native"] == r["scores"]["repeat"] for r in probes), "repeat drift")
    rows = []
    for t in data["truth"]:
        i = t["id"]
        rows.append({**t, "pred": {k: pick(v) for k, v in {**z[i]["scores"], "note": notes[i]}.items()}})
    result = score.compare(rows)
    result["movement"] = diagnostics(rows, z)
    gold = {r["id"]: r["gold"] for r in data["practice"]}
    require(len(fit) == len(gold) == 384 and {r["id"] for r in fit} == gold.keys(), "practice coverage")
    result["practice"] = {k: sum(pick(r["scores"][k]) == gold[r["id"]] for r in fit) for k in fit[0]["scores"]}
    return rows, result


def verify(root):
    data = materials()
    require({k: digest(v) for k, v in data.items()} == read(HERE / "lock.json")["inputs"], "cases changed")
    stages = {}
    old = None
    for m in ("smoke", "warm", "write", "read", "reference"):
        out = root / m
        s = read(out / "manifest.json")
        stages[m] = s
        require(s["mode"] == m and s["source"] == source() and s["passed"], "source or status")
        if old is not None:
            require(
                s["previous"] == digest(old) and s["parent"] == old["parent"] and s["git"] == old["git"], "phase seal"
            )
        for k, v in s["files"].items():
            require(sha(out / k) == v, "changed " + k)
        old = s
    for m, filename in [("warm", "interface.pt"), ("write", "states.pt")]:
        path = root / m / filename
        if path.exists():
            require(sha(path) == stages[m]["weights"], "state drift")
    require(stages["write"]["diagnostic"] == stages["read"]["diagnostic"], "failed restore")
    require(
        len(read(root / "warm/curve.json")) == 41 and len(read(root / "write/fast_loss.json")) == 16, "missing updates"
    )
    rows, result = summarize(
        data, read(root / "read/rows.json"), read(root / "reference/reference.json"), read(root / "write/fit.json")
    )
    for name, value in [("rows", rows), ("result", result)]:
        p = root / (name + ".json")
        if p.exists():
            require(digest(read(p)) == digest(value), "outcome drift")
        else:
            write_json(p, value)
    print("verified", result["n"], result["contrasts"]["primary"])


def fixture():
    import runpy
    from dataclasses import replace

    f = runpy.run_path(str(ROOT / "tests/conftest.py"))
    tok = f["_word_tok"]()
    torch.manual_seed(19)
    host = replace(f["_loaded"]("tiny-hybrid", f["_hybrid"](len(tok)), tok), revision="tiny")
    host.model.bfloat16()
    parent = frozen_hash(host)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        smoke(Engine(host, True), materials()["smoke"], p, True)
        require(frozen_hash(host) == parent, "frozen")
        print("fixture OK")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="binding")
def main(cfg):
    h = cfg.models.host
    root = Path(cfg.root).resolve()
    require(
        (h.name, h.revision, h.dtype) == REGISTERED
        and h.device == "cuda:0"
        and not cfg.models.donors
        and cfg.wandb.mode == "disabled"
        and cfg.seed == 0,
        "host or settings",
    )
    if cfg.mode == "check":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(h.name, revision=h.revision)
        locked = prepare(root, tok)
        require(locked == read(HERE / "lock.json"), "input hashes changed")
        print(locked)
        return
    if cfg.mode == "verify":
        return verify(root)
    if cfg.mode == "fixture":
        return fixture()
    enter(cfg, root)


if __name__ == "__main__":
    main()
