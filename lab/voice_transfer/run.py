"""One-way phases for persistent activation corrections. See PROTOCOL.md."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT
from lab.decision_replay.scorer import digest, write_json

from .prepare import HERE, material, prepare, read, require, tokens
from .writer import Engine, fit, frozen_hash, measure, pick, sha


def sources():
    files = [
        *HERE.glob("*.py"),
        HERE / "lock.json",
        HERE / "PROTOCOL.md",
        *[
            ROOT / q
            for q in (
                "configs/voice_transfer.yaml",
                "configs/models/host_qwen35_9b.yaml",
                "src/platokey/models.py",
                "src/platokey/hooks.py",
                "lab/decision_replay/scorer.py",
                "lab/decision_replay/run.py",
                "lab/spikes/fast_voice/voice.py",
            )
        ],
    ]
    return digest({str(p.relative_to(ROOT)): p.read_text() for p in files})


def inputs(root, k):
    data = read(root / (k + ".json"))
    require(digest(data) == read(HERE / "lock.json")["digests"][k], "input mismatch: " + k)
    return data


def check_checkpoint(folder, meta):
    require(
        len(meta["checkpoints"]) == 128 and {p.name: sha(p) for p in folder.glob("*.pt")} == meta["checkpoints"],
        "checkpoint seal mismatch",
    )


def index(data, ids):
    result = {r["id"]: r["scores"] for r in data}
    require(len(ids) == len(data) == len(result) and result.keys() == set(ids), "id mismatch")
    for a in result.values():
        for x in a.values():
            require(
                len(x["logits"]) == len(x["ranks"]) == 2 and 0 < x["tokens"] <= 2048 and min(x["ranks"]) >= 1,
                "invalid readout",
            )
    return result


def combine(truth, neural, text, smoke):
    from .score import compare

    keys = [r["id"] for r in truth]
    n = index(neural, keys)
    t = index(text, keys)
    rows = []
    for r in truth:
        i = r["id"]
        require(n[i]["native"] == n[i]["disabled"] and set(t[i]) == {"history", "note"}, "control mismatch")
        rows.append({**r, "pred": {k: pick(v) for k, v in {**n[i], **t[i]}.items()}})
    result = compare(rows, smoke=smoke)
    for a, stats in result["arms"].items():
        ok = {}
        for r in rows:
            if r["project"] != -1:
                ok.setdefault((r["family"], r["pair"]), []).append(r["pred"][a] == r["gold"])
        require(all(len(v) == 4 for v in ok.values()), "quartet count")
        stats["both_projects"] = {"k": sum(all(v) for v in ok.values()), "n": len(ok)}
    return result, rows


def smoke(engine, data, out, folder, fixture):
    meta, log = fit(engine, data["practice"], folder, out)
    neural, checks = measure(engine, data["questions"], folder, "neural")
    text, _ = measure(engine, data["context"], folder, "text")
    practice, _ = measure(engine, data["practice"], folder, "practice")
    write_json(out / "probes.json", {"neural": neural, "context": text, "practice": practice})
    require(checks == meta["checks"], "diagnostics differ on reload")
    result, rows = combine(data["truth"], neural, text, True)
    write_json(out / "result.json", result)
    visible = [r for r in rows if r["project"] != -1]
    correct = sum(r["pred"]["note"] == r["gold"] for r in visible)
    used = {r["pred"]["note"] for r in visible}
    steps = [x for r in log for x in r["trial"].values() if x["step"]]
    gates = {
        "verified_note": correct,
        "of": len(visible),
        "labels": sorted(used),
        "steps": len(steps),
        "final_loss_lower": sum(x["after"] < x["loss"] for x in steps),
        "max_step": max([x["step"] for x in steps], default=0.0),
        "resumed": True,
    }
    write_json(out / "gates.json", gates)
    print("smoke gates", gates, flush=True)
    require(
        steps and all(x["after"] < x["loss"] and 0.003125 <= x["step"] <= 0.1 for x in steps),
        "no usable gradient steps",
    )
    if not fixture:
        require(len(used) == 2 and correct > len(visible) // 2, "visible-rule gate")
    return {"gates": gates, **meta}


def real(cfg, root):
    from platokey.models import load

    mode = cfg.mode
    folder = root / "branches"
    out = root / mode
    out.mkdir(exist_ok=False)
    require(not (root / "truth.json").exists(), "no evaluator answers on machine")
    cfg0 = OmegaConf.to_container(cfg, resolve=True)
    meta = {
        "config": cfg0,
        "source": sources(),
        "mode": mode,
        "git": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "versions": {x: version(x) for x in ["torch", "numpy", "transformers", "hydra-core", "accelerate"]},
    }
    require(
        not subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip(),
        "dirty checkout",
    )
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 GPU")
    if mode == "smoke":
        data = inputs(root, "smoke")
        folder = out / "branches"
    elif mode == "write":
        old = read(root / "smoke/manifest.json")
        require(old["passed"] and old["source"] == meta["source"] and old["git"] == meta["git"], "missing smoke")
        require(not any((root / x).exists() for x in ["questions.json", "context.json"]), "test prompts present")
        data = inputs(root, "practice")
    elif mode == "read":
        old = read(root / "writer-seal.json")
        require(
            digest(old) == os.environ.get("WRITER_SEAL")
            and old["passed"]
            and old["source"] == meta["source"]
            and old["git"] == meta["git"],
            "missing external seal",
        )
        require(
            not any((root / x).exists() for x in ["practice.json", "write", "smoke", "smoke.json", "context.json"]),
            "reader saw training or privileged data",
        )
        check_checkpoint(folder, old)
        meta["writer_seal"] = digest(old)
        data = inputs(root, "questions")
    elif mode == "references":
        old = read(root / "read/manifest.json")
        require(old["passed"] and old["source"] == meta["source"], "missing neural seal")
        data = inputs(root, "context")
        check_checkpoint(folder, read(root / "write/manifest.json"))
    else:
        raise ValueError("stage")
    write_json(out / "start.json", meta)
    start = time.monotonic()
    torch.manual_seed(0)
    host = load(cfg.models.host)
    engine = Engine(host)
    require(
        host.pin()["commit"] in (None, REGISTERED[1])
        and snapshot_verified()
        and engine.labels == read(HERE / "lock.json")["tokenization"]["labels"],
        "bad revision or action tokens",
    )
    meta.update(
        host=host.pin(),
        parent=frozen_hash(host),
        gpu=torch.cuda.get_device_name(),
        setup_seconds=time.monotonic() - start,
    )
    if mode != "smoke":
        require(old["parent"] == meta["parent"], "parent changed across stages")
    token_check = tokens(host.tok, data, 2048)
    meta["token_check"] = token_check
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    if mode == "smoke":
        meta.update(smoke(engine, data, out, folder, False))
    elif mode == "write":
        state, log = fit(engine, data, folder, out)
        meta.update(state)
        require(len(log) == 512, "write coverage")
    elif mode == "read":
        rows, checks = measure(engine, data, folder, "neural")
        write_json(out / "rows.json", rows)
        meta["checks"] = checks
        require(checks == old["checks"], "restart logits mismatch")
    else:
        text, _ = measure(engine, data, folder, "text")
        write_json(out / "rows.json", text)
        practice, _ = measure(engine, inputs(root, "practice"), folder, "practice")
        write_json(out / "practice.json", practice)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    meta.update(
        seconds=elapsed,
        calls=engine.calls,
        tokens=engine.tokens,
        peak_allocated=torch.cuda.max_memory_allocated(),
        total_memory=torch.cuda.get_device_properties(0).total_memory,
    )
    require(frozen_hash(host) == meta["parent"], "parent mutation")
    if mode == "smoke":
        require(meta["peak_allocated"] < meta["total_memory"], "no headroom")
        meta["estimate"] = round(8 * elapsed + 300, 1)
    meta["files"] = {p.name: sha(p) for p in out.glob("*.json")}
    meta["passed"] = True
    write_json(out / "manifest.json", meta)
    print(
        "finished", mode, "seconds", round(elapsed, 2), "peak GiB", round(meta["peak_allocated"] / 2**30, 2), flush=True
    )


def snapshot_verified():
    # Transformers can omit _commit_hash on composite checkpoints; require the actual pinned cache files.
    from huggingface_hub import try_to_load_from_cache

    def check(name):
        p = try_to_load_from_cache(REGISTERED[0], name, revision=REGISTERED[1])
        require(isinstance(p, str) and Path(p).is_file() and Path(p).parent.name == REGISTERED[1], "wrong pinned shard")
        return Path(p)

    check("config.json")
    check("tokenizer.json")
    index = read(check("model.safetensors.index.json"))
    for name in set(index["weight_map"].values()):
        check(name)
    return True


def fixture_child(root, name, stage):
    import runpy
    from dataclasses import replace

    torch.set_num_threads(1)
    fixture = runpy.run_path(str(ROOT / "tests/conftest.py"))
    tok = fixture["_word_tok"]()
    torch.manual_seed(192)
    host = replace(fixture["_loaded"]("fixture-" + name, fixture["_" + name](len(tok)), tok), revision="tiny")
    engine = Engine(host, fixture=True)
    original = frozen_hash(host)
    if stage == "writer":
        public = read(root / "early.json")
        meta, log = fit(engine, public, root / "branches", root)
        require(any(a["step"] for r in log for a in r["trial"].values()), "fixture did not update")
        write_json(root / "meta.json", meta)
    elif stage == "reader":
        require({p.name for p in root.iterdir()} == {"branches", "questions.json"}, "history at read time")
        x, d = measure(engine, read(root / "questions.json"), root / "branches", "neural")
        write_json(root / "neural.json", x)
        write_json(root / "checks.json", d)
    elif stage == "text":
        x, _ = measure(engine, read(root / "context.json"), root / "branches", "text")
        write_json(root / "text.json", x)
    else:
        raise ValueError(stage)
    require(frozen_hash(host) == original, "parent changed")


def fixture():
    sm = material()["smoke"]
    for name in ("dense", "hybrid"):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            view = root / "view"
            view.mkdir()

            def launch(role, view=view, name=name):
                subprocess.run(
                    [sys.executable, "-m", "lab.voice_transfer.run", "--tiny", str(view), name, role], check=True
                )

            write_json(view / "early.json", sm["practice"])
            launch("writer")
            for f in list(view.iterdir()):
                if f.name != "branches":
                    f.rename(root / f.name)
            write_json(view / "questions.json", sm["questions"])
            launch("reader")
            require(read(view / "checks.json") == read(root / "meta.json")["checks"], "failed clean restart")
            write_json(view / "context.json", sm["context"])
            launch("text")
            report, _ = combine(sm["truth"], read(view / "neural.json"), read(view / "text.json"), True)
            print(name, "fresh process checks", report["protocol"], flush=True)


def offline(root):
    data = material()
    lock = read(HERE / "lock.json")
    require({k: digest(v) for k, v in data.items()} == lock["digests"], "changed data")
    manifests = {}
    for name in ("smoke", "write", "read", "references"):
        folder = root / name
        meta = read(folder / "manifest.json")
        manifests[name] = meta
        require(meta["mode"] == name and meta["source"] == sources() and meta["passed"], "source or status mismatch")
        for filename, h in meta["files"].items():
            require(sha(folder / filename) == h, f"changed {name}/{filename}")
    for k in ("git", "parent", "source", "gpu"):
        require(len({m[k] for m in manifests.values()}) == 1, "inconsistent " + k)
    writer = manifests["write"]
    reader = manifests["read"]
    require(reader["writer_seal"] == digest(writer) and writer["checks"] == reader["checks"], "wrong writer or restart")
    if (root / "branches").exists():
        check_checkpoint(root / "branches", writer)
    require(len(writer["checkpoints"]) == 128 and len(writer["checks"]) == 32, "checkpoint inventory")
    result, rows = combine(data["truth"], read(root / "read/rows.json"), read(root / "references/rows.json"), False)
    log = read(root / "write/training.json")
    idx = {x["id"]: x for x in log}
    practice = data["practice"]
    require(len(idx) == len(log) == len(practice), "training coverage")
    ref = index(read(root / "references/practice.json"), [r["id"] for r in practice])
    info = {}
    for project in (0, 1):
        items = [r for r in practice if r["project"] == project]
        record = {"n": len(items), "correct": {}, "writes": {}}
        for arm in ("native", "protected", "after_a", "plain", "shuffled"):
            record["correct"][arm] = sum(pick(ref[r["id"]][arm]) == r["gold"] for r in items)
        for arm in ("shared", "shuffled") if project == 0 else ("protected", "plain", "shuffled"):
            accepted = []
            progress = 0
            for r in items:
                i = r["id"]
                z = idx[i]
                a = z["trial"][arm]
                require(
                    z["native"] == ref[i]["native"] and z["family"] == r["family"] and z["project"] == project,
                    "practice drift",
                )
                require(a["eligible"] == (pick(z["native"]) != r["gold"]), "practice schedule mismatch")
                if a["step"]:
                    require(
                        a["step"] in [0.1 * 0.5**k for k in range(6)]
                        and a["loss"] > a["after"]
                        and a["eligible"]
                        and pick(a["pre"]) != r["gold"],
                        "invalid write",
                    )
                    accepted.append(a)
                    progress += a["loss"] - a["after"]
                else:
                    require(a["loss"] == a["after"], "silent write")
            record["writes"][arm] = {
                "accepted": len(accepted),
                "loss_decrease_sum": progress,
                "opportunities": len(items) - record["correct"]["native"],
            }
        info[str(project)] = record
    result["practice"] = info
    result["checkpoints_on_disk"] = len(writer["checkpoints"])
    for p, obj in [(root / "result.json", result), (root / "rows.json", rows)]:
        if p.exists():
            require(read(p) == obj, "score reconstruction mismatch")
        else:
            write_json(p, obj)
    print("verified", result["protocol"], result["primary"])


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="voice_transfer")
def main(cfg):
    root = Path(cfg.root).resolve()
    h = cfg.models.host
    require(
        (h.name, h.revision, h.dtype) == REGISTERED
        and h.device == "cuda:0"
        and not cfg.models.donors
        and cfg.wandb.mode == "disabled",
        "wrong host",
    )
    require(
        (cfg.seed, cfg.layer, cfg.width, cfg.protect, cfg.radius, cfg.attempts, cfg.batch, cfg.max_tokens)
        == (0, 23, 32, 8, 0.1, 6, 4, 2048),
        "changed settings",
    )
    if cfg.mode == "fixture":
        return fixture()
    if cfg.mode == "verify":
        return offline(root)
    if cfg.mode == "check":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(h.name, revision=h.revision)
        lock = prepare(root, tok, 2048)
        require(lock == read(HERE / "lock.json"), "unregistered material")
        print("checked", lock)
        return
    real(cfg, root)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--tiny"]:
        fixture_child(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        main()
