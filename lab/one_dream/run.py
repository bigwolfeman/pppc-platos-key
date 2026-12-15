"""Sparse extraction, distinct lock and prior study hooks. See PROTOCOL.md."""

import os
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.farm_voice.run import encodings, fixture, write_features
from lab.field_views.run import BASE
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.run import snapshot_verified
from lab.voice_transfer.writer import Engine, frozen_hash, sha

HERE = Path(__file__).parent


def live(cfg, root):
    from platokey.models import load

    stage = cfg.mode
    allowed = {stage + ".json"}
    prior = None
    lock = read(HERE / "lock.json")
    start = time.monotonic()
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "dirty")
    if stage == "capture":
        allowed.add("smoke-seal.json")
        past = read(root / "smoke-seal.json")
        prior = digest(past)
        require(
            prior == os.environ["PREVIOUS_SEAL"] and past["git"] == git and past["mode"] == "smoke" and past["passed"],
            "smoke seal",
        )
    require({f.name for f in root.glob("*.json")} == allowed, "unexpected inputs")
    bank = read(root / (stage + ".json"))
    require(digest(bank) == lock[stage]["bank"], "wrong bank")
    out = root / stage
    out.mkdir(exist_ok=False)
    write_json(out / "start.json", {"config": OmegaConf.to_container(cfg, resolve=True), "git": git})
    torch.manual_seed(0)
    host = load(cfg.models.host)
    e = Engine(host)
    require(
        torch.cuda.is_bf16_supported()
        and host.pin()["commit"] in (None, REGISTERED[1])
        and snapshot_verified()
        and frozen_hash(host) == BASE,
        "wrong host",
    )
    require(encodings(host.tok, bank) == lock[stage]["encoding"], "tokenizer drift")
    torch.cuda.reset_peak_memory_stats()
    at = time.monotonic()
    m = write_features(e, bank, out, stage)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - at
    peak = torch.cuda.max_memory_allocated()
    total = torch.cuda.get_device_properties(0).total_memory
    require(peak < total and frozen_hash(host) == BASE, "memory or mutation")
    m.update(
        git=git,
        parent=BASE,
        host=host.pin(),
        previous=prior,
        setup_seconds=at - start,
        seconds=elapsed,
        peak=peak,
        total=total,
        gpu=torch.cuda.get_device_name(),
        versions={k: version(k) for k in ["torch", "numpy", "transformers", "accelerate", "hydra-core"]},
        passed=True,
    )
    if stage == "smoke":
        m["gates"] = ["repeat", "zero", "prefix", "spread", "pin", "resume", "budget"]
        m["estimate"] = round(
            350
            + elapsed
            * sum(x["tokens"] for x in lock["capture"]["encoding"].values())
            / sum(x["cost"]["tokens"] for x in m["roles"].values()),
            1,
        )
    m["files"]["start.json"] = sha(out / "start.json")
    write_json(out / "manifest.json", m)
    print("complete", stage, round(elapsed, 2), round(peak / 2**30, 2), flush=True)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="one_dream")
def main(cfg):
    host = cfg.models.host
    root = Path(cfg.root).resolve()
    require(
        (host.name, host.revision, host.dtype) == REGISTERED
        and host.device == "cuda:0"
        and not cfg.models.donors
        and cfg.seed == 0
        and cfg.wandb.mode == "disabled",
        "config",
    )
    if cfg.mode == "fixture":
        return fixture(root)
    if cfg.mode in ("lock", "check"):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(host.name, revision=host.revision)
        lock = {}
        for stage, name in [("smoke", "smoke"), ("capture", "trial")]:
            bank = read(root / name / "bank.json")
            info = read(root / (name + "-info.json"))
            require(info["bank"] == digest(bank), "inputs")
            for k, h in info["hashes"].items():
                require(digest(read(root / name / (k + ".json"))) == h, "metadata")
            info["encoding"] = encodings(tok, bank)
            lock[stage] = info
            print(stage, info["encoding"])
            write_json(root / "gpujob" / (stage + ".json"), bank)
        path = HERE / "lock.json"
        if cfg.mode == "lock":
            require(not path.exists(), "already sealed")
            write_json(path, lock)
        require(read(path) == lock, "lock mismatch")
        return
    require(cfg.mode in ("smoke", "capture"), "mode")
    live(cfg, root)


if __name__ == "__main__":
    main()
