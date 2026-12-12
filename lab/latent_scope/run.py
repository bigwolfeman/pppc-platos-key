"""Controlled BF16 intervention: see PROTOCOL.md. No generated text, training or uploads."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT, seal
from lab.decision_replay.scorer import atomic, digest, write_json

from .analysis import summarize
from .families import FAMILIES, SMOKE


def inventory():
    the_set = (*FAMILIES, SMOKE)
    requests = [q for f in the_set for q in (*f.ordinary, *f.exception)]
    if len(FAMILIES) != 24 or len(set(requests)) != 150 or len({f.key for f in the_set}) != 25:
        raise ValueError("family coverage or disjointness failed")
    if any(len(set(f.actions)) != 3 or len(f.ordinary) != 3 or len(f.exception) != 3 for f in the_set):
        raise ValueError("ambiguous family")
    return digest([asdict(f) for f in the_set])


def sources():
    paths = [
        *Path(__file__).parent.glob("*.py"),
        *[ROOT / "src/platokey" / n for n in ("models.py", "hooks.py", "stats.py")],
    ]
    return digest({p.name: p.read_text() for p in paths})


def verify(path):
    p = Path(path)
    meta = json.loads((p / "manifest.json").read_text())
    result = json.loads((p / "result.json").read_text())
    rows = [json.loads(x) for x in (p / "rows.jsonl").read_text().splitlines()]
    if (
        meta["source"] != sources()
        or meta["inventory"] != inventory()
        or digest(meta) != result["manifest_sha256"]
        or digest(rows) != result["rows_sha256"]
    ):
        raise ValueError("manifest/source mismatch or changed rows")
    families = (SMOKE,) if meta["config"]["mode"] == "smoke" else FAMILIES
    if {r["family"] for r in rows} != {f.key for f in families}:
        raise ValueError("unexpected families")
    if result["analysis"] != summarize(rows, n_families=len(families)):
        raise ValueError("analysis mismatch")
    print(f"Offline reconstruction matched for {len(rows)} rows.")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="latent_scope")
def main(cfg):
    start = time.monotonic()
    root = Path(cfg.root).resolve()
    if cfg.mode in ("verify_smoke", "verify_registered"):
        verify(root / cfg.mode.removeprefix("verify_"))
        return
    h = cfg.models.host
    if (
        (h.name, h.revision, h.dtype) != REGISTERED
        or cfg.seed != 0
        or cfg.models.donors
        or cfg.wandb.mode != "disabled"
    ):
        raise ValueError("use pinned single host, seed 0, local logging")
    inv = inventory()
    if cfg.mode == "check":
        print(f"{len(FAMILIES)} families, 576 rows, 8 arms; smoke disjoint. Fixture SHA-256 {inv}.")
        return
    if cfg.mode not in ("smoke", "registered"):
        raise ValueError("unrecognized mode")
    import torch

    from platokey.models import load

    from .intervention import label_ids, measure, validate_tokens

    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]):
        raise RuntimeError("refuse dirty tree")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    torch.manual_seed(0)
    sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    contract = {
        "source": sources(),
        "git": sha,
        "inventory": inv,
        "device": torch.cuda.get_device_name(0),
        "versions": {k: version(k) for k in ["numpy", "transformers", "torch", "hydra-core"]},
        "config": OmegaConf.to_container(cfg, resolve=True),
        "layer": 15,
        "width": 4,
    }
    out = root / cfg.mode
    out.mkdir(exist_ok=True, parents=True)
    if cfg.mode == "registered":
        verify(root / "smoke")
        prior = json.loads((root / "smoke/manifest.json").read_text())
        prior["config"]["mode"] = "registered"
        if prior != contract:
            raise ValueError("smoke contract differs")
    seal(out, contract)
    if (out / "result.json").exists():
        verify(out)
        return
    families = (SMOKE,) if cfg.mode == "smoke" else FAMILIES
    host = load(h)
    if host.n_layers != 32 or host.d_model != 4096 or next(host.model.parameters()).dtype != torch.bfloat16:
        raise ValueError("unexpected model")
    maximum = max(validate_tokens(host.tok, f, i) for i, f in enumerate(families))
    rows = []
    t0 = time.monotonic()
    for i, f in enumerate(families):
        part = out / f"family-{i:02d}.json"
        if not part.exists():
            batch = measure(host, f, i)
            write_json(part, {"rows": batch, "hash": digest(batch)})
        saved = json.loads(part.read_text())
        if digest(saved["rows"]) != saved["hash"] or any(r["family"] != f.key for r in saved["rows"]):
            raise ValueError("checkpoint mismatch")
        rows.extend(saved["rows"])
        print(f"{i + 1}/{len(families)} complete, {time.monotonic() - t0:.2f}s scoring", flush=True)
    report = summarize(rows, n_families=len(families))
    atomic(out / "rows.jsonl", "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in rows))
    write_json(
        out / "result.json",
        {
            "git": sha,
            "config": contract["config"],
            "manifest_sha256": digest(contract),
            "rows_sha256": digest(rows),
            "host": host.pin(),
            "labels": label_ids(host.tok),
            "seconds": time.monotonic() - start,
            "score_seconds": time.monotonic() - t0,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "max_length": maximum,
            "analysis": report,
        },
    )
    verify(out)
    print("full-vocab identity, order-invariant prefix and hook gates passed", flush=True)


if __name__ == "__main__":
    main()
