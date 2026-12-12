"""Local engineering CLI. No production stream is approved in this revision."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import hydra
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT, seal
from lab.decision_replay.scorer import CachedScores, digest, write_json

from .engine import evaluate
from .reader import decision_reader
from .validation import qualify, validate

# A change here needs a new reviewed commit with the exact source and checker manifest,
# rights, power analysis and human approval of costs. No CLI override.
APPROVED_COHORTS: frozenset[str] = frozenset()


def cohort(cfg):
    if cfg.mode in ("inspect", "collect") or (cfg.mode == "verify" and cfg.manifest):
        if not cfg.manifest:
            raise ValueError("supply manifest=/path/to/cohort.json")
        streams, report = qualify(Path(cfg.manifest))
        if cfg.mode == "collect" and report["manifest_sha256"] not in APPROVED_COHORTS:
            raise ValueError("no reviewed cohort lock; no model loaded")
        return streams, report, False
    if cfg.manifest:
        raise ValueError("only inspect, verify or approved collect can read a manifest")
    from .fixtures import fixtures

    streams = fixtures()
    return (
        streams,
        {**validate(streams, development=True), "manifest_sha256": digest([asdict(s) for s in streams])},
        True,
    )


def source_hash():
    paths = [
        *Path(__file__).parent.glob("*.py"),
        ROOT / "src/platokey/stats.py",
        ROOT / "src/platokey/models.py",
        ROOT / "lab/decision_replay/scorer.py",
        ROOT / "lab/decision_replay/run.py",
    ]
    return digest({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def checkpoint(folder, key, build):
    path = folder / (digest(key) + ".json")
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["checksum"] != digest([key, saved["data"]]):
            raise ValueError("corrupt " + folder.name + " checkpoint")
        return saved["data"]
    if build is None:
        raise ValueError("missing " + folder.name + " checkpoint")
    data = build(key)
    if isinstance(data, dict) and data.get("status") == "infrastructure_error":
        raise RuntimeError("writer infrastructure failure: " + data["reason"])
    write_json(path, {"data": data, "checksum": digest([key, data])})
    return data


def pipeline(streams, development, out, batch, host=None, limit=2048):
    from .writer import make_generator, write

    if host is None:
        score = extract = count = None
    else:
        score = decision_reader(host, limit, development=development)
        generate = make_generator(host)

        def extract(evidence):
            return write(evidence, generate)

        def count(text):
            return len(host.tok.encode(text, add_special_tokens=False))

    for name in ("notes", "lengths"):
        (out / name).mkdir(exist_ok=True)
    cache = CachedScores(out, batch, score)
    start = monotonic()
    result = evaluate(
        streams,
        cache,
        lambda e: checkpoint(out / "notes", e, extract),
        lambda t: checkpoint(out / "lengths", t, count),
        development=development,
    )
    metrics = {
        "new_prompts": cache.fresh,
        "new_read_tokens": cache.tokens,
        "read_seconds": cache.seconds,
        "invocation_seconds_without_load": monotonic() - start,
    }
    return result, metrics


def verify(out, streams, development, report):
    manifest = json.loads((out / "manifest.json").read_text())
    result = json.loads((out / "result.json").read_text())
    if (
        manifest["source"] != source_hash()
        or manifest["cohort"] != report
        or manifest["development"] != development
        or result["manifest_sha256"] != digest(manifest)
    ):
        raise ValueError("manifest, cohort or source mismatch")
    data, _ = pipeline(streams, development, out, manifest["config"]["batch_size"])
    if data != result["data"]:
        raise ValueError("cached scores do not reconstruct the saved run")
    print("Reconstructed", len(data["rows"]), "rows. Writer statuses:", data["writer_status"])
    if development:
        print("Development fixture only. No scientific verdict.")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="home_followup")
def main(cfg):
    if cfg.mode not in ("check", "inspect", "smoke", "verify", "collect"):
        raise ValueError("invalid mode")
    streams, report, development = cohort(cfg)
    print(json.dumps({"development": development, "structural_only": True, **report}), flush=True)
    if cfg.mode in ("check", "inspect"):
        return
    out = Path(cfg.root).resolve()
    if cfg.mode == "verify":
        verify(out, streams, development, report)
        return
    spec = cfg.models.host
    if cfg.wandb.mode != "disabled" or cfg.models.donors or cfg.seed != 0 or cfg.batch_size <= 0 or cfg.max_tokens <= 0:
        raise ValueError("expected seed 0, one frozen model, valid batch and token limit and local logging")
    expected = (
        ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", "float32") if development else REGISTERED
    )
    if (spec.name, spec.revision, spec.dtype) != expected or (development and spec.device != "cpu"):
        raise ValueError("incorrect host for this stage")
    git = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]))
    if dirty and not development:
        raise RuntimeError("clean checkout required")
    manifest = {
        "source": source_hash(),
        "cohort": report,
        "development": development,
        "reader": "chat-bare-label" if development else "plain-space-label",
        "git": git,
        "dirty": dirty,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "versions": {k: version(k) for k in ["torch", "transformers", "numpy", "hydra-core"]},
    }
    out.mkdir(parents=True, exist_ok=True)
    seal(out, manifest)
    if not (out / "result.json").exists():
        import torch

        from platokey.models import load

        torch.manual_seed(0)
        host = load(spec)
        data, cost = pipeline(streams, development, out, cfg.batch_size, host, cfg.max_tokens)
        write_json(
            out / "result.json", {"manifest_sha256": digest(manifest), "pins": host.pin(), "cost": cost, "data": data}
        )
    verify(out, streams, development, report)


if __name__ == "__main__":
    main()
