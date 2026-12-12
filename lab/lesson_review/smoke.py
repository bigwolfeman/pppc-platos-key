"""Development only. Recheck actual generated notes on historical Workshop cases."""

import json
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from lab.decision_replay.run import ROOT
from lab.decision_replay.scorer import CachedScores, digest, write_json
from lab.home_followup.reader import decision_reader, reader_gate
from lab.home_followup.run import cohort, verify

from .admission import replay_candidate


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="home_followup")
def main(cfg):
    root = Path(cfg.root).resolve()
    if cfg.mode != "smoke" or cfg.manifest:
        raise ValueError("only an existing development smoke is supported")
    manifest = json.loads((root / "manifest.json").read_text())
    expected = OmegaConf.load(ROOT / "configs/models/cpu_qwen35_08b.yaml")
    if cfg.models != expected or manifest["config"] != OmegaConf.to_container(cfg, resolve=True):
        raise ValueError("use the identical CPU smoke config")
    streams, report, dev = cohort(cfg)
    verify(root, streams, dev, report)
    (stream,) = streams
    data = json.loads((root / "result.json").read_text())["data"]
    notes = data["writings"][stream.project]
    gate = reader_gate(data["rows"])
    checks = root / "admission"
    checks.mkdir(exist_ok=True)
    if gate["status"] != "variable_labels":
        write_json(checks / "review.json", {"development": True, "gate": gate, "reviews": {}})
        raise RuntimeError(f"admission blocked: {gate}")
    # The training side sees only prior requests and the frozen notes. No score from the audit is used.
    from platokey.models import load

    host = load(cfg.models.host)
    scorer = CachedScores(checks, cfg.batch_size, decision_reader(host, cfg.max_tokens, development=True))
    statuses = {}
    for family, entry in notes.items():
        if entry["status"] == "ok":
            statuses[family] = replay_candidate(stream, family, entry["note"], scorer)
        else:
            statuses[family] = {"status": "abstention"}
    write_json(
        checks / "review.json", {"development": True, "input_hash": digest(notes), "gate": gate, "reviews": statuses}
    )
    print("Engineering checks only; never deploy:", {k: v["status"] for k, v in statuses.items()})


if __name__ == "__main__":
    main()
