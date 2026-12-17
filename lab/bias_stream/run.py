"""Single raw view, retaining only pre-head state, not input text in the results."""

import hydra
import torch

from lab.active_voice.run import ROOT, execute
from lab.decision_replay.scorer import digest
from lab.query_voice.run import capture, encoding
from lab.voice_transfer.prepare import require
from lab.voice_transfer.writer import sha

from .build import HERE


def writer(e, bank, out, phase):
    meta = {"mode": phase, "bank": digest(bank), "roles": {}}
    for role in ("practice", "audit"):
        rows = bank[role]
        data, log = capture(e, rows, phase == "smoke")
        x = data["x"][:, 3].clone().contiguous()
        file = out / (role + ".pt")
        torch.save(x, file)
        require(torch.equal(x, torch.load(file, map_location="cpu", weights_only=True)), "states")
        meta["roles"][role] = {"inputs": digest(rows), "cost": log}
    meta["files"] = {p.name: sha(p) for p in out.glob("*.pt")}
    return meta


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="bias_stream")
def main(cfg):
    execute(cfg, HERE, writer, encoding, ["repeat", "zero", "last", "spread", "pin", "resume", "budget"])


if __name__ == "__main__":
    main()
