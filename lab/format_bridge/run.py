"""Same frozen reader, exporting only the fixed layer and logits needed here."""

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
        d, log = capture(e, rows, phase == "smoke")
        data = {"x": d["x"][:, 1].clone().contiguous(), "z": d["z"]}
        path = out / (role + ".pt")
        torch.save(data, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        require(all(torch.equal(a, loaded[k]) for k, a in data.items()), "resume")
        meta["roles"][role] = {"inputs": digest(rows), "cost": log}
    meta["files"] = {p.name: sha(p) for p in out.glob("*.pt")}
    return meta


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="format_bridge")
def main(cfg):
    execute(cfg, HERE, writer, encoding, ["repeat", "zero", "last", "spread", "pin", "resume", "budget"])


if __name__ == "__main__":
    main()
