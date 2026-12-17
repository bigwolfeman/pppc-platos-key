"""Reusable three-view public bank. Preserve three hidden layers and the pre-head state."""

import hydra
import torch

from lab.active_voice.run import ROOT, execute
from lab.decision_replay.scorer import digest
from lab.query_voice.run import capture, encoding
from lab.voice_transfer.prepare import require
from lab.voice_transfer.writer import sha

from .build import HERE


def ids(tok):
    labels = [tok.encode(k, add_special_tokens=False) for k in "ABCD"]
    require(all(len(a) == 1 for a in labels) and len({a[0] for a in labels}) == 4, "choice tokenization")
    return [a[0] for a in labels]


def encode(tok, bank):
    meta = encoding(tok, bank)
    for t in meta.values():
        t["actions"] = ids(tok)
    return meta


def writer(e, bank, out, phase):
    meta = {"mode": phase, "bank": digest(bank), "roles": {}}
    for role in ("practice", "audit"):
        rows = bank[role]
        d, log = capture(e, rows, phase == "smoke", [2, 3, 4, 5] if e.fixture else ids(e.host.tok))
        data = {"x": d["x"], "z": d["z"]}
        path = out / (role + ".pt")
        torch.save(data, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        require(all(torch.equal(a, loaded[k]) for k, a in data.items()), "resume")
        meta["roles"][role] = {"inputs": digest(rows), "cost": log}
    meta["files"] = {p.name: sha(p) for p in out.glob("*.pt")}
    return meta


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="bank_dates")
def main(cfg):
    execute(cfg, HERE, writer, encode, ["repeat", "zero", "last", "spread", "pin", "resume", "budget"])


if __name__ == "__main__":
    main()
