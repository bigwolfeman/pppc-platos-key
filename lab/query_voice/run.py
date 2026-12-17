"""Capture last-token states and native two-label margins, not training or simulator outcomes."""

import hydra
import torch

from lab.active_voice.run import ROOT, execute
from lab.binding import neural
from lab.decision_replay.scorer import digest
from lab.voice_transfer.prepare import LABELS, render, require
from lab.voice_transfer.writer import decoder_layers, sha

from .worlds import HERE


def encoding(tok, bank):
    seen = set()
    out = {}
    labels = [tok.encode(k, add_special_tokens=False) for k in LABELS]
    require(all(len(a) == 1 for a in labels) and labels[0] != labels[1], "labels")
    for k in ("practice", "audit"):
        seq = []
        n = []
        for r in bank[k]:
            require(set(r) == {"id", "prompt"} and digest(r["prompt"]) == r["id"], "row")
            ids = tok(render(tok, r["prompt"]), add_special_tokens=False)["input_ids"]
            h = digest(ids)
            require(h not in seen and 0 < len(ids) <= 512, "collision")
            seen.add(h)
            seq.append(h)
            n.append(len(ids))
        out[k] = {"tokens": sum(n), "n": len(n), "max": max(n), "encoded": digest(seq), "labels": labels}
    return out


@torch.inference_mode()
def capture(e, rows, repeat, output_ids=None):
    layers = (0, 1, 2) if e.fixture else (7, 15, 23)
    mods = decoder_layers(e.host.model)
    host = e.host
    start = e.calls
    nt = e.tokens
    N = len(rows)
    x = torch.zeros((N, 4, host.d_model), dtype=torch.bfloat16)
    selected = e.labels if output_ids is None else output_ids
    z = torch.zeros(N, len(selected))
    hs = host.model.get_output_embeddings().weight[selected].detach().cpu()
    padded = 0
    order = sorted(
        range(N),
        key=lambda i: (
            len(rows[i]["prompt"])
            if e.fixture
            else len(host.tok(render(host.tok, rows[i]["prompt"]), add_special_tokens=False)["input_ids"])
        ),
    )
    for i in range(0, N, 16):
        ix = order[i : i + 16]
        b = e.inputs([rows[j]["prompt"] for j in ix])
        pool = torch.zeros(len(ix), 3, b.ids.shape[-1], device=e.device)
        j = torch.arange(len(ix), device=e.device)
        pool[j, 2, b.last[:, 0]] = 1
        handles = []
        got = [[] for _ in layers]

        def hook(buf, j=j, b=b):
            def run(mod, args, y):
                h = y[0] if isinstance(y, tuple) else y
                buf.append(h[j, b.last[:, 0]])

            return run

        for k, l in enumerate(layers):
            handles.append(mods[l].register_forward_hook(hook(got[k])))
        try:
            f, h, logits, _ = neural.native(e, b, pool, repeat)
        finally:
            for handle in handles:
                handle.remove()
        require(all(len(v) == 1 + repeat and torch.equal(v[0], v[-1]) for v in got), "repeat state")
        require(torch.equal(got[0 if e.fixture else 1][0].float(), f["e"]), "last token")
        x[ix] = torch.stack([a[0] for a in got] + [h], 1).cpu().bfloat16()
        z[ix] = logits[:, selected].cpu().float()
        padded += len(ix) * b.ids.shape[-1] * (1 + repeat)
    require(
        e.calls - start == ((N + 15) // 16) * (1 + repeat)
        and torch.isfinite(x).all()
        and torch.isfinite(z).all()
        and (x.float().std(0).max(-1).values > 0).all(),
        "capture",
    )
    return {"x": x, "z": z, "head": hs}, {
        "tokens": e.tokens - nt,
        "calls": e.calls - start,
        "prefills": N * (1 + repeat),
        "padded": padded,
    }


def writer(e, bank, out, phase):
    meta = {"mode": phase, "bank": digest(bank), "roles": {}}
    for role in ("practice", "audit"):
        rows = bank[role]
        data, log = capture(e, rows, phase == "smoke")
        path = out / (role + ".pt")
        torch.save(data, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        require(all(torch.equal(a, loaded[k]) for k, a in data.items()), "resume")
        meta["roles"][role] = {"inputs": digest(rows), "cost": log}
    meta["files"] = {p.name: sha(p) for p in out.glob("*.pt")}
    return meta


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="query_voice")
def main(cfg):
    execute(cfg, HERE, writer, encoding, ["repeat", "zero", "last", "spread", "pin", "resume", "budget"])


if __name__ == "__main__":
    main()
