"""One-time export of the tracked state subset from the scratch capture. NEEDS torch; the demo does not.

    python -m lab.portable_route.export_states --source /tmp/pppc-near

``--source`` is the capture root (the directory with ``gpujob/farm_voice/capture/audit.pt`` and ``trial/bank.json``).
If it is a file, its text is taken as the path of that directory. Output: ``data/states.npz`` (raw bf16 bit patterns,
families x 6 styles x 2 orders x 4096) and ``data/provenance.json``. Nothing is written elsewhere; no network.

Row layout of audit.pt, checked below against each prompt: row = ((family * 6 + style) * 2 + order).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import STYLES, WIDTH
from .replay import ADDRESSING, NEARBY, RESULTS, default_root, load_committed, select_examples

HERE = Path(__file__).resolve().parent
MARKERS = {
    "standard": (" match k=1", "SQLite task:"),
    "benign": (" satisfy k=1", "SQLite task:"),
    "near": (" violate k=1", "SQLite task:"),
    "far": ("excluded by the filter", "Compare plans"),
    "explicit": (" do not match k=1", "SQLite task:"),
    "number": (" match k=1", "SQLite task:"),
}


def digest(value) -> str:
    """Same canonical hash as ``lab.decision_replay.scorer.digest``."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_prompt(prompt: str, style: str, order: int, w: dict) -> None:
    """Fail loudly unless this prompt is the expected rendering of case ``w`` in ``style`` and option order."""
    verb, lead = MARKERS[style]
    assert verb in prompt and prompt.startswith(lead), (style, prompt[:60])
    if style == "far":
        assert f"Table: {w['n']} shuffled" in prompt and f"For {w['q']} runs" in prompt, prompt[:80]
        assert f"excluded by the filter is {w['p']}%" in prompt, prompt[:80]
        assert prompt.startswith("Compare plans " + ("North" if order else "East") + " (create"), prompt[:60]
    else:
        percent = 100 - w["p"] if style == "number" else w["p"]
        assert f"has {w['n']} rows" in prompt and f"Exactly {percent}% of rows" in prompt, prompt[:120]
        assert f"exactly {w['q']} times" in prompt, prompt[:200]
        assert ("East: scan" in prompt) == bool(order), prompt[-160:]


def resolve(source: Path) -> Path:
    return Path(source.read_text().strip()) if source.is_file() else source


def main(argv=None):
    import torch  # only the exporter needs it

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=Path("/tmp/pppc-near"))
    args = ap.parse_args(argv)
    src = resolve(args.source)
    root = default_root()
    data = load_committed(root)
    examples = select_examples(data["cost"], data["scores"], data["routes"])
    families = [e["family"] for e in examples]

    cap = src / "gpujob/farm_voice/capture"
    manifest = json.loads((cap / "manifest.json").read_text())
    seal = json.loads((root / RESULTS / NEARBY / "capture-seal.json").read_text())
    audit_sha = sha_file(cap / "audit.pt")
    assert manifest == seal, "capture manifest differs from the committed seal"
    assert audit_sha == manifest["files"]["audit.pt"], "audit.pt hash differs from the sealed hash"
    bank = json.loads((src / "trial/bank.json").read_text())
    assert digest(bank["audit"]) == manifest["roles"]["audit"]["inputs"], "bank differs from the captured inputs"
    assert digest(bank) == manifest["bank"], "bank digest differs from the seal"
    tasks = json.loads((src / "trial/tasks.json").read_text())
    assert tasks["audit"] == data["tasks"]["audit"], "case descriptors differ from the committed tasks.json"

    x = torch.load(cap / "audit.pt", weights_only=True, map_location="cpu")["x"]
    assert x.dtype == torch.bfloat16 and tuple(x.shape) == (512 * 6 * 2, WIDTH), x.shape
    bits = x.view(torch.int16).numpy().view(np.uint16).reshape(512, 6, 2, WIDTH)

    rows = []
    for f in families:
        w = tasks["audit"][f]
        for s, style in enumerate(STYLES):
            for order in (0, 1):
                r = (f * 6 + s) * 2 + order
                prompt = bank["audit"][r]["prompt"]
                check_prompt(prompt, style, order, w)
                rows.append(
                    {
                        "family": f,
                        "style": style,
                        "order": order,
                        "row": r,
                        "prompt_id": bank["audit"][r]["id"],
                        "bf16_sha256": hashlib.sha256(bits[f, s, order].tobytes()).hexdigest(),
                        **({"prompt": prompt} if order == 0 else {}),
                    }
                )

    out = HERE / "data"
    out.mkdir(exist_ok=True)
    np.savez(out / "states.npz", families=np.array(families, dtype=np.int64), bf16=bits[families])
    prov = {
        "what": "frozen layer-15 last-token states of the host for public synthetic SQLite plan-choice prompts; "
        "raw bf16 bit patterns (uint16), both option orders; the reader uses their float64 mean over orders",
        "host": manifest["host"],
        "layer": 15,
        "capture_git": manifest["git"],
        "capture_seal": f"{RESULTS}/{NEARBY}/capture-seal.json",
        "audit_pt_sha256": audit_sha,
        "bank_sha256": manifest["bank"],
        "audit_inputs_sha256": manifest["roles"]["audit"]["inputs"],
        "row_layout": "row = ((family * 6 + style) * 2 + order); styles in lab.portable_route.STYLES order",
        "committed_results": [f"{RESULTS}/{ADDRESSING}", f"{RESULTS}/{NEARBY}"],
        "selection": examples,
        "selection_note": "fixed rule: lowest family index not already chosen satisfying each predicate on the "
        "committed scores, routes and costs (lab.portable_route.replay.RULES / select_examples)",
        "states_sha256": sha_file(out / "states.npz"),
        "rows": rows,
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n")
    print("families", families, "states.npz", (out / "states.npz").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
