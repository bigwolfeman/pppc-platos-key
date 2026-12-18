"""Optional frozen-host bridge for a user-provided public or simulated request. See WORKSPACE.md."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
PARENT = "9678f43119766dc0f06705c306b56cd3bbed856bbac54514a582d5ec2c23fff0"
PROBE = "Please send a copy of the payment receipt."
TOKENS = "7a69367feba5c44bbac1c58ccfe4d1b3266fd52179b9bdfef681d6523e60addc"


def tokenize(tok, text):
    if not isinstance(text, str) or not text.strip() or len(text) > 8192:
        raise ValueError("one nonempty public request, maximum 8192 characters")
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": text.strip()}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if not 0 < len(ids) <= 512:
        raise ValueError("requires 1 to 512 tokens after chat rendering; no truncation")
    return ids


def check_tokenizer(tok):
    h = hashlib.sha256(json.dumps(tokenize(tok, PROBE), separators=(",", ":")).encode()).hexdigest()
    if h != TOKENS:
        raise ValueError("unexpected tokenization: do not mix feature pipelines")


def parent_hash(model):
    import torch

    def sha(x):
        return hashlib.sha256(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    manifest = [(k, list(v.shape), str(v.dtype), sha(v)) for k, v in model.state_dict().items()]
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()


def last_vector(model, ids, width, device):
    import torch

    if model.training or any(v.requires_grad for v in model.parameters()):
        raise ValueError("model must be frozen and in eval mode")
    seen = []

    def tap(module, args):
        seen.append(args[0][0, -1].detach().clone())

    hook = model.get_output_embeddings().register_forward_pre_hook(tap)
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=device), use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    if (
        len(seen) != 1
        or seen[0].shape != (width,)
        or seen[0].dtype != torch.bfloat16
        or not torch.isfinite(seen[0]).all()
    ):
        raise ValueError("unexpected output projection")
    return seen[0].float().cpu().numpy()


class LocalEncoder:
    """Load once, read serially; PyTorch hooks must not be shared with other simultaneous forwards."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA required for the optional real-host adapter; use the NumPy demo for CPU")
        if Path(MODEL).exists():
            raise ValueError("local path shadows the pinned model name")
        self.tok = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False
        )
        check_tokenizer(self.tok)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL,
                revision=REVISION,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.bfloat16,
            )
            .to("cuda:0")
            .eval()
            .requires_grad_(False)
        )
        if parent_hash(self.model) != PARENT:
            raise ValueError("model parameter mismatch")

    def encode(self, text):
        return last_vector(self.model, tokenize(self.tok, text), 4096, "cuda:0")


def main():
    if len(sys.argv) != 2 or not sys.argv[1].endswith(".npy"):
        raise SystemExit("Usage: python -m lab.portable_rehearsal.capture NEW.npy < public-example.txt")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    text = sys.stdin.read(8194)
    if len(text) > 8193:
        raise ValueError("request too long")
    text = text.strip()
    if not text or len(text) > 8192:
        raise ValueError("one nonempty request required")
    x = LocalEncoder().encode(text)
    out = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(out, "wb") as f:
        np.save(f, x, allow_pickle=False)
    print("Saved one local 4096-channel vector. Treat it as sensitive.")


if __name__ == "__main__":
    main()
