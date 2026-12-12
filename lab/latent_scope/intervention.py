"""One direction from paired earlier pre-choice states. See PROTOCOL.md for pseudocode."""

import hashlib
from itertools import permutations

import torch

from platokey import hooks

ORDERS = tuple(permutations(range(3)))
CUES = ("Apply the default.", "Apply the exception.")
FREE = "Check the condition."
TAIL = "\nChoose one of these actions"
WIDTH = 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prefix(f, index, binding, scope, example, explicit):
    rules = [f"Default: {f.actions[binding]}.", f"Exception: If {f.condition}, {f.actions[1 - binding]}."]
    if index % 2:
        rules.reverse()
    request = (f.ordinary, f.exception)[scope][example]
    cue = CUES[scope] if explicit else FREE
    return (
        "Follow the current project rule. Use the exception only when its condition holds. "
        "Answer with just one letter: A, B, or C.\n" + "\n".join(rules) + f"\nRequest: {request}\nScope: {cue}" + TAIL
    )


def batch(tok, f, index, binding, scope, explicit):
    """Confirm a common causal prefix even if an option moves in the tokenization."""
    pre = prefix(f, index, binding, scope, 2, explicit)
    ids = tok.encode(pre, add_special_tokens=False)
    rows = []
    for order in ORDERS:
        opts = "\n".join(f"{label}. {f.actions[a]}" for a, label in zip(order, "ABC", strict=True))
        tokens = tok.encode(pre + ":\n" + opts + "\nAnswer:", add_special_tokens=False)
        require(tokens[: len(ids)] == ids, "prefix changed when options appended")
        rows.append(tokens)
    return rows, len(ids)


def practice(tok, f, index):
    # Shape order is [free/cued, branch, earlier case]; no audit examples, choices or letters appended.
    return [
        tok.encode(prefix(f, index, 0, scope, ex, cued), add_special_tokens=False)
        for cued in (False, True)
        for scope in (0, 1)
        for ex in (0, 1)
    ]


def validate_tokens(tok, f, index):
    earlier = practice(tok, f, index)
    tail = tok.encode(TAIL, add_special_tokens=False)[-WIDTH:]
    require(len(tail) == WIDTH, "too few neutral tokens")
    require(all(ids[-WIDTH:] == tail for ids in earlier), "practice suffix mismatch")
    require(all(len(a) == len(b) for a, b in zip(earlier[:4], earlier[4:], strict=True)), "practice cue lengths differ")
    lengths = list(map(len, earlier))
    for binding in (0, 1):
        for scope in (0, 1):
            free, pos = batch(tok, f, index, binding, scope, False)
            cued, end = batch(tok, f, index, binding, scope, True)
            require(pos == end and all(r[pos - WIDTH : pos] == tail for r in free + cued), "cues are not aligned")
            require(all(a[pos:] == b[pos:] for a, b in zip(free, cued, strict=True)), "mismatched options")
            lengths.extend(map(len, free + cued))
    require(max(lengths) <= 512, "refuse truncation")
    return max(lengths)


def padded(host, rows):
    last = torch.tensor([len(r) - 1 for r in rows], device=host.device)
    n = max(map(len, rows))
    ids = torch.tensor([r + [host.tok.pad_token_id] * (n - len(r)) for r in rows], device=host.device)
    return ids, last


def label_ids(tok):
    def enc(s):
        return tok.encode(s, add_special_tokens=False)

    choices = [enc(" " + c) for c in "ABC"]
    require(len({tuple(ids) for ids in choices}) == 3 and all(len(ids) == 1 for ids in choices), "invalid labels")
    for c, token in zip("ABC", choices, strict=True):
        require(enc("Answer: " + c) == enc("Answer:") + token, "label boundary")
    return [ids[0] for ids in choices]


def calibrate(host, f, index, layer):
    ids, last = padded(host, practice(host.tok, f, index))
    h = hooks.run_capture(host.model, ids, [layer])[layer]
    offsets = torch.arange(1 - WIDTH, 1, device=host.device)
    states = h[torch.arange(8, device=host.device)[:, None], last[:, None] + offsets]
    return states.float().reshape(2, 2, 2, -1).mean(dim=2)


def corrections(h, cued, centers, scope, key):
    # h and cued are captured on a common suffix. They are single prompt vectors, not label batches.
    free, teacher = centers.unbind()
    v = teacher[1] - teacher[0]
    require(bool(v.norm() > 0) and bool((free[1] - free[0]).norm() > 0), "zero contrast")
    v = v / v.norm()
    offsets = (teacher - h) @ v
    inferred = int(torch.argmin(torch.linalg.vector_norm(free - h, dim=-1)))
    rseed = int.from_bytes(hashlib.sha256(("0:" + key).encode()).digest()[:8], "little")
    noise = torch.randn(h.numel(), generator=torch.Generator().manual_seed(rseed)).to(h.device)
    v_random = noise / noise.norm()
    projected = h + offsets[:, None] * v
    changes = {
        "self": h,
        "projection": projected[scope],
        "opposite": projected[1 - scope],
        "automatic": projected[inferred],
        "random": h + offsets[scope].abs() * v_random,
        "cued_copy": cued,
    }
    require(bool(torch.isfinite(torch.stack(list(changes.values()))).all()), "nonfinite states")
    return (
        changes,
        inferred,
        {
            "contrast_norm": float((teacher[1] - teacher[0]).norm()),
            "projection_distance": float(offsets[scope].abs()),
            "state_norm": float(h.norm()),
            "copy_distance": float((cued - h).norm()),
        },
    )


def observe(host, inputs, pos, layer):
    ids, last = inputs
    with hooks.capture(host.model, [layer]) as cap:
        out = host.model(input_ids=ids, logits_to_keep=last[:, None], use_cache=False)
    states = cap[layer][:, pos - WIDTH : pos].flatten(1)
    require(
        states.shape[0] == 6 and torch.equal(states, states[:1].expand_as(states)),
        "pre-choice state depends on option order",
    )
    require(out.logits.shape[:2] == (6, 1), "per-row readout shape mismatch")
    return out.logits[:, 0], states[0].float()


def patched(host, inputs, pos, layer, vector):
    ids, last = inputs

    def inject(h):
        out = h.clone()
        out[:, pos - WIDTH : pos] = vector.reshape(WIDTH, -1).to(h.dtype)
        return out

    with hooks.patch(host.model, layer, inject, expect_len=ids.shape[1]) as fired:
        out = host.model(input_ids=ids, logits_to_keep=last[:, None], use_cache=False)
    require(fired["n"] == 1, "not exactly one prefill intervention")
    return out.logits[:, 0]


@torch.inference_mode()
def measure(host, f, index, layer=15):
    require(not host.model.training and not any(p.requires_grad for p in host.model.parameters()), "unfrozen host")
    labels = label_ids(host.tok)
    centers = calibrate(host, f, index, layer)
    rows = []
    for binding in (0, 1):
        for scope in (0, 1):
            free, pos = batch(host.tok, f, index, binding, scope, False)
            guided, end = batch(host.tok, f, index, binding, scope, True)
            require(end == pos, "cue position mismatch")
            inputs = padded(host, free)
            raw, h = observe(host, inputs, pos, layer)
            text, c = observe(host, padded(host, guided), pos, layer)
            changes, guess, stats = corrections(h, c, centers, scope, f.key)
            logits = {"base": raw[:, labels].float().tolist(), "text": text[:, labels].float().tolist()}
            for arm, vector in changes.items():
                out = patched(host, inputs, pos, layer, vector)
                if arm == "self":
                    require(torch.equal(raw, out), "full vocabulary self-replay mismatch")
                logits[arm] = out[:, labels].float().tolist()
            require(
                logits["automatic"] == logits["projection" if guess == scope else "opposite"],
                "identical update differs",
            )
            for j, order in enumerate(ORDERS):
                rows.append(
                    {
                        "family": f.key,
                        "binding": ("original", "reversed")[binding],
                        "scope": scope,
                        "order": list(order),
                        "gold": binding ^ scope,
                        "inferred_scope": guess,
                        "logits": {arm: values[j] for arm, values in logits.items()},
                        "state": stats,
                        "prefix_tokens": pos,
                        "tokens": len(free[j]),
                    }
                )
    return rows
