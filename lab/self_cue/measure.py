"""Freeze the inferred bit before testing any output intervention. See PROTOCOL.md.

No oracle parameter in the inference API. Enumerate the two possible messages, and
choose the one to use by bit, never by checking which response succeeds.
"""

from __future__ import annotations

import torch

from lab.latent_scope import intervention as old
from platokey import hooks

NEUTRAL = "Review the rule."


def variants(tok, plain, actions):
    stub, sep, _ = plain.rpartition("\nScope: ")
    old.require(sep and plain.endswith(old.FREE + old.TAIL), "wrong free cue")
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    pre = enc(plain)
    tail = enc(old.TAIL)[-old.WIDTH :]
    rows = {}
    for name, cue in [
        ("base", old.FREE),
        ("neutral", NEUTRAL),
        ("default_text", old.CUES[0]),
        ("exception_text", old.CUES[1]),
    ]:
        intro = stub + sep + cue + old.TAIL
        ids = enc(intro)
        old.require(len(ids) == len(pre) and ids[-old.WIDTH :] == tail, "cue length or suffix mismatch")
        rows[name] = []
        for order in old.ORDERS:
            options = "\n".join(f"{letter}. {actions[choice]}" for letter, choice in zip("ABC", order, strict=True))
            full = enc(intro + ":\n" + options + "\nAnswer:")
            old.require(full[: len(ids)] == ids, "noncausal prefix boundary")
            rows[name].append(full)
    for j in range(6):
        old.require(all(opts[j][len(pre) :] == rows["base"][j][len(pre) :] for opts in rows.values()), "choice shifted")
    # Classifier sees the same policy and request, no action choices. Reverse label order to balance letters.
    question = stub.split("\n", 1)[1] + "\nWhich part of the rule applies? Answer with one letter.\n"
    direct = [
        enc(question + f"A. {a}\nB. {b}\nAnswer:") for a, b in [("Default", "Exception"), ("Exception", "Default")]
    ]
    return rows, len(pre), direct


def check_tokens(tok, f, index):
    n = old.validate_tokens(tok, f, index)
    for binding in (0, 1):
        for scope in (0, 1):
            rows, _, direct = variants(tok, old.prefix(f, index, binding, scope, 2, False), f.actions)
            n = max(n, max(map(len, direct)), max(len(x) for opt in rows.values() for x in opt))
    old.require(n <= 512, "no truncation")
    return n


def capture(host, inputs, layers, pos):
    ids, last = inputs
    with hooks.capture(host.model, layers) as states:
        raw = host.model(input_ids=ids, logits_to_keep=last[:, None], use_cache=False).logits[:, 0]
    prefix = {}
    for layer in layers:
        h = states[layer][:, :pos]
        old.require(torch.equal(h, h[:1].expand_as(h)), "prefix depends on option order")
        prefix[layer] = h[0].clone()
    return raw, prefix


def copy_span(host, inputs, start, end, layer, values):
    ids, last = inputs

    def change(h):
        y = h.clone()
        y[:, start:end] = values[start:end].to(h.dtype)
        return y

    with hooks.patch(host.model, layer, change, expect_len=ids.size(1)) as fired:
        raw = host.model(input_ids=ids, logits_to_keep=last[:, None], use_cache=False).logits[:, 0]
    old.require(fired["n"] == 1, "hook did not fire exactly once")
    return raw


def run_case(host, plain, actions, centers, labels, layers):
    early, late = layers
    rows, pos, direct = variants(host.tok, plain, actions)
    free = old.padded(host, rows["base"])
    base, states = capture(host, free, [late], pos)
    h = states[late][-old.WIDTH :].float().flatten()
    neutral, teacher = centers.unbind()
    axis = teacher[1] - teacher[0]
    old.require(bool(axis.norm() > 0) and bool((neutral[1] - neutral[0]).norm() > 0), "empty calibration")
    axis = axis / axis.norm()
    distances = torch.linalg.vector_norm(neutral - h, dim=1)
    inferred = int(distances.argmin())
    ids, last = old.padded(host, direct)
    logits = host.model(input_ids=ids, logits_to_keep=last[:, None], use_cache=False).logits[:, 0, labels[:2]].float()
    margins = [float(logits[0, 1] - logits[0, 0]), float(logits[1, 0] - logits[1, 1])]
    direct_scope = int(sum(margins) > 0)
    # Both bits are frozen. The model did not see the evaluation target or any output logits from a cue.
    replay = old.patched(host, free, pos, late, h)
    old.require(torch.equal(base, replay), "self replay failed")
    target = h + torch.dot(teacher[inferred] - h, axis) * axis
    proj = old.patched(host, free, pos, late, target)

    def abc(out):
        return out[:, labels].float().tolist()

    values = {"base": abc(base), "self": abc(replay), "projection": abc(proj)}
    guided = ("default_text", "exception_text")[inferred]
    for name in ("neutral", "default_text", "exception_text"):
        inp = old.padded(host, rows[name])
        if name == guided:
            scores, src = capture(host, inp, [-1, early, late], pos)
            diffs = torch.nonzero(inp[0][0] != free[0][0]).flatten()
            old.require(len(diffs) > 0 and int(diffs[-1]) < pos - old.WIDTH, "unexpected cue tokens")
            first = int(diffs[0])
            old.require(
                torch.equal(inp[0][:, :first], free[0][:, :first]) and torch.equal(inp[0][:, pos:], free[0][:, pos:]),
                "changes outside span",
            )
            check = copy_span(host, free, first, pos, -1, src[-1])
            old.require(torch.equal(check, scores), "embedding restoration failed")
            for layer in layers:
                values[f"copy{layer}"] = abc(copy_span(host, free, first, pos, layer, src[layer]))
        else:
            ids, last = inp
            scores = host.model(input_ids=ids, logits_to_keep=last[:, None], use_cache=False).logits[:, 0]
        values[name] = abc(scores)
    return values, {
        "inferred_scope": inferred,
        "direct_scope": direct_scope,
        "direct_margins": margins,
        "distances": distances.tolist(),
        "span": pos - first,
        "prefix_tokens": pos,
        "direct_tokens": sum(map(len, direct)),
        "base_tokens": sum(map(len, rows["base"])),
    }


@torch.inference_mode()
def measure(host, f, index, layers=(7, 15)):
    old.require(not host.model.training and not any(p.requires_grad for p in host.model.parameters()), "unfrozen host")
    labels = old.label_ids(host.tok)
    centers = old.calibrate(host, f, index, layers[-1])
    records = []
    for binding in (0, 1):
        for scope in (0, 1):
            plain = old.prefix(f, index, binding, scope, 2, False)
            values, meta = run_case(host, plain, f.actions, centers, labels, layers)
            for j, order in enumerate(old.ORDERS):
                records.append(
                    {
                        "family": f.key,
                        "order": list(order),
                        "scope": scope,
                        "binding": ("original", "reversed")[binding],
                        "gold": scope ^ binding,
                        "logits": {k: v[j] for k, v in values.items()},
                        **meta,
                    }
                )
    return records
