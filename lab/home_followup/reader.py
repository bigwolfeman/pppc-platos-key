"""Engineering gate only. Use practice controls, never audit answers, to detect a collapsed reader.

If practice targets span multiple positions but both controls always choose the
same label, mark the run unusable. Variable predictions alone do not prove skill.
"""

from collections import Counter


def reader_gate(rows):
    controls = [r for r in rows if r["phase"] == "practice" and r["arm"] in {"none", "forced"}]
    ids = {r["id"] for r in controls}
    if not ids or len(controls) != 2 * len(ids) or len({(r["id"], r["arm"]) for r in controls}) != len(controls):
        raise ValueError("incomplete practice controls")
    if len({r["target"] for r in controls}) < 2:
        raise ValueError("uninformative practice positions")
    hist = {}
    for arm in ("none", "forced"):
        labels = Counter(r["pred"] for r in controls if r["arm"] == arm)
        hist[arm] = [labels[i] for i in range(3)]
    return {
        "status": "invalid_constant_label" if len({r["pred"] for r in controls}) == 1 else "variable_labels",
        "pairs": len(ids),
        "counts_abc": hist,
    }


def decision_reader(host, limit, *, development):
    """Workshop alone uses Qwen's native chat boundary and bare action letters.

    Registered BF16 comparisons retain the plain completion interface. No automatic fallback.
    """
    import torch

    from lab.decision_replay.scorer import ModelScores

    scorer = ModelScores(host, limit)
    if not development:
        return scorer
    tok = host.tok

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    labels = [enc(x) for x in "ABC"]
    if len({tuple(c) for c in labels}) != 3 or any(len(v) != 1 for v in labels):
        raise ValueError("invalid chat labels")
    scorer.ids = torch.tensor([v[0] for v in labels], device=host.device)

    def score(texts):
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for text in texts
        ]
        for chat in chats:
            prefix = enc(chat)
            if any(enc(chat + c) != prefix + t for c, t in zip("ABC", labels, strict=True)):
                raise ValueError("invalid label boundary")
        return scorer(chats)

    return score
