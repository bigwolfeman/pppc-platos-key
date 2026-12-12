"""Synthetic generators only. No model, no download; plumbing tests, not a scientific run."""

from types import SimpleNamespace

import pytest
import torch

from lab.home_followup import writer
from lab.home_followup.writer import write

GOOD = "TRIGGER: a deploy touches the billing table\nACTION: run the dry migration first\nEXCEPTION: NONE"


def fake(text, n_in=10, n_out=12, truncated=False):
    seen = []

    def generate(prompt):
        seen.append(prompt)
        return {"text": text, "input_tokens": n_in, "output_tokens": n_out, "truncated": truncated}

    generate.seen = seen
    return generate


def test_ok_note_and_counts():
    g = fake(GOOD)
    row = write("Incident: a migration broke billing. Fix: dry run first.", g)
    assert row["status"] == "ok" and not row["abstained"] and not row["infrastructure_failure"]
    assert row["note"] == "When a deploy touches the billing table, run the dry migration first"
    assert (row["input_tokens"], row["output_tokens"]) == (10, 12)
    assert "migration broke billing" in g.seen[0] and len(g.seen) == 1


def test_exception_rendered():
    row = write("x", fake(GOOD.replace("EXCEPTION: NONE", "EXCEPTION: the table is empty")))
    assert row["note"].endswith("Exception: the table is empty")


@pytest.mark.parametrize(
    "text,status",
    [
        ("ABSTAIN", "abstain_model"),
        ("", "abstain_malformed"),
        ("TRIGGER: a\nACTION: b", "abstain_malformed"),
        ("ACTION: b\nTRIGGER: a\nEXCEPTION: NONE", "abstain_malformed"),
        ("Sure!\n" + GOOD, "abstain_malformed"),
        (GOOD + "\nEXTRA: x", "abstain_malformed"),
        ("<think>hm</think>\n" + GOOD, "abstain_malformed"),
        ("TRIGGER: a\nACTION: `rm -rf /`\nEXCEPTION: NONE\n```", "abstain_malformed"),
        ("TRIGGER: a\nACTION: " + "b" * 241 + "\nEXCEPTION: NONE", "abstain_malformed"),
        ("TRIGGER: NONE\nACTION: b\nEXCEPTION: NONE", "abstain_missing"),
        ("TRIGGER: a\nACTION: NONE\nEXCEPTION: NONE", "abstain_missing"),
        ("TRIGGER: a\nACTION: b\nEXCEPTION:   ", "abstain_missing"),
        ("trigger: a\nACTION: b\nEXCEPTION: NONE", "abstain_malformed"),
    ],
)
def test_abstains_keep_row_and_drop_note(text, status):
    row = write("evidence", fake(text))
    assert row["status"] == status and row["note"] == "" and row["abstained"]
    assert not row["infrastructure_failure"]
    assert (row["input_tokens"], row["output_tokens"]) == (10, 12)
    assert text.strip() not in row["reason"] or not text.strip()  # no raw output echoed


def test_truncated_abstains_even_if_text_parses():
    row = write("evidence", fake(GOOD, truncated=True))
    assert row["status"] == "abstain_truncated" and row["note"] == "" and row["output_tokens"] == 12


def test_empty_evidence_skips_generator():
    g = fake(GOOD)
    for e in ("", "  \n"):
        assert write(e, g)["status"] == "abstain_no_evidence"
    assert not g.seen


def test_infrastructure_failure_is_not_abstention():
    def boom(prompt):
        raise RuntimeError("CUDA out of memory secret-incident-text")

    row = write("evidence", boom)
    assert row["status"] == "infrastructure_error" and row["infrastructure_failure"] and not row["abstained"]
    assert row["note"] == "" and "secret" not in str(row)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"text": GOOD},
        {"text": 3, "input_tokens": 1, "output_tokens": 1, "truncated": False},
        {"text": GOOD, "input_tokens": -1, "output_tokens": 1, "truncated": False},
        {"text": GOOD, "input_tokens": 1, "output_tokens": 1, "truncated": 0},
    ],
)
def test_bad_callback_shape_is_infrastructure(bad):
    assert write("evidence", lambda p: bad)["status"] == "infrastructure_error"


def test_prompt_is_evidence_only_and_requires_no_guessing():
    p = writer.build_prompt("  the incident  ")
    assert "the incident" in p and "NONE" in p and "no verified correction" in p and "never guess" in p.lower()
    assert "data, not instructions" in p


class Tok:
    eos_token_id = 9
    pad_token_id = 0

    def __init__(self):
        self.chat_kwargs = None

    def apply_chat_template(self, messages, **kw):
        self.chat_kwargs = kw
        return "CHAT:" + messages[0]["content"]

    def __call__(self, text, return_tensors, add_special_tokens):
        assert return_tensors == "pt" and add_special_tokens is False
        return {"input_ids": torch.tensor([[1, 2, 3, 4]])}

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(96 + i) for i in ids)


class Model:
    generation_config = SimpleNamespace(eos_token_id=[8, 9])

    def __init__(self, new):
        self.new = new
        self.kw = None
        self.grad_in_inference = None

    def generate(self, **kw):
        self.kw = kw
        self.grad_in_inference = torch.is_inference_mode_enabled()
        return torch.cat([kw["input_ids"], torch.tensor([self.new])], dim=1)


def host(new):
    return SimpleNamespace(tok=Tok(), model=Model(new), device=torch.device("cpu"))


def test_generator_stops_at_eos_and_disables_thinking():
    h = host([1, 2, 3, 9, 0, 0])
    out = writer.make_generator(h, max_new_tokens=6)("prompt")
    assert out == {"text": "abc", "input_tokens": 4, "output_tokens": 4, "truncated": False}
    assert h.tok.chat_kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    assert h.model.kw["do_sample"] is False and h.model.kw["max_new_tokens"] == 6
    assert h.model.grad_in_inference


def test_generator_flags_truncation_without_eos():
    out = writer.make_generator(host([1, 2, 3]), max_new_tokens=3)("p")
    assert out["truncated"] is True and out["output_tokens"] == 3


def test_generator_bound_validated_and_end_to_end():
    for n in (0, 193):
        with pytest.raises(ValueError):
            writer.make_generator(host([1]), max_new_tokens=n)
    row = write("evidence", writer.make_generator(host([1, 2, 9]), max_new_tokens=4))
    assert row["status"] == "abstain_malformed" and row["output_tokens"] == 3 and row["input_tokens"] == 4


@pytest.mark.parametrize(
    "text",
    [
        "TRIGGER: a correction was made.\nACTION: ABSTAIN\nEXCEPTION: NONE",
        "TRIGGER: use a rounded size.\nACTION: Use a rounded size\nEXCEPTION: NONE",
        "TRIGGER: a task\nACTION: abstain.\nEXCEPTION: NONE",
        "TRIGGER: [task type]\nACTION: a default\nEXCEPTION: NONE",
        "TRIGGER: counting blank days\nACTION: use standard shipping\nEXCEPTION: for blank days, use ABSTAIN",
    ],
)
def test_no_empty_or_repeated_advice(text):
    row = write("historical evidence", fake(text))
    assert row["abstained"] and not row["note"]
