"""Teacher answers from Qwen3.5/3.6 can open with an empty <think> block; targets must not be dropped (H100 smoke, 2026-12-11)."""
from platokey.memtok import _first_line, _strip_think


def test_first_line_skips_empty_think_block():
    assert _first_line("\n\n<think>\n\n</think>\n\nThe author uses x\nmore") == "The author uses x"


def test_first_line_plain_answer_unchanged():
    assert _first_line(" 330 metres\n\nDocument:") == "330 metres"


def test_unclosed_think_gives_empty_answer():
    assert _first_line("\n\n<think>\nfoo") == ""


def test_strip_think_keeps_question_lines():
    assert _strip_think("1. Who built it?\n\n<think>\nplan") .strip() == "1. Who built it?"
