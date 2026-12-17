"""Request parsing from the public customer message. Pure string functions; no upstream imports.

The acting agent receives ``Current timestamp: t`` plus a customer message. Everything here uses only that text and the
public documents. The timestamp is removed first so that no learner feature can depend on the stream position.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TS = re.compile(r"^Current timestamp: \d+\n\n")
_NAME = re.compile(r"Customer: (.+?) \(zip (\d{3,10})\) writes:")
_ORDER = re.compile(r"#W\d+")
_ITEM = re.compile(r"(?<![\w#])\d{10}(?!\w)")
_PAY = re.compile(r"\b(?:credit_card|gift_card|paypal)_\d+\b")
_CANCEL = re.compile(r"(?<![\w-])cancel|drop order", re.I)
_RETURN = re.compile(r"return|send back|take it back|send the money back|refund", re.I)
_SWAP = re.compile(r"swap|exchange|modif|adjust|change|variant|version|instead|rather have|should be|needs to be|become", re.I)
_MISTAKE = re.compile(r"by mistake|ordered .*mistake", re.I)
_DEFECT = re.compile(r"defective|broken|faulty|damaged", re.I)
_WRONG = re.compile(r"wrong item|not what i ordered|incorrect item", re.I)


@dataclass(frozen=True)
class Request:
    first: str
    last: str
    zip: str
    op: str  # cancel | return | swap
    order_id: str
    items: tuple  # item ids in order of appearance
    pay: str | None  # payment method id named in the message, if any
    reason: str


def strip_timestamp(instruction: str) -> str:
    return _TS.sub("", instruction, count=1)


def parse_request(instruction: str) -> Request | None:
    """The request, or None when the text is outside the supported shapes (the actor then refuses and the case is
    reported as unsupported coverage)."""
    body = strip_timestamp(instruction)
    m = _NAME.search(body)
    orders = list(dict.fromkeys(_ORDER.findall(body)))
    if not m or len(orders) != 1:
        return None
    parts = m.group(1).split()
    if len(parts) < 2:
        return None
    text = body[m.end() :]
    items = tuple(dict.fromkeys(_ITEM.findall(text)))
    pays = list(dict.fromkeys(_PAY.findall(text)))
    if len(pays) > 1:
        return None
    if len(items) == 0 and _CANCEL.search(text):
        op, reason = "cancel", ("ordered by mistake" if _MISTAKE.search(text) else "no longer needed")
    elif len(items) == 1 and _RETURN.search(text) and not _CANCEL.search(text):
        reason = "defective" if _DEFECT.search(text) else "wrong item" if _WRONG.search(text) else "no longer needed"
        op = "return"
    elif len(items) == 2 and _SWAP.search(text):
        op, reason = "swap", ""
    else:
        return None
    return Request(parts[0], " ".join(parts[1:]), m.group(2), op, orders[0], items, pays[0] if pays else None, reason)


_WIN = re.compile(r"(apparel|electronics|home)\D{0,8}?(\d+)", re.I)
_TIER = re.compile(r"(bronze|silver|gold)\D{0,8}?\$(\d+)", re.I)
_TODAY = re.compile(r"Today's date is (\d{4}-\d{2}-\d{2})")


def windows(policy_text: str) -> dict:
    return {k.lower(): int(v) for k, v in _WIN.findall(policy_text)}


def tier_limits(policy_text: str) -> dict:
    return {k.lower(): int(v) for k, v in _TIER.findall(policy_text)}


def today(system_text: str) -> str | None:
    m = _TODAY.search(system_text)
    return m.group(1) if m else None
