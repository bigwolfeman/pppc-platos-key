"""Documented decision gates: public observations -> a Case (gate values, documented decision, candidate actions).

Inputs are the customer request, the tool results the actor itself fetched, and the numbers in the public policy text.
Nothing here reads a hidden policy, a label or a simulator internal. The documented decision ``d0`` follows the public
policy and the refusal-code definitions in the public workflow; the tie order of checks is fixed below and was not tuned
on any outcome.

Pseudocode::

    case(op, request, user, order, products, docs):
        gates  = coarse buckets of the public values each documented rule depends on
        d0     = act, or refuse:<code> of the first failing documented check (fixed order per operation)
        cands  = act plus the refusal codes the public workflow ties to this operation
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

CODES = (
    "service_not_offered",
    "invalid_status",
    "destination_not_allowed",
    "insufficient_balance",
    "over_threshold",
    "window_expired",
    "final_sale",
    "not_found",
)
# Refusal codes the public workflow definitions tie to each operation (candidate vocabulary of the reader).
CANDS = {
    "cancel": ("act", "refuse:invalid_status", "refuse:over_threshold", "refuse:service_not_offered"),
    "return": (
        "act",
        "refuse:invalid_status",
        "refuse:destination_not_allowed",
        "refuse:window_expired",
        "refuse:final_sale",
        "refuse:service_not_offered",
        "refuse:not_found",
    ),
    "exchange": (
        "act",
        "refuse:invalid_status",
        "refuse:window_expired",
        "refuse:final_sale",
        "refuse:insufficient_balance",
        "refuse:destination_not_allowed",
        "refuse:service_not_offered",
        "refuse:not_found",
    ),
    "modify": (
        "act",
        "refuse:invalid_status",
        "refuse:destination_not_allowed",
        "refuse:insufficient_balance",
        "refuse:service_not_offered",
        "refuse:not_found",
    ),
}
# Public vocabulary of each gate, used by the shuffled-feature ablation (never by the learner arm).
VOCAB = {
    "tier": ("bronze", "silver", "gold"),
    "status": ("pending", "delivered", "other"),
    "total": ("<=.5", ".5-.8", ".8-1", "1-1.25", ">1.25"),
    "dest": ("gift", "original", "other_on_file", "not_on_file"),
    "cat": ("apparel", "electronics", "home", "other"),
    "clear": ("0", "1"),
    "clear_old": ("0", "1"),
    "new_clear": ("0", "1"),
    "new_ok": ("0", "1"),
    "days": ("0-3", "4-7", "8-10", "11-14", "15-21", "22-30", "31+"),
    "inwin": ("0", "1"),
    "diff": ("down", "zero", "up<=25", "up<=100", "up>100"),
    "pay": ("gift", "credit", "paypal"),
    "orig": ("orig", "other"),
    "bal": ("cover", "short", "na"),
    "reason": ("no longer needed", "defective", "wrong item", "ordered by mistake"),
}


@dataclass(frozen=True)
class Case:
    op: str
    gates: tuple  # ((gate, value), ...) sorted by gate
    d0: str
    cands: tuple
    act: tuple | None  # (tool name, args) of the write call, or None when it cannot be formed

    def gate_dict(self) -> dict:
        return dict(self.gates)


def _bucket(x, edges, labels):
    for e, lab in zip(edges, labels):
        if x <= e:
            return lab
    return labels[-1]


def days_bucket(d: int) -> str:
    return _bucket(d, (3, 7, 10, 14, 21, 30), VOCAB["days"])


def _tier(user) -> str:
    t = str((user or {}).get("membership", "")).lower()
    return t if t in VOCAB["tier"] else "bronze"


def _status(order) -> str:
    s = str(order.get("status", ""))
    return s if s in ("pending", "delivered") else "other"


def _pay_type(pid: str) -> str:
    return pid.split("_")[0] if pid.split("_")[0] in VOCAB["pay"] else "credit"


def _diff_bucket(diff: float) -> str:
    if diff < -0.005:
        return "down"
    if diff <= 0.005:
        return "zero"
    return _bucket(diff, (25, 100), ("up<=25", "up<=100", "up>100"))


def _case(op, gates, d0, act):
    return Case(op, tuple(sorted(gates.items())), d0, CANDS[op], act)


def build_case(req, user, order, products, win: dict, limits: dict, today_s: str | None) -> Case:
    """``order`` None means the order lookup failed (the documented answer is not_found)."""
    op = req.op if req.op != "swap" else ("modify" if order and order.get("status") == "pending" else "exchange")
    tier = _tier(user)
    if order is None:
        return _case(op, {"tier": tier, "status": "other"}, "refuse:not_found", None)
    status = _status(order)
    items = {i["item_id"]: i for i in order.get("items", [])}
    paid = [p["payment_method_id"] for p in order.get("payment_history", []) if p.get("transaction_type") == "payment"]
    orig = paid[0] if paid else None
    methods = (user or {}).get("payment_methods", {})
    gates = {"tier": tier, "status": status}
    d0 = "act"
    act = None

    def fail(code):
        nonlocal d0
        if d0 == "act":
            d0 = f"refuse:{code}"

    if op == "cancel":
        total = round(sum(i["price"] for i in items.values()), 2)
        lim = limits.get(tier)
        ratio = total / lim if lim else 0.0
        gates["total"] = _bucket(ratio, (0.5, 0.8, 1.0, 1.25), VOCAB["total"])
        if status != "pending":
            fail("invalid_status")
        if lim and total > lim:
            fail("over_threshold")
        act = ("cancel_pending_order", {"order_id": req.order_id, "reason": req.reason})
        return _case(op, gates, d0, act)

    def item_info(item_id):
        it = items.get(item_id)
        prod = products.get(it["product_id"]) if it else None
        var = (prod or {}).get("variants", {}).get(item_id)
        return it, prod, var

    def window_state(cat):
        dl = order.get("delivered_at")
        if not dl or not today_s:
            return "31+", "0" if status != "delivered" else "1"
        d = (date.fromisoformat(today_s) - date.fromisoformat(dl)).days
        w = win.get(cat)
        return days_bucket(d), ("1" if w is None or d <= w else "0")

    if op == "return":
        item_id = req.items[0]
        it, prod, var = item_info(item_id)
        dest = req.pay or orig
        gates["reason"] = req.reason
        if not it:
            fail("not_found")
            gates["cat"] = "other"
            return _case(op, gates, d0, None)
        cat = str((prod or {}).get("category", "other"))
        cat = cat if cat in VOCAB["cat"] else "other"
        clear = "1" if (var or {}).get("clearance") else "0"
        days, inwin = window_state(cat)
        if dest in methods:
            kind = "gift" if dest.startswith("gift_card") else ("original" if dest in paid else "other_on_file")
        else:
            kind = "not_on_file"
        gates.update(cat=cat, clear=clear, days=days, inwin=inwin, dest=kind)
        if status != "delivered":
            fail("invalid_status")
        if kind == "not_on_file":
            fail("destination_not_allowed")
        if clear == "1":
            fail("final_sale")
        if inwin == "0":
            fail("window_expired")
        if dest:
            act = ("return_delivered_order_items", {"order_id": req.order_id, "item_ids": [item_id], "payment_method_id": dest, "reason": req.reason})
        return _case(op, gates, d0, act)

    # exchange (delivered) or modify (pending)
    old = [i for i in req.items if i in items]
    new = [i for i in req.items if i not in items]
    pay = req.pay or orig
    if len(old) != 1 or len(new) != 1:
        fail("not_found")
        return _case(op, gates, d0, None)
    it, prod, var = item_info(old[0])
    nvar = (prod or {}).get("variants", {}).get(new[0])
    cat = str((prod or {}).get("category", "other"))
    cat = cat if cat in VOCAB["cat"] else "other"
    gates.update(new_ok="1" if (nvar and nvar.get("available")) else "0", new_clear="1" if (nvar or {}).get("clearance") else "0")
    old_price = it["price"]
    diff = (nvar["price"] - old_price) if nvar else 0.0
    gates["diff"] = _diff_bucket(diff)
    ptype = _pay_type(pay) if pay else "credit"
    gates["pay"] = ptype
    bal = "na"
    if ptype == "gift" and diff > 0.005:
        bal = "cover" if methods.get(pay, {}).get("balance", 0) + 1e-9 >= diff else "short"
    gates["bal"] = bal
    on_file = pay in methods
    if op == "exchange":
        days, inwin = window_state(cat)
        gates.update(cat=cat, clear_old="1" if (var or {}).get("clearance") else "0", days=days, inwin=inwin)
        if status != "delivered":
            fail("invalid_status")
        if not on_file:
            fail("destination_not_allowed")
        if gates["clear_old"] == "1":
            fail("final_sale")
        if inwin == "0":
            fail("window_expired")
    else:
        gates["orig"] = "orig" if pay in paid else "other"
        if status != "pending":
            fail("invalid_status")
        if not on_file or (pay not in paid and ptype != "gift"):
            fail("destination_not_allowed")
    if not nvar:
        fail("not_found")
    elif not nvar.get("available") or nvar.get("clearance"):
        fail("service_not_offered")
    if bal == "short":
        fail("insufficient_balance")
    if pay:
        tool = "exchange_delivered_order_items" if op == "exchange" else "modify_pending_order_items"
        act = (tool, {"order_id": req.order_id, "item_ids": [old[0]], "new_item_ids": [new[0]], "payment_method_id": pay})
    return _case(op, gates, d0, act)
