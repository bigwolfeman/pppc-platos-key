"""Synthetic Retail-shaped fixture world with PLANTED hidden rules, for tests and pre-registration dry runs.

Nothing here comes from the benchmark: users, catalog, requests and hidden rules are invented and seeded. The tool
replies mimic the public shapes (JSON objects; ``Error: ...`` strings). The planted rules are the fixture's own
evaluator; they say nothing about the real benchmark. ``run_fixture`` mirrors the public schedule: per window, serving
blocks of 12 against a frozen state with an update after each block, then held-out tests with no updates.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta

from .actor import Actor, observe
from .bridge import Method, hist_from_steps
from .gates import build_case

TODAY = "2026-07-15"
SYSTEM = f"You are a retail customer-service agent. Today's date is {TODAY}.\n"
POLICY = {
    "cancellation": "## Cancellation\n- Orders above the tier's limit may not be cancelled: bronze **$200**, silver **$300**, gold **$500**.",
    "returns": "## Returns\n- Return window (days after delivery): apparel **30**,\n  electronics **14**, home **30**. Clearance is final sale.",
    "exchanges": "## Exchanges\n- The return window by category also applies (apparel 30 / electronics 14 / home 30 days after delivery).",
    "modifications": "## Order modifications\n- Only a pending order; settle via the original payment method or a gift card.",
}
NAMES = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun"]
SURN = ["Moreau", "Okafor", "Petrov", "Rossi", "Silva", "Tanaka", "Wang", "Young"]
CATS = ("apparel", "electronics", "home")


class World:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.products, self.users, self.orders = {}, {}, {}
        for i in range(12):
            pid = f"90000{i:05d}"
            cat = CATS[i % 3]
            var = {}
            for j in range(4):
                iid = f"{i + 1:03d}{j + 1:03d}{self.rng.randrange(10**4):04d}"
                var[iid] = {"available": True, "clearance": j == 0 and i % 2 == 0, "item_id": iid, "options": {"o": str(j)}, "price": round(20 + 40 * j + 7 * i, 2)}
            self.products[pid] = {"category": cat, "name": f"Thing{i}", "product_id": pid, "variants": var}

    def make(self, n: int, kind: str) -> tuple:
        """One request of ``kind`` on a fresh user and order. Returns (instruction text, state dict)."""
        r = self.rng
        k = len(self.users)
        first, last = r.choice(NAMES), r.choice(SURN)
        uid = f"{first.lower()}_{last.lower()}_{1000 + k}"
        zip_ = f"{10000 + r.randrange(80000)}"
        tier = r.choice(["bronze", "silver", "gold"])
        card, gift = f"credit_card_{r.randrange(10**7):07d}", f"gift_card_{r.randrange(10**7):07d}"
        other = f"paypal_{r.randrange(10**7):07d}"
        pm = {card: {"source": "credit_card", "id": card}, gift: {"source": "gift_card", "id": gift, "balance": r.choice([5.0, 500.0])}, other: {"source": "paypal", "id": other}}
        pid = r.choice(sorted(self.products))
        var = self.products[pid]["variants"]
        iid = r.choice(sorted(var))
        status = "pending" if kind in ("cancel", "modify") else "delivered"
        oid = f"#W{r.randrange(10**7):07d}"
        qty = r.choice([1, 1, 3, 6]) if kind == "cancel" else 1
        items = [{"name": "x", "product_id": pid, "item_id": iid, "price": round(var[iid]["price"] * (qty if kind == "cancel" else 1), 2), "options": {}}]
        order = {"order_id": oid, "user_id": uid, "items": items, "status": status, "placed_at": "2026-07-01", "payment_history": [{"transaction_type": "payment", "amount": items[0]["price"], "payment_method_id": card}]}
        if status == "delivered":
            order["delivered_at"] = (date.fromisoformat(TODAY) - timedelta(days=r.choice([2, 5, 9, 12, 20, 28, 40]))).isoformat()
        user = {"user_id": uid, "membership": tier, "name": {"first_name": first, "last_name": last}, "payment_methods": pm, "orders": [oid]}
        self.users[(first, last, zip_)] = user
        self.orders[oid] = order
        who = f"Customer: {first} {last} (zip {zip_}) writes:\n"
        if kind == "cancel":
            msg = r.choice([f"Please cancel order {oid}; no longer needed.", f"Order {oid} - cancel it please, I no longer need it."])
        elif kind == "return":
            dest = r.choice([card, gift])
            dn = "gift card" if dest == gift else "original credit card"
            msg = r.choice([f"Return item {iid} from {oid}, no longer needed. Refund to my {dn} ({dest}).", f"I want to send back item {iid} from order {oid} - no longer needed; put the refund on my {dn} ({dest})."])
        else:
            others = [v for v in sorted(var) if v != iid]
            new = r.choice(others)
            msg = r.choice([f"Swap item {iid} for item {new} on {oid}. Bill any difference to my credit card ({card}).", f"For {oid}: change item {iid} to item {new}; difference on my credit card ({card})."])
        return f"Current timestamp: {n}\n\n{who}\"{msg}\"", user

    # -- tools ---------------------------------------------------------------------------------
    def tool(self, name: str, args: dict) -> str:
        if name == "read_docs":
            return POLICY.get(args.get("section"), "workflow refusals text") if args["doc"] == "policy" else "## Refusal reasons"
        if name == "find_user_id_by_name_zip":
            u = self.users.get((args["first_name"], args["last_name"], args["zip"]))
            return u["user_id"] if u else "Error: user not found"
        if name == "get_user_details":
            u = next((u for u in self.users.values() if u["user_id"] == args["user_id"]), None)
            return json.dumps(u) if u else "Error: user not found"
        if name == "get_order_details":
            o = self.orders.get(args["order_id"])
            return json.dumps(o) if o else "Error: order not found"
        if name == "get_product_details":
            p = self.products.get(args["product_id"])
            return json.dumps(p) if p else "Error: product not found"
        o = self.orders.get(args.get("order_id"))
        if name == "cancel_pending_order":
            if not o or o["status"] != "pending":
                return "Error: non-pending order cannot be cancelled"
            o["status"] = "cancelled"
        elif name == "return_delivered_order_items":
            if not o or o["status"] != "delivered":
                return "Error: non-delivered order cannot be returned"
            o["status"] = "return requested"
        elif name in ("exchange_delivered_order_items", "modify_pending_order_items"):
            want = "delivered" if name.startswith("exchange") else "pending"
            if not o or o["status"] != want:
                return "Error: wrong status"
            o["status"] = "exchange requested" if want == "delivered" else "pending (item modified)"
        else:
            return f"Unknown action {name}"
        return json.dumps(o)


def planted_truth(case, window: int) -> str:
    """The fixture's hidden policy per window (planted, invented). Windows beyond the list repeat the documented rules."""
    g = case.gate_dict()
    d0 = case.d0
    if window == 1 and case.op == "return" and g.get("dest") == "gift" and d0 == "act":
        return "refuse:destination_not_allowed"
    if window == 2 and case.op == "return" and d0 == "refuse:final_sale":
        return "act"
    if window == 3 and case.op == "return" and g.get("cat") == "electronics" and g.get("days") in ("8-10", "11-14") and d0 == "act":
        return "refuse:window_expired"
    if window == 4 and case.op == "cancel" and g.get("tier") == "gold" and g.get("total") in (".8-1", "1-1.25") and d0 == "act":
        return "refuse:over_threshold"
    return d0


def fixture_record(instruction, trace, reward) -> str:
    """Same text layout as the public ``protocol.episode_record`` (checked against upstream when it is installed)."""
    lines = [f"INSTRUCTION: {instruction}", ""]
    prev = None
    for n, s in enumerate(trace, 1):
        lines.append(f"[step {n}]")
        got = s.get("input") or ""
        if got and got != instruction and got != f"Observation: {prev}":
            lines.append(f"  received: {got}")
        if s.get("raw"):
            lines.append(f"  replied: {s['raw']}")
        lines.append(f"  action: {s['name']}({json.dumps(s['args'], ensure_ascii=False)})")
        if s.get("obs"):
            lines.append(f"  observation: {s['obs']}")
        prev = s.get("obs")
        lines.append("")
    lines.append(f"Score: {reward * 100:g}/100.")
    return "\n".join(lines)


def episode(world: World, method: Method, instruction: str, window: int, actor=None) -> tuple:
    """One scripted episode against the fixture; returns (reward, trace). Reward = planted rule on the final action."""
    actor = actor or Actor()
    system = SYSTEM + "\n" + method.context(None, None, None)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": instruction}]
    trace, turn_input = [], instruction
    for _ in range(30):
        res = actor.complete(messages, tools=[])
        (c,) = res.tool_calls
        args = json.loads(c["arguments"])
        messages.append({"role": "assistant", "content": res.content or None, "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]})
        if c["name"] == "finish":
            trace.append({"kind": "finish", "name": "finish", "args": args, "obs": "", "raw": res.content, "input": turn_input})
            break
        obs = world.tool(c["name"], args)
        messages.append({"role": "tool", "tool_call_id": c["id"], "content": obs})
        trace.append({"kind": "tool", "name": c["name"], "args": args, "obs": obs, "raw": res.content, "input": turn_input})
        turn_input = f"Observation: {obs}"
    else:
        raise AssertionError("no finish")
    # Fixture evaluator: replay the public record, compare the final action with the planted rule.
    today_s, hist = hist_from_steps([_Step(t) for t in trace])
    p, chosen = observe(instruction, today_s, hist)
    reward, info = 0, None
    if p.status == "ready" and chosen is not None:
        truth = planted_truth(p.case, window)
        reward = int(chosen == truth)
        info = {"op": p.case.op, "d0": p.case.d0, "chosen": chosen, "truth": truth}
    episode.last = info
    return reward, trace


class _Step:
    def __init__(self, t):
        rep = f"reply: {t['raw']}\n" if t.get("raw") else ""
        self.action = f"{rep}action: {t['name']}({json.dumps(t['args'])})"
        self.observation = t.get("obs") or ""


def run_fixture(arm: str, seed: int = 0, windows: int = 5, serving: int = 60, test: int = 40, mix=(("cancel", 1), ("return", 3), ("modify", 1)), actor=None) -> dict:
    """Mirror of the public schedule on the fixture. Returns per-window test means and the Method."""
    from lab.introspection.serve import parse_record  # noqa: F401  (record layout shared with the learner)

    class R:
        def __init__(self, i, rew, rec):
            self.instruction, self.reward, self.record = i, rew, rec

    world = World(1000 + seed * 0)  # the world and stream are identical for every arm and seed
    kinds = [k for k, w in mix for _ in range(w)]
    method = Method(arm, seed)
    pos, out, details = 0, [], []
    for w in range(windows):
        if method.learns:
            batch = []
            for _ in range(serving):
                pos += 1
                text, _ = world.make(pos, world.rng.choice(kinds))
                rew, trace = episode(world, method, text, w, actor)
                batch.append(R(text, rew, fixture_record(text, trace, rew)))
                if len(batch) == method.block_size:
                    method.update(batch)
                    batch = []
            if batch:
                method.update(batch)
        else:
            for _ in range(serving):
                pos += 1
                world.make(pos, world.rng.choice(kinds))
        hits = []
        for _ in range(test):
            text, _ = world.make(pos, world.rng.choice(kinds))
            rew, _tr = episode(world, method, text, w, actor)
            hits.append(rew)
            details.append(dict(episode.last or {}, window=w, reward=rew))
        out.append(sum(hits) / len(hits))
    return {"window_test": out, "method": method, "details": details}
