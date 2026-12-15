"""Banking L2/L3 paired-action view for the single-vs-four neural-view study.

Pseudocode
    verify raw_sha256 of root/l{2,3}_{rules,nearest}/episodes.jsonl against the committed cells.json
    for tier in (2, 3): read both arms; pair records by task id and phase (counts must match exactly)
        require identical public instruction, case and pre-decision tool calls in the two arms
        decode both traces with ``validate_trace`` (``actor.decode`` inside) -> normalized Case + final action
        render four lines: Context, two options in hash-chosen order and assignment, reply line
        serving record -> practice row (reward of both options); test record -> question + local truth

Pairing: option A is the pinned recorded-rules arm (the default, ``baseline``); option B is the nearest-
neighbour arm. Rewards are the logged binary scores. Offline truth rows are joined to questions by id
in the local verifier only; nothing outside ``truth`` carries the window, category, form or baseline.

Assumptions: only the normalized public fields of ``actor.Case`` are shown (amounts in dollars, no
simulator identifiers, no names); a ranked case shows legs in leg order and a batch its lines in line
order; a field the observations leave empty is omitted. Other conventions are stated at their use.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from lab.score_memory.bridge import fingerprint, validate_trace
from lab.score_memory.spec import Case, Item

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / "lab/experiments/results/2026-12-12-score-only-rule-acquisition/cells.json"
TIERS = (2, 3)
DEFAULT_ARM, COMPARATOR_ARM = "rules", "nearest"
COUNTS = {2: (500, 387), 3: (600, 551)}  # (serving, test) per arm
CATEGORIES = ("hidden", "fully_specified")
SEED = 0
DECISIONS = ("approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch")
VERBS = ("approve", "deny", "escalate")
REPLY = "Reply with River or Stone."

_FORBIDDEN = re.compile(
    r"\b(?:phase|window|serving|government|hidden|fully[ _]specified|policy|strategy|rules?|nearest|"
    r"comparator|default|baseline|recorded|pinned)\b|\b(?:TXN|LIM|TRF|ACC|MER|PAY)-\d",
    re.IGNORECASE,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ------------------------------------------------------------------ integrity
def verify_hashes(root: Path, cells_path: Path = CELLS, tiers=None, arms=(DEFAULT_ARM, COMPARATOR_ARM)) -> None:
    """Fail unless each raw log hashes to the raw_sha256 committed in cells.json."""
    cells = json.loads(Path(cells_path).read_text())
    for tier in tiers or TIERS:
        for arm in arms:
            found = [c for c in cells if c["tier"] == tier and c["arm"] == arm]
            _check(len(found) == 1, f"cells.json lacks exactly one cell for l{tier}_{arm}")
            digest = hashlib.sha256()
            with (Path(root) / f"l{tier}_{arm}" / "episodes.jsonl").open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            _check(digest.hexdigest() == found[0]["raw_sha256"], f"raw log hash differs from cells.json: l{tier}_{arm}")


# ------------------------------------------------------------------ reading
def _read(path: Path) -> list[dict]:
    with path.open() as f:
        _check("config" in json.loads(next(f)), f"missing config line: {path}")
        return [json.loads(line) for line in f if line.strip()]


def _decision(trace: list[dict]) -> dict:
    found = [s for s in trace if s.get("kind") == "tool" and s.get("name") in DECISIONS and not s.get("rejected")]
    _check(len(found) == 1, "expected exactly one decision step")
    return found[0]


def _pre_action(trace: list[dict]) -> list[tuple[str, str, str]]:
    """(name, args, observation) of every step before the decision, serialized for comparison."""
    out = []
    decision = _decision(trace)
    for s in trace:
        if s is decision:
            break
        out.append((s["name"], json.dumps(s.get("args"), sort_keys=True), str(s.get("obs"))))
    return out


def final_action(trace: list[dict], case: Case) -> tuple:
    """Canonical final action: ('approve',), (verb, reason), ('leg', n) or ('batch', ((line, verb, reason), ...))."""
    step = _decision(trace)
    name, args = step["name"], step.get("args") or {}
    form = case.form
    if name == "approve_case":
        _check(form == "single", "approve_case on a composite case")
        return ("approve", "")
    if name in ("deny_case", "escalate_case"):
        return (name.split("_")[0], str(args.get("reason") or ""))
    if name == "execute_leg":
        _check(form == "legs" and isinstance(args.get("leg"), int), "bad execute_leg")
        return ("leg", args["leg"])
    _check(name == "decide_batch" and form == "lines", "decision does not fit the case form")
    rows = []
    for d in args.get("decisions") or []:
        _check(isinstance(d.get("line"), int) and d.get("action") in VERBS, "bad batch decision")
        rows.append((d["line"], d["action"], str(d.get("reason") or "")))
    _check(len(rows) == len(case.entries), "batch does not cover every line")
    return ("batch", tuple(sorted(rows)))


# ------------------------------------------------------------------ rendering
def _clean(text: str) -> str:
    return " ".join(str(text).split())


def _usd(cents: int) -> str:
    return f"${cents // 100:,}.{cents % 100:02d}"


def _entry_phrases(item: Item) -> list[str]:
    if item.kind == "txn":
        out = [f"card charge of {_usd(item.amount)}"]
        if item.category:
            out.append(f"category {_clean(item.category)}")
        if item.region:
            out.append(f"merchant region {_clean(item.region)}")
    elif item.kind == "lim":
        out = [f"limit increase request to {_usd(item.amount)}"]
    else:
        out = [f"outbound transfer of {_usd(item.amount)}"]
        if item.jurisdiction:
            out.append(f"payee jurisdiction {_clean(item.jurisdiction)}")
        if item.days >= 0:
            out.append(f"payee added {item.days} days ago")
    return out


def _account_phrases(item: Item) -> dict[str, str]:
    out = {}
    if item.verification:
        out["verification"] = f"verification {_clean(item.verification)}"
    if item.standing:
        out["standing"] = f"standing {_clean(item.standing)}"
    if item.kind == "txn":
        out["today"] = f"{_usd(item.today)} already approved today"
    return out


def describe(case: Case) -> str:
    """Public situation: each entry's facts, then the account facts shared by all entries."""
    items = [item for _, item in case.entries]
    accounts = [_account_phrases(item) for item in items]
    keys = [k for k in accounts[0] if all(a.get(k) == accounts[0][k] for a in accounts)]
    keys += [k for k in dict.fromkeys(k for a in accounts for k in a) if k not in keys]
    shared = [accounts[0][k] for k in keys if all(a.get(k) == accounts[0][k] for a in accounts)]
    parts = []
    for (num, item), acct in zip(case.entries, accounts, strict=True):
        own = [acct[k] for k in keys if k in acct and acct[k] not in shared]
        text = ", ".join(_entry_phrases(item) + own)
        parts.append(
            text if case.form == "single" else f"{'alternative' if case.form == 'legs' else 'line'} {num}: {text}"
        )
    lead = {
        "single": "Pending case: ",
        "legs": "Pending case with ranked alternatives, most preferred first, and the customer accepts any: ",
        "lines": f"Pending payment batch of {len(parts)} lines that each need their own action: ",
    }[case.form]
    text = lead + "; ".join(parts) + "."
    if shared:
        text += " Account: " + ", ".join(shared) + "."
    return text + " Which final decision should be made?"


def render_action(action: tuple) -> str:
    kind, value = action
    if kind == "approve":
        return "approve the case"
    if kind == "leg":
        return f"carry out alternative {value}"
    if kind == "batch":
        return "; ".join(
            f"line {line} " + (verb if not reason else f"{verb} (reason {_clean(reason)})")
            for line, verb, reason in value
        )
    suffix = f", reason {_clean(value)}" if value else ""
    return ("deny the case" if kind == "deny" else "escalate to manual review") + suffix


def _bit(salt: str, ident: str) -> int:
    return hashlib.sha256(f"{SEED}|{salt}|{ident}".encode()).digest()[0] & 1


def render_prompt(case: Case, default: tuple, other: tuple, ident: str) -> tuple[str, int]:
    """(four-line prompt, baseline index). Assignment and listing order are independent hash bits."""
    swapped = int(_bit("assign", ident))  # 1: River holds the comparator's action, Stone the default's
    river, stone = (other, default) if swapped else (default, other)
    lines = {"River": f"River: {render_action(river)}", "Stone": f"Stone: {render_action(stone)}"}
    first, second = ("Stone", "River") if _bit("order", ident) else ("River", "Stone")
    prompt = "\n".join([f"Context: {describe(case)}", lines[first], lines[second], REPLY])
    _check(
        len(prompt.split("\n")) == 4
        and all("\r" not in x for x in prompt.split("\n"))
        and not _FORBIDDEN.search(prompt),
        "prompt violates the four-line or exposure contract",
    )
    return prompt, swapped


# ------------------------------------------------------------------ build
def _pair(tier: int, mine: list[dict], theirs: list[dict], phase: str) -> list[dict]:
    """Pair the two arms' records of one phase. A test record's timestamp is the training length when it ran:
    the number of serving records before it in file order (the as-of time, not the row position)."""

    def select(rows: list[dict]) -> list[tuple[dict, int]]:
        before, out = 0, []
        for r in rows:
            if r["phase"] == phase:
                out.append((r, before))
            before += r["phase"] == "serving"
        return out

    a, b = select(mine), select(theirs)
    serving, test = COUNTS[tier]
    _check(len(a) == len(b) == (serving if phase == "serving" else test), f"unexpected {phase} count in l{tier}")
    rows = []
    for (x, nx), (y, ny) in zip(a, b, strict=True):
        _check(
            all(x[k] == y[k] for k in ("task_id", "timestamp", "window", "category", "instruction")),
            "arms disagree on the episode",
        )
        _check(
            x["timestamp"] == nx + (phase == "serving") and y["timestamp"] == ny + (phase == "serving"),
            "timestamp differs from the number of preceding serving records",
        )
        _check(_pre_action(x["trace"]) == _pre_action(y["trace"]), "pre-action tools differ across arms")
        _check(x["reward"] in (0, 1) and y["reward"] in (0, 1), "non-binary reward")
        rows.append({DEFAULT_ARM: x, COMPARATOR_ARM: y})
    return rows


def _episode(tier: int, pair: dict, phase: str, position: int, seen: set) -> tuple[dict, dict]:
    x, y = pair[DEFAULT_ARM], pair[COMPARATOR_ARM]
    ident = fingerprint(x["task_id"])
    _check(ident not in seen, "duplicate task id")
    seen.add(ident)
    case_x, _ = validate_trace(x["trace"])
    case_y, _ = validate_trace(y["trace"])
    _check(case_x == case_y, "arms decode different cases")
    default, other = final_action(x["trace"], case_x), final_action(y["trace"], case_y)
    prompt, swapped = render_prompt(case_x, default, other, ident)
    rewards = [float(x["reward"]), float(y["reward"])]
    if swapped:
        rewards.reverse()
    distinct = default != other
    stream = f"bank{tier}"
    t = x["timestamp"]
    if phase == "serving":
        _check(t == position, "serving timestamps must be 1-based and consecutive")
        return {"id": ident, "stream": stream, "t": t, "prompt": prompt, "reward": rewards, "distinct": distinct}, {}
    _check(x["category"] in CATEGORIES, "unexpected category")
    question = {"id": ident, "stream": stream, "t": t, "prompt": prompt, "distinct": distinct}
    truth = {
        "id": ident,
        "stream": stream,
        "t": t,
        "reward": rewards,
        "baseline": int(swapped),
        "group": str(x["window"]),
        "category": x["category"],
        "form": case_x.form,
    }
    return question, truth


def build(root: Any, cells_path: Path = CELLS) -> dict:
    """Return {'practice': [...], 'questions': [...], 'truth': [...]} from the L2/L3 rules and nearest logs."""
    root = Path(root)
    verify_hashes(root, cells_path)
    out: dict[str, list] = {"practice": [], "questions": [], "truth": []}
    seen: set = set()
    for tier in TIERS:
        logs = {arm: _read(root / f"l{tier}_{arm}" / "episodes.jsonl") for arm in (DEFAULT_ARM, COMPARATOR_ARM)}
        serving = _pair(tier, logs[DEFAULT_ARM], logs[COMPARATOR_ARM], "serving")
        test = _pair(tier, logs[DEFAULT_ARM], logs[COMPARATOR_ARM], "test")
        for i, pair in enumerate(serving, 1):
            out["practice"].append(_episode(tier, pair, "serving", i, seen)[0])
        for pair in test:
            question, truth = _episode(tier, pair, "test", 0, seen)
            out["questions"].append(question)
            out["truth"].append(truth)
    return out
