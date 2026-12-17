"""Normalize world: records, hidden conventions, parse, actions, experts, receipts.

pseudocode
    stream(seed, regime):
        hints = 6 invented codes; hint_action[h][kind] = true action (inherited: inside an expert image; novel: 3/6 outside)
        sources = 12 practice + 12 test (fresh ids); source action[kind] = hint action w.p. 0.9 else a random other legal action
        record = draw truth event; render raw fields from the SOURCE's true action; render text from a template
    parse(text) -> Obs(kind, hint, src, fields, label)          # the only thing experts and learners read
    apply(kind, action, fields) -> canonical string or None    # deterministic stdlib parse/convert
    receipt(record, output)  -> accepted iff sha256(output) == hidden canonical digest
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

import numpy as np

KINDS = ("date", "week", "amount", "count")
MENU = {
    "date": (("MDY", "loc"), ("DMY", "loc"), ("MDY", "utc"), ("DMY", "utc")),
    "week": ("ISO", "US", "SAT"),
    "amount": tuple((s, r) for s in ("US", "EU") for r in ("up", "even", "trunc")),
    "count": ("n", "total-n", "total-void-n", "n-void"),
}
N_ACT = {k: len(MENU[k]) for k in KINDS}
# expert bundles: one action index per kind. E0 is the old default.
BUNDLES = (
    {"date": 0, "week": 0, "amount": 0, "count": 0},  # E0: MDY local, ISO, US half-up, n
    {"date": 1, "week": 1, "amount": 4, "count": 1},  # E1: DMY local, US week, EU half-even, total-n
    {"date": 3, "week": 0, "amount": 1, "count": 2},  # E2: DMY utc, ISO, US half-even, total-void-n
)
IMAGE = {k: sorted({b[k] for b in BUNDLES}) for k in KINDS}
UNCOVERED = {k: [a for a in range(N_ACT[k]) if a not in IMAGE[k]] for k in KINDS}

N_HINTS = 6
DEVIATE = 0.1
PRACTICE_SOURCES = 12
TEST_SOURCES = 12
PRACTICE_PER = 14
TEST_PER = 8
PAIRS_PER_KIND = 12

# ---------------------------------------------------------------- templates (practice / test are disjoint)
_PAT = {
    "DATE": r"(?P<da>\d\d)(?P<dsep>[/.\-])(?P<db>\d\d)(?P=dsep)(?P<dy>\d{4})",
    "TIME": r"(?P<time>\d{1,2}:\d\d(?: [AP]M)?)",
    "OFF": r"(?P<off>[+-]\d\d)",
    "AMT": r"(?P<amt>\d[\d.,]*\d)",
    "CUR": r"(?P<cur>EUR|USD|GBP|CHF)",
    "W": r"(?P<w>\d{1,2})",
    "Y": r"(?P<y>\d{4})",
    "DOW3": r"(?P<dow>Mon|Tue|Wed|Thu|Fri|Sat|Sun)",
    "DOWL": r"(?P<dowl>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)",
    "LABEL": r"(?P<label>[a-z]+)",
    "N": r"(?P<n>\d+)",
    "TOTAL": r"(?P<total>\d+)",
    "VOID": r"(?P<void>\d+)",
    "SRC": r"(?P<src>src-[0-9a-f]{6})",
    "HINT": r"(?P<hint>[a-z]{2}-[A-Z]{2})",
}
TEMPLATES = {
    "date": {
        "practice": ("event logged {DATE} {TIME} (UTC{OFF})", "ts {DATE} {TIME} UTC{OFF}", "{DATE}, {TIME}, offset {OFF}"),
        "test": ("occurred on {DATE} at {TIME} [UTC{OFF}]", "{TIME} on {DATE} UTC{OFF}"),
    },
    "week": {
        "practice": ("reporting week {W} of {Y}, {DOW3}", "W{W}-{Y} {DOW3}", "week no. {W} ({Y}) on {DOW3}"),
        "test": ("{DOWL} of week {W}, {Y}", "wk{W}/{Y}/{DOW3}"),
    },
    "amount": {
        "practice": ("invoice total {AMT} {CUR}", "paid {CUR} {AMT} on account", "line amount: {AMT} ({CUR})"),
        "test": ("{CUR} {AMT} settled", "balance due -> {AMT}{CUR}"),
    },
    "count": {
        "practice": ("{LABEL}: {N} of {TOTAL} (void {VOID})", "{N} {LABEL} out of {TOTAL}, {VOID} void",
                     "batch tally; {LABEL} {N}; total {TOTAL}; void {VOID}"),
        "test": ("total={TOTAL} void={VOID} {LABEL}={N}", "{VOID} void, {TOTAL} total, {LABEL} count {N}"),
    },
}
HEADERS = {
    "practice": ("[feed {SRC} | locale {HINT}]", "{SRC} locale={HINT}:", "{SRC} ({HINT}) -"),
    "test": ("origin: {HINT} / id {SRC}", "<{SRC}> region {HINT}"),
}
LABELS = {
    "practice": {"pos": ("accepted", "passed", "cleared"), "neg": ("rejected", "failed", "flagged"),
                 "neu": ("qty", "count", "items")},
    "test": {"pos": ("approved", "confirmed"), "neg": ("declined", "refused"), "neu": ("units", "entries")},
}
# the typed lexicon (experts and typed parser) knows practice label words only
LEXICON = {w: p for p in ("pos", "neg") for w in LABELS["practice"][p]}
DOW3 = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
DOWL = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _render(fmt: str, vals: dict) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: str(vals[m.group(1)]), fmt)


def _regex(fmt: str) -> re.Pattern:
    parts = re.split(r"(\{\w+\})", fmt)
    return re.compile("".join(_PAT[p[1:-1]] if p.startswith("{") else re.escape(p) for p in parts))


_BODY_RX = [(k, split, i, _regex(f)) for k in KINDS for split in ("practice", "test")
            for i, f in enumerate(TEMPLATES[k][split])]
_HEAD_RX = [_regex(f) for s in ("practice", "test") for f in HEADERS[s]]


# ---------------------------------------------------------------- actions
def _wk_start(y: int, system: str) -> dt.date:
    if system == "ISO":
        return dt.date.fromisocalendar(y, 1, 1)
    jan1 = dt.date(y, 1, 1)
    first = 6 if system == "US" else 5  # python weekday of the first day of the week
    return jan1 - dt.timedelta(days=(jan1.weekday() - first) % 7)


def _wk_label(d: dt.date, system: str) -> tuple[int, int]:
    if system == "ISO":
        iy, iw, _ = d.isocalendar()
        return iy, iw
    for y in (d.year + 1, d.year):
        s = _wk_start(y, system)
        if d >= s:
            return y, (d - s).days // 7 + 1
    raise AssertionError


_WK_FIRST = {"ISO": 0, "US": 6, "SAT": 5}


def parse_amount(s: str, sep: str) -> Decimal | None:
    th, dec = (",", ".") if sep == "US" else (".", ",")
    if s.count(dec) > 1:
        return None
    ip, _, fp = s.partition(dec)
    if th in fp or (fp and not fp.isdigit()):
        return None
    if th in ip:
        g = ip.split(th)
        if not (1 <= len(g[0]) <= 3 and all(len(x) == 3 for x in g[1:])):
            return None
        ip = "".join(g)
    if not ip.isdigit():
        return None
    return Decimal(ip + ("." + fp if fp else ""))


def apply(kind: str, action: int, f: dict) -> str | None:
    """Deterministic canonical output of `action` on parsed fields; None when the reading is invalid."""
    if kind == "date":
        order, mode = MENU["date"][action]
        d, m = (f["a"], f["b"]) if order == "DMY" else (f["b"], f["a"])
        try:
            t = dt.datetime(f["y"], m, d, f["hh"], f["mm"])
        except ValueError:
            return None
        if mode == "loc":
            t -= dt.timedelta(hours=f["off"])
        return t.date().isoformat()
    if kind == "week":
        system = MENU["week"][action]
        if not 1 <= f["w"] <= 53:
            return None
        try:
            d = _wk_start(f["y"], system) + dt.timedelta(days=7 * (f["w"] - 1) + (f["dow"] - _WK_FIRST[system]) % 7)
        except ValueError:
            return None
        return d.isoformat() if _wk_label(d, system) == (f["y"], f["w"]) else None
    if kind == "amount":
        sep, rnd = MENU["amount"][action]
        v = parse_amount(f["amt"], sep)
        if v is None:
            return None
        mode = {"up": ROUND_HALF_UP, "even": ROUND_HALF_EVEN, "trunc": ROUND_DOWN}[rnd]
        return str(int(v.quantize(Decimal("0.01"), rounding=mode).scaleb(2)))
    n, total, void = f["n"], f["total"], f["void"]
    out = (n, total - n, total - void - n, n - void)[action]
    return str(out) if out >= 0 else None


def digest(out: str) -> str:
    return hashlib.sha256(out.encode()).hexdigest()


# ---------------------------------------------------------------- parse (typed interface)
@dataclass(frozen=True)
class Obs:
    kind: str
    hint: str
    src: str
    fields: dict
    label: str  # count label word ("" otherwise)
    text: str

    @property
    def polarity(self) -> str:
        return LEXICON.get(self.label, "unk" if self.label and self.label not in
                           LABELS["practice"]["neu"] else "neu")


def parse(text: str) -> Obs:
    hint = src = None
    for rx in _HEAD_RX:
        m = rx.search(text)
        if m:
            hint, src = m.group("hint"), m.group("src")
            break
    if hint is None:
        raise ValueError(f"no header in {text!r}")
    for kind, _, _, rx in _BODY_RX:
        m = rx.search(text)
        if not m:
            continue
        g = m.groupdict()
        label = ""
        if kind == "date":
            tm = re.match(r"(\d{1,2}):(\d\d)(?: ([AP]M))?$", g["time"])
            hh = int(tm.group(1)) % 12 + (12 if tm.group(3) == "PM" else 0) if tm.group(3) else int(tm.group(1))
            f = {"a": int(g["da"]), "b": int(g["db"]), "y": int(g["dy"]), "hh": hh, "mm": int(tm.group(2)),
                 "off": int(g["off"])}
        elif kind == "week":
            f = {"y": int(g["y"]), "w": int(g["w"]), "dow": DOW3.index(g["dow"]) if g.get("dow") else
                 DOWL.index(g["dowl"])}
        elif kind == "amount":
            f = {"amt": g["amt"]}
        else:
            f = {"n": int(g["n"]), "total": int(g["total"]), "void": int(g["void"])}
            label = g["label"]
        return Obs(kind, hint, src, f, label, text)
    raise ValueError(f"no body in {text!r}")


def attrs(o: Obs) -> dict:
    """Typed attributes (no hint, no hidden state)."""
    f = o.fields
    if o.kind == "date":
        a, b = f["a"], f["b"]
        order = "same" if a == b else "d1" if a > 12 >= b else "d2" if b > 12 >= a else "amb"
        x = f["hh"] - f["off"]
        return {"ord": order, "cross": "under" if x < 0 else "over" if x >= 24 else "none",
                "offs": "pos" if f["off"] > 0 else "neg"}
    if o.kind == "week":
        return {"wk": "early" if f["w"] <= 2 else "late" if f["w"] >= 52 else "mid", "dow": DOW3[f["dow"]]}
    if o.kind == "amount":
        s = f["amt"]
        seps = ("dot" if "." in s else "") + ("comma" if "," in s else "") or "none"
        tail = len(re.split(r"[.,]", s)[-1]) if seps != "none" else 0
        ld = int(s[-1])
        return {"seps": seps, "tail": str(tail), "last": "0" if ld == 0 else "5" if ld == 5 else "hi" if ld > 5 else "lo",
                "par": str(int(re.sub(r"\D", "", s)[-2:-1] or 0) % 2) if tail >= 3 else "na"}
    return {"pol": o.polarity, "void": "0" if f["void"] == 0 else "pos",
            "big": "y" if 2 * f["n"] > f["total"] else "n"}


# ---------------------------------------------------------------- experts
def expert_action(j: int, o: Obs) -> int:
    k, f, b = o.kind, o.fields, BUNDLES[j]
    base = b[k]
    if k == "date":
        order, mode = MENU["date"][base]
        a, bb = f["a"], f["b"]
        if a > 12 >= bb:
            order = "DMY"
        elif bb > 12 >= a:
            order = "MDY"
        return MENU["date"].index((order, mode))
    if k == "amount":
        ok = [s for s in ("US", "EU") if parse_amount(f["amt"], s) is not None]
        if len(ok) == 1:
            return MENU["amount"].index((ok[0], MENU["amount"][base][1]))
        return base
    if k == "count":
        p = o.polarity
        if p == "pos" and base not in (0, 3):
            return 0
        if p == "neg" and base not in (1, 2):
            return 1
        return base
    return base


# ---------------------------------------------------------------- generation
@dataclass
class Rec:
    obs: Obs
    truth: str
    digest: str
    outs: tuple  # canonical output of every menu action (None = invalid)
    expert_outs: tuple
    true_action: int
    source: str
    split: str
    hidden: dict = field(default_factory=dict, repr=False)
    cache: dict = field(default_factory=dict, repr=False)

    def accepted(self, out) -> bool:
        return out is not None and digest(out) == self.digest


def _hint_codes(rng) -> list[str]:
    cons, vow = "bcdfghklmnprstvz", "aeiou"
    codes: list[str] = []
    while len(codes) < N_HINTS:
        c = (rng.choice(list(cons)) + rng.choice(list(vow)) + "-" + rng.choice(list(cons)).upper() +
             rng.choice(list(vow)).upper())
        if c not in codes:
            codes.append(c)
    return codes


def make_world(rng, regime: str) -> dict:
    codes = _hint_codes(rng)
    hint_action = {c: {} for c in codes}
    for k in KINDS:
        if regime == "novel":
            out_idx = set(rng.choice(N_HINTS, size=3, replace=False).tolist())
            for i, c in enumerate(codes):
                pool = UNCOVERED[k] if i in out_idx else IMAGE[k]
                hint_action[c][k] = int(rng.choice(pool))
        else:
            for c in codes:
                hint_action[c][k] = int(rng.choice(IMAGE[k]))
    return {"regime": regime, "codes": codes, "hint_action": hint_action}


def make_source(rng, world: dict, hint: str, split: str, used: set, deviate: bool = True) -> dict:
    while True:
        sid = "src-" + "".join(rng.choice(list("0123456789abcdef"), size=6))
        if sid not in used:
            used.add(sid)
            break
    act = {}
    for k in KINDS:
        a = world["hint_action"][hint][k]
        if deviate and rng.random() < DEVIATE:
            pool = IMAGE[k] if world["regime"] == "inherited" else list(range(N_ACT[k]))
            pool = [x for x in pool if x != a]
            if pool:
                a = int(rng.choice(pool))
        act[k] = a
    return {"id": sid, "hint": hint, "act": act, "split": split, "sep": str(rng.choice(["/", ".", "-"])),
            "clock12": bool(rng.random() < 0.4), "off": int(rng.choice([-8, -7, -5, -3, -1, 1, 2, 3, 5, 8, 9])),
            "cur": str(rng.choice(["EUR", "USD", "GBP", "CHF"]))}


def _fmt_amount(v: Decimal, nd: int, sep: str) -> str:
    th, dec = (",", ".") if sep == "US" else (".", ",")
    s = f"{v:.{nd}f}"
    ip, _, fp = s.partition(".")
    ip = f"{int(ip):,}".replace(",", th)
    return ip + dec + fp


def make_fields(rng, kind: str, src: dict) -> dict:
    """Raw fields rendered from a random truth event under the SOURCE's true action."""
    a = src["act"][kind]
    if kind == "date":
        order = MENU["date"][a][0]
        off = src["off"]
        day, month, year = int(rng.integers(1, 29)), int(rng.integers(1, 13)), int(rng.choice([2024, 2025, 2026]))
        if rng.random() < 0.4:
            hh = int(rng.integers(0, off)) if off > 0 else int(rng.integers(24 + off, 24))
        else:
            hh = int(rng.integers(0, 24))
        x, y = (day, month) if order == "DMY" else (month, day)
        return {"a": x, "b": y, "y": year, "hh": hh, "mm": int(rng.integers(0, 60)), "off": off}
    if kind == "week":
        system = MENU["week"][a]
        d = dt.date(2021, 1, 1) + dt.timedelta(days=int(rng.integers(0, 2922)))
        y, w = _wk_label(d, system)
        return {"y": y, "w": w, "dow": d.weekday()}
    if kind == "amount":
        sep, _ = MENU["amount"][a]
        nd = 3 if rng.random() < 0.7 else 2
        third = int(rng.choice([5, 5, 5, 0, 1, 2, 3, 4, 6, 7, 8, 9])) if nd == 3 else 0
        cents = int(rng.integers(100, 400000)) if rng.random() < 0.7 else int(rng.integers(100, 99900))
        v = Decimal(cents) / 100 + (Decimal(third) / 1000 if nd == 3 else Decimal(0))
        return {"amt": _fmt_amount(v, nd, sep)}
    A, R, V = int(rng.integers(5, 61)), int(rng.integers(2, 31)), int(rng.integers(1, 7)) if rng.random() < 0.6 else 0
    n, total = {0: (A, A + R + V), 1: (R, A + R), 2: (R, A + R + V), 3: (A + V, A + R + V)}[a]
    return {"n": n, "total": total, "void": V}


def render(rng, kind: str, f: dict, src: dict, split: str, label_pol: str | None = None) -> str:
    body_fmt = TEMPLATES[kind][split][int(rng.integers(len(TEMPLATES[kind][split])))]
    head_fmt = HEADERS[split][int(rng.integers(len(HEADERS[split])))]
    v = {"SRC": src["id"], "HINT": src["hint"]}
    if kind == "date":
        sep = src["sep"]
        v["DATE"] = f"{f['a']:02d}{sep}{f['b']:02d}{sep}{f['y']}"
        v["TIME"] = (f"{f['hh'] % 12 or 12}:{f['mm']:02d} {'PM' if f['hh'] >= 12 else 'AM'}" if src["clock12"]
                     else f"{f['hh']:02d}:{f['mm']:02d}")
        v["OFF"] = f"{f['off']:+03d}"
    elif kind == "week":
        v.update(W=f["w"], Y=f["y"], DOW3=DOW3[f["dow"]], DOWL=DOWL[f["dow"]])
    elif kind == "amount":
        v.update(AMT=f["amt"], CUR=src["cur"])
    else:
        v.update(N=f["n"], TOTAL=f["total"], VOID=f["void"], LABEL=label_pol)
    return _render(head_fmt, v) + " " + _render(body_fmt, v)


def count_label(rng, a: int, split: str) -> str:
    """A polarity word consistent with what n counts under the source's true action, or a neutral word."""
    sem = "pos" if a in (0, 3) else "neg"
    pol = sem if rng.random() < 0.5 else "neu"
    return str(rng.choice(LABELS[split][pol]))


def make_record(rng, kind: str, src: dict, split: str) -> Rec:
    f = make_fields(rng, kind, src)
    label = count_label(rng, src["act"][kind], split) if kind == "count" else None
    text = render(rng, kind, f, src, split, label)
    return finish(text, kind, src, src["act"][kind], split)


def finish(text: str, kind: str, src: dict, true_action: int, split: str, hint_truth_action: int | None = None) -> Rec:
    o = parse(text)
    outs = tuple(apply(kind, a, o.fields) for a in range(N_ACT[kind]))
    truth = outs[true_action if hint_truth_action is None else hint_truth_action]
    if truth is None:
        raise AssertionError(f"true action invalid on {text!r}")
    return Rec(o, truth, digest(truth), outs, tuple(outs[expert_action(j, o)] for j in range(3)), true_action,
               src["id"], split, {"act": dict(src["act"])})


def make_pairs(rng, world: dict, used: set) -> list[tuple[Rec, Rec]]:
    """Same raw body, two hint tokens whose actions give different valid outputs (deviation off)."""
    pairs = []
    codes = world["codes"]
    for k in KINDS:
        got, tries = 0, 0
        while got < PAIRS_PER_KIND and tries < 4000:
            tries += 1
            ha, hb = rng.choice(codes, size=2, replace=False)
            aa, ab = world["hint_action"][ha][k], world["hint_action"][hb][k]
            if aa == ab:
                continue
            sa = make_source(rng, world, str(ha), "flip", used, deviate=False)
            sb = dict(make_source(rng, world, str(hb), "flip", used, deviate=False))
            f = make_fields(rng, k, sa)
            label = count_label(rng, aa, "test") if k == "count" else None
            text_a = render(rng, k, f, sa, "test", label)
            text_b = text_a.replace(sa["id"], sb["id"]).replace(sa["hint"], sb["hint"])
            ra = finish(text_a, k, sa, aa, "flip")
            oa = parse(text_b)
            ob = apply(k, ab, oa.fields)
            if ob is None or ob == ra.truth:
                continue
            rb = finish(text_b, k, sb, ab, "flip")
            pairs.append((ra, rb))
            got += 1
    return pairs


def make_stream(seed_base: int, stream: int, regime: str) -> dict:
    rng = np.random.default_rng([int(seed_base), int(stream), 0])
    world = make_world(rng, regime)
    used: set = set()
    out = {"world": world, "practice": [], "test": [], "pairs": [], "sources": {"practice": [], "test": []}}
    for split, n_src, per in (("practice", PRACTICE_SOURCES, PRACTICE_PER), ("test", TEST_SOURCES, TEST_PER)):
        hints = [world["codes"][i % N_HINTS] for i in range(n_src)]
        rng.shuffle(hints)
        for h in hints:
            s = make_source(rng, world, h, split, used)
            out["sources"][split].append(s)
            for k in KINDS:
                out[split].extend(make_record(rng, k, s, split) for _ in range(per))
    out["pairs"] = make_pairs(rng, world, used)
    order = rng.permutation(len(out["practice"]))
    out["practice"] = [out["practice"][i] for i in order]
    return out
