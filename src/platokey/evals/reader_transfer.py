"""Stronger-reader transfer: a strong donor reads the evidence; its translated states replace the host's states over the
evidence span. Does the host then answer items it fails with the same evidence in its own context?

This is the PPPC "teacher limit" test. The 9B host could not pull lessons out of long noisy evidence (it scored 0 on
21 of 48 items with all evidence in context). If a stronger reader's computed states transfer, the reading can be done
by a strong model and the host only has to use the result.

Experiment: lab/experiments/planned/2026-12-10-stronger-reader-evidence-transfer.md

Pseudocode:

    screen:  keep items where donor(evidence) is right, host(evidence) is wrong, host(no evidence) is wrong
    for each screened item and each (donor depth, host depth):
        prompt = [instructions][evidence][question]          # identical text for both models
        P      = aligned positions inside the evidence span
        D      = donor state_ld over the prompt (early exit)
        arms:
          host_evidence        host(prompt), no patch                           (control)
          self_replay          state_lh[P] := host's own states                  (gate: equals control)
          donor_rotation       state_lh[P] := rotation(D[P])
          donor_ridge          state_lh[P] := ridge(D[P])
          random_rotation      state_lh[P] := random_rotation(D[P])              (control)
          position_shuffled    state_lh[P] := rotation(D[P]) in shuffled order   (control: content vs order)
          donor_note           host([note written by donor][question])           (text competitor)
          evidence_plus_note   host([evidence][note][question])                  (text competitor)
        correct = gold answer string in the first line of the greedy answer (or MCQ letter argmax)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch

from .. import align, data, extract, hooks, scoring, stats
from ..memtok import _first_line, _strip_think
from ..positions import aligned_positions, encode
from ..runlog import Run
from .common import anchor_texts, load_donors, load_host, short

LETTERS = scoring.LETTERS


def build_prompt(it: dict, evidence: str | None, note: str | None = None) -> tuple[str, tuple[int, int] | None]:
    head = "Read the document and answer the question. Give only the answer.\n\n"
    span = None
    body = head
    if evidence is not None:
        body += "Document:\n"
        s = len(body)
        body += evidence
        span = (s, len(body))
        body += "\n\n"
    if note is not None:
        body += f"Notes:\n{note}\n\n"
    body += f"Question: {it['question']}\n"
    if it.get("options"):
        body += "".join(f"{LETTERS[i]}. {o}\n" for i, o in enumerate(it["options"]))
        body += "Answer with the letter.\nAnswer:"
    else:
        body += "Answer:"
    return body, span


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split("\n")[0].strip()


def _answer(m, it, text, patch_spec=None, max_new=24) -> bool:
    enc = encode(m.tok, text)
    if it.get("options"):
        opt = scoring.single_token_ids(m.tok, [" " + LETTERS[i] for i in range(len(it["options"]))])
        return int(scoring.option_scores(m, enc.input_ids, opt, patch_spec).argmax()) == it["answer_index"]
    # Qwen3.5/3.6 can open with an empty <think> block; without this the first line is "<think>" and every answer is wrong.
    out = _first_line(scoring.greedy(m, enc.input_ids, max_new, patch_spec))
    gold = _norm(it["answer"])
    return bool(gold) and gold in " ".join(_norm(out).split())


def _note(donor, it, max_new):
    p = ("Read the document. Write short notes that keep every fact, name, number and relation needed to answer "
         "questions about it.\n\nDocument:\n" + it["evidence"] + "\n\nNotes:")
    return _strip_think(scoring.greedy(donor, encode(donor.tok, p).input_ids, max_new)).strip()


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    items = []
    for name in t.datasets:
        for it in data.qa_items(cfg.data.qa[name], t.n_per_dataset):
            it["dataset"] = name
            items.append(it)
    host = load_host(cfg)
    run.pin("host", host.pin())
    out = Path(run.out)
    donors = list(cfg.models.donors)
    if len(donors) != 1:
        raise ValueError("reader_transfer uses exactly one donor (the strong reader); run once per donor")
    donor = next(load_donors(cfg))
    run.pin("donor", donor.pin())

    # ---- screen
    screen_path = Path(t.screen_path) if t.get("screen_path") else out / "screen.jsonl"
    if screen_path.exists():
        screen = [json.loads(l) for l in screen_path.read_text().splitlines()]
    else:
        screen = []
        for it in items:
            pe, _ = build_prompt(it, it["evidence"])
            pn, _ = build_prompt(it, None)
            row = {"id": it["id"], "dataset": it["dataset"], "donor_ev": _answer(donor, it, pe),
                   "host_ev": _answer(host, it, pe), "host_none": _answer(host, it, pn)}
            screen.append(row)
        screen_path.write_text("\n".join(json.dumps(r) for r in screen))
    sc = {r["id"]: r for r in screen}
    keep = [it for it in items if sc[it["id"]]["donor_ev"] and not sc[it["id"]]["host_ev"] and not sc[it["id"]]["host_none"]]
    rnd = random.Random(cfg.seed)
    harm = rnd.sample([it for it in items if sc[it["id"]]["host_ev"]], min(t.n_harm_check, sum(r["host_ev"] for r in screen)))
    run.log({"screen/items": len(items), "screen/kept": len(keep), "screen/donor_ev": sum(r["donor_ev"] for r in screen),
             "screen/host_ev": sum(r["host_ev"] for r in screen)})
    if len(keep) < t.min_kept:
        raise RuntimeError(f"screen kept {len(keep)} items (< {t.min_kept}); widen datasets or lengths")

    # ---- maps
    anchors = anchor_texts(cfg)
    pairs = [(donor.layer_at_depth(fd), host.layer_at_depth(fh)) for fd, fh in t.layer_pairs]
    Xw, Yw = extract.paired_anchors_multi(donor, sorted({p[0] for p in pairs}), host, sorted({p[1] for p in pairs}),
                                          anchors, per_doc=cfg.frame.per_doc, max_len=cfg.frame.max_len, seed=cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    maps_by_pair = {(ld, lh): {
        "donor_rotation": align.fit_rotation(Xw[ld].to(dev), Yw[lh].to(dev), scale=cfg.frame.scale),
        "donor_ridge": align.fit_ridge(Xw[ld].to(dev), Yw[lh].to(dev), alpha=cfg.frame.ridge_alpha),
        "random_rotation": align.random_rotation(Xw[ld].to(dev), Yw[lh].to(dev), seed=cfg.seed)} for ld, lh in pairs}

    notes = {}
    if t.note_arm:
        for i, it in enumerate(keep + harm):
            notes[it["id"]] = _note(donor, it, t.note_tokens)
            print(f"[reader_transfer] note {i + 1}/{len(keep) + len(harm)}", flush=True)

    rows = []
    for subset, its in (("screened", keep), ("harm_check", harm)):
        for it in its:
            text, span = build_prompt(it, it["evidence"])
            henc, denc = encode(host.tok, text), encode(donor.tok, text)
            P = aligned_positions(denc, henc, char_lo=span[0] + 1, char_hi=span[1])
            dcap = hooks.run_capture(donor.model, denc.input_ids[None].to(donor.device), sorted({p[0] for p in pairs}))
            hcap = hooks.run_capture(host.model, henc.input_ids[None].to(host.device), sorted({p[1] for p in pairs}))
            row = {"id": it["id"], "dataset": it["dataset"], "subset": subset, "n_patched": len(P)}
            row["host_evidence"] = float(_answer(host, it, text))
            if notes:
                nt, _ = build_prompt(it, None, notes[it["id"]])
                row["donor_note"] = float(_answer(host, it, nt))
                nt2, _ = build_prompt(it, it["evidence"], notes[it["id"]])
                row["evidence_plus_note"] = float(_answer(host, it, nt2))
            for ld, lh in pairs:
                maps = maps_by_pair[(ld, lh)]
                src = dcap[ld][0][P[:, 0].to(dcap[ld].device)].float().to(dev)
                hp = P[:, 1]
                arms = {k: m(src).cpu() for k, m in maps.items()}
                perm = torch.randperm(len(P), generator=torch.Generator().manual_seed(cfg.seed))
                arms["position_shuffled"] = arms["donor_rotation"][perm]
                arms["self_replay"] = hcap[lh][0][hp.to(hcap[lh].device)].cpu()
                for k, v in arms.items():
                    row[f"L{ld}-{lh}:{k}"] = float(_answer(host, it, text, (lh, hooks.replace_at(hp, v))))
            rows.append(row)
            with open(out / "rows.partial.jsonl", "a") as fh:   # survive a killed run (H100 run 2026-12-11 had no progress output)
                fh.write(json.dumps(row) + "\n")
            print(f"[reader_transfer] {subset} {len(rows)} rows done", flush=True)
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    summary = {}
    for subset in ("screened", "harm_check"):
        rs = [r for r in rows if r["subset"] == subset]
        if not rs:
            continue
        arms = [k for k in rs[0] if k not in ("id", "dataset", "subset", "n_patched")]
        s = {k: sum(r[k] for r in rs) / len(rs) for k in arms}
        for ld, lh in pairs:
            k = f"L{ld}-{lh}:donor_rotation"
            s[f"{k}_vs_host_evidence"] = stats.paired_diff([r[k] for r in rs], [r["host_evidence"] for r in rs],
                                                          clusters=[r["dataset"] for r in rs])
            if notes:
                s[f"{k}_vs_donor_note"] = stats.paired_diff([r[k] for r in rs], [r["donor_note"] for r in rs])
        summary[subset] = s
        run.log({f"{subset}/{k}": v for k, v in s.items() if isinstance(v, float)})
    run.finish({"summary": summary, "n_screened": len(keep), "n_harm": len(harm), "donor": short(donor.name)})
    return summary
