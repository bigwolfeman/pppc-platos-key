"""Key swap and dark-memory rescue (Plato's Key replication on the hybrid host).

Experiment: lab/experiments/planned/2026-12-10-frame-transfer-hybrid-host.md

Pseudocode:

    facts known by BOTH donor and host (host top-1 == first answer token, same for donor)
    split subjects: fit half (fact-anchored maps) / test half
    for each (donor layer ld, host layer lh) in the depth grid:
        maps: rotation fitted on web+code+agent anchors, rotation fitted on fit-half subject keys,
              ridge (web), random rotation, shuffled rotation, and self (host's own key; ceiling)
        for (A, B) pairs in the same relation with different answers:
            key = map(donor_state_ld(prompt_A)[last subject token])
            run host on prompt_B with state_lh[last subject token] := key
            success = host top-1 == first token of answer_A
    dark memories: donor recalls, host misses on the direct prompt, host passes a 3-shot prompt
        rescue = host direct prompt with its own subject key replaced by the mapped donor key of the SAME fact
"""

from __future__ import annotations

import random
from collections import defaultdict

import torch

from .. import align, batching, data, extract, stats
from ..runlog import Run
from .common import anchor_texts, load_donors, load_host, short


def _tid(tok, prompt: str, target: str) -> int:
    s = target if prompt.endswith(" ") else " " + target
    return tok(s, add_special_tokens=False)["input_ids"][0]


def _known(m, facts, bs):
    """Per fact: (top1 == answer token, answer token id)."""
    tids = [_tid(m.tok, f["prompt"], f["target"]) for f in facts]
    ok = []
    for i in range(0, len(facts), bs):
        chunk = facts[i:i + bs]
        b = batching.make_batch(m.tok, [f["prompt"] for f in chunk], m.tok.pad_token_id)
        top = batching.last_logits(m.model, b, m.device).argmax(-1).cpu()
        ok += [int(t) == tids[i + j] for j, t in enumerate(top)]
    return ok, tids


def _keys(m, facts, layers, bs):
    out = {l: [] for l in layers}
    for i in range(0, len(facts), bs):
        chunk = facts[i:i + bs]
        texts = [f["prompt"] for f in chunk]
        b = batching.make_batch(m.tok, texts, m.tok.pad_token_id)
        pos = batching.span_last_positions(b, texts, [f["subject"] for f in chunk])
        cap = batching.capture_rows(m.model, b, layers, pos, m.device)
        for l in layers:
            out[l].append(cap[l].cpu())
    return {l: torch.cat(v) for l, v in out.items()}


def _swap(host, facts_B, keys, lh, target_ids, bs):
    """Host runs prompt_B with its subject key at lh replaced by keys[i]. Returns hit per row (top-1 == target_ids[i])."""
    hits = []
    for i in range(0, len(facts_B), bs):
        chunk = facts_B[i:i + bs]
        texts = [f["prompt"] for f in chunk]
        b = batching.make_batch(host.tok, texts, host.tok.pad_token_id)
        pos = batching.span_last_positions(b, texts, [f["subject"] for f in chunk])
        fn = batching.replace_rows(pos, keys[i:i + bs])
        top = batching.last_logits(host.model, b, host.device, (lh, fn)).argmax(-1).cpu()
        hits += [float(int(t) == target_ids[i + j]) for j, t in enumerate(top)]
    return hits


def _icl_prompt(f, shots):
    return "\n".join(s["prompt"] + " " + s["target"] + "." for s in shots) + "\n" + f["prompt"]


def run(cfg):
    run = Run(cfg)
    ks = cfg.task
    rng = random.Random(cfg.seed)
    facts = data.facts(cfg.data.facts, ks.n_facts)
    host = load_host(cfg)
    run.pin("host", host.pin())
    texts = anchor_texts(cfg)
    results = {"rows": [], "dark": []}
    for donor in load_donors(cfg):
        run.pin(f"donor/{short(donor.name)}", donor.pin())
        ok_h, tid_h = _known(host, facts, ks.batch_size)
        ok_d, _ = _known(donor, facts, ks.batch_size)
        both = [i for i in range(len(facts)) if ok_h[i] and ok_d[i]]
        subjects = sorted({facts[i]["subject"] for i in both})
        rng.shuffle(subjects)
        fit_subj = set(subjects[: len(subjects) // 2])
        fit_idx = [i for i in both if facts[i]["subject"] in fit_subj]
        test_idx = [i for i in both if facts[i]["subject"] not in fit_subj]
        run.log({f"{short(donor.name)}/known_both": len(both), f"{short(donor.name)}/test_facts": len(test_idx)})

        ld_list = sorted({donor.layer_at_depth(f) for f in ks.depth_grid})
        lh_list = sorted({host.layer_at_depth(f) for f in ks.depth_grid})
        Xw, Yw = extract.paired_anchors_multi(donor, ld_list, host, lh_list, texts, per_doc=cfg.frame.per_doc,
                                              max_len=cfg.frame.max_len, seed=cfg.seed)
        test = [facts[i] for i in test_idx]
        fit = [facts[i] for i in fit_idx]
        dk_test = _keys(donor, test, ld_list, ks.batch_size)
        hk_test = _keys(host, test, lh_list, ks.batch_size)
        dk_fit = _keys(donor, fit, ld_list, ks.batch_size)
        hk_fit = _keys(host, fit, lh_list, ks.batch_size)

        by_rel = defaultdict(list)
        for j, f in enumerate(test):
            by_rel[f["relation"]].append(j)
        pairs = []
        for js in by_rel.values():
            for a in js:
                cands = [b for b in js if tid_h[test_idx[b]] != tid_h[test_idx[a]]]
                if cands:
                    pairs.append((a, rng.choice(cands)))
        rng.shuffle(pairs)
        pairs = pairs[: ks.max_pairs]
        A = torch.tensor([p[0] for p in pairs])
        Bf = [test[p[1]] for p in pairs]
        tgt = [tid_h[test_idx[p[0]]] for p in pairs]

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for ld in ld_list:
            for lh in lh_list:
                maps = {
                    "rotation_web": align.fit_rotation(Xw[ld].to(dev), Yw[lh].to(dev), scale=cfg.frame.scale),
                    "rotation_facts": align.fit_rotation(dk_fit[ld].to(dev), hk_fit[lh].to(dev), scale=cfg.frame.scale),
                    "ridge_web": align.fit_ridge(Xw[ld].to(dev), Yw[lh].to(dev), alpha=cfg.frame.ridge_alpha),
                    "random_rotation": align.random_rotation(Xw[ld].to(dev), Yw[lh].to(dev), seed=cfg.seed),
                    "shuffled_rotation": align.shuffled_rotation(Xw[ld].to(dev), Yw[lh].to(dev), seed=cfg.seed),
                }
                arms = {k: _swap(host, Bf, m(dk_test[ld][A].to(dev)), lh, tgt, ks.batch_size) for k, m in maps.items()}
                arms["self_swap"] = _swap(host, Bf, hk_test[lh][A], lh, tgt, ks.batch_size)
                row = {"donor": short(donor.name), "ld": ld, "lh": lh, "ld_frac": (ld + 1) / donor.n_layers,
                       "lh_frac": (lh + 1) / host.n_layers, "lh_type": host.layer_types()[lh], "n_pairs": len(pairs)}
                for k, v in arms.items():
                    row[k] = sum(v) / len(v)
                row["rotation_web_vs_random"] = stats.paired_diff(arms["rotation_web"], arms["random_rotation"])
                row["rotation_web_vs_ridge"] = stats.paired_diff(arms["rotation_web"], arms["ridge_web"])
                row["rotation_web_vs_facts"] = stats.paired_diff(arms["rotation_web"], arms["rotation_facts"])
                results["rows"].append(row)
                run.log({f"swap/{row['donor']}/ld{ld}_lh{lh}/{k}": row[k] for k in arms})

        # dark memories at the best rotation_web layer pair for this donor
        rows_d = [r for r in results["rows"] if r["donor"] == short(donor.name)]
        best = max(rows_d, key=lambda r: r["rotation_web"])
        ld, lh = best["ld"], best["lh"]
        miss = [i for i in range(len(facts)) if ok_d[i] and not ok_h[i]][: ks.max_dark]
        known_h = [i for i in range(len(facts)) if ok_h[i]]
        rel_known = defaultdict(list)
        for i in known_h:
            rel_known[facts[i]["relation"]].append(i)
        dark = []
        for i in miss:
            shots = [facts[j] for j in rel_known[facts[i]["relation"]] if facts[j]["subject"] != facts[i]["subject"]][:3]
            if len(shots) < 3:
                continue
            p = _icl_prompt(facts[i], shots)
            b = batching.make_batch(host.tok, [p], host.tok.pad_token_id)
            if int(batching.last_logits(host.model, b, host.device).argmax(-1)[0]) == tid_h[i]:
                dark.append(i)
        if dark:
            df = [facts[i] for i in dark]
            dk = _keys(donor, df, [ld], ks.batch_size)[ld]
            m_rot = align.fit_rotation(Xw[ld].to(dev), Yw[lh].to(dev), scale=cfg.frame.scale)
            m_rnd = align.random_rotation(Xw[ld].to(dev), Yw[lh].to(dev), seed=cfg.seed)
            tg = [tid_h[i] for i in dark]
            rescue = _swap(host, df, m_rot(dk.to(dev)), lh, tg, ks.batch_size)
            ctrl = _swap(host, df, m_rnd(dk.to(dev)), lh, tg, ks.batch_size)
            results["dark"].append({"donor": short(donor.name), "ld": ld, "lh": lh, "n_miss": len(miss),
                                    "n_dark": len(dark), "rescue": sum(rescue) / len(rescue),
                                    "random_control": sum(ctrl) / len(ctrl),
                                    "rescue_vs_random": stats.paired_diff(rescue, ctrl)})
        del donor  # drop the reference so the generator can free it before the next donor loads
    run.finish(results)
    return results
