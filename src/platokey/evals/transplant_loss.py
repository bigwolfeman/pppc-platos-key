"""Whole-sequence state transplant: can the host read a stronger model's translated states, and can they make the
host BETTER than itself?

Experiment: lab/experiments/refuted/2026-12-10-stronger-donor-state-transplant.md

Pseudocode:

    for text in held-out texts of each domain (web, code, agent trajectories):
        P = aligned positions (donor token j, host token i ending at the same char)
        L_native = host NLL per token (no patch)
        L_mean   = host NLL with state_lh[P_i] := mean host state            (floor: positions erased)
        L_self   = host NLL with state_lh[P_i] := host's own state           (gate: must equal L_native)
        L_k      = host NLL with state_lh[P_i] := map_k(donor state_ld[P_j]) for each map / donor
        L_pool   = same, with the mean of the mapped states of all donors at positions every donor shares
    recovery_k = (L_mean - L_k) / (L_mean - L_native)        # 1 = native; >1 = better than the host itself
    NLL is scored only on tokens AFTER the first patched position, so every arm scores the same tokens.
"""

from __future__ import annotations

import torch

from .. import align, data, extract, hooks, scoring, stats
from ..positions import aligned_positions, encode
from ..runlog import Run
from .common import check_prefixes, load_donors, load_host, short


@torch.no_grad()
def _nll(host, ids, lh, P_host=None, values=None):
    spec = None
    if P_host is not None:
        spec = (lh, hooks.replace_at(P_host, values))
    return scoring.token_nll(host, ids, spec).cpu()


def run(cfg):
    run = Run(cfg)
    t = cfg.task
    fit, texts_by_dom, manifest = data.document_split(cfg.data.corpora, cfg.frame.anchor_mix, t.eval_mix, cfg.seed)
    anchors = [text for docs in fit.values() for text in docs]
    prefix_len = min(cfg.frame.max_len, t.max_len)
    host = load_host(cfg)
    check_prefixes(host, fit, texts_by_dom, prefix_len)
    run.pin("host", host.pin())
    lh_by_depth = [host.layer_at_depth(f) for f in t.depths]
    lh_list = sorted(set(lh_by_depth))

    # host-side pass: native NLL and per-layer states once per text
    host_enc, host_states, host_nll = {}, {}, {}
    for dom, texts in texts_by_dom.items():
        for k, txt in enumerate(texts):
            key = (dom, k)
            st, enc = extract.states(host, txt, lh_list, t.max_len)
            host_enc[key] = enc
            if k < t.self_gate_docs:  # keep host states only for the self-replay gate docs (CPU memory)
                host_states[key] = {l: v.cpu() for l, v in st.items()}
            host_nll[key] = scoring.token_nll(host, enc.input_ids).cpu()

    mapped: dict = {}   # (dom, k, lh, donor, kind) -> (P_host, values)
    rows = []
    for donor in load_donors(cfg):
        check_prefixes(donor, fit, texts_by_dom, prefix_len)
        dn = short(donor.name)
        run.pin(f"donor/{dn}", donor.pin())
        ld_list = [donor.layer_at_depth(f) for f in t.depths]
        Xw, Yw = extract.paired_anchors_multi(donor, sorted(set(ld_list)), host, lh_list, anchors,
                                              per_doc=cfg.frame.per_doc, max_len=cfg.frame.max_len, seed=cfg.seed)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for ld, lh in zip(ld_list, lh_by_depth):
            maps = {"rotation": align.fit_rotation(Xw[ld].to(dev), Yw[lh].to(dev), scale=cfg.frame.scale),
                    "ridge": align.fit_ridge(Xw[ld].to(dev), Yw[lh].to(dev), alpha=cfg.frame.ridge_alpha),
                    "random_rotation": align.random_rotation(Xw[ld].to(dev), Yw[lh].to(dev), seed=cfg.seed)}
            mu_host = Yw[lh].mean(0)
            for (dom, k), henc in host_enc.items():
                txt = texts_by_dom[dom][k]
                denc = encode(donor.tok, txt, max_len=t.max_len)
                hi = min(henc.offsets[-1][1], denc.offsets[-1][1])
                P = aligned_positions(denc, henc, char_hi=hi)
                P = P[P[:, 1] >= t.skip_first]
                if len(P) < 4:
                    continue
                ds = hooks.run_capture(donor.model, denc.input_ids[None].to(donor.device), [ld])[ld][0]
                src = ds[P[:, 0].to(ds.device)].float()
                for kind, m in maps.items():
                    mapped[(dom, k, lh, dn, kind)] = (P[:, 1], m(src.to(dev)).cpu())
                mapped[(dom, k, lh, "_", "mean")] = (P[:, 1], mu_host.expand(len(P), -1).clone())
        del donor

    # score every arm on the host
    for lh in lh_list:
        for (dom, k), henc in host_enc.items():
            ids = henc.input_ids
            arms = {key[3] + ":" + key[4]: val for key, val in mapped.items() if key[:3] == (dom, k, lh)}
            if "_:mean" not in arms:
                continue
            P_host = arms["_:mean"][0]
            start = int(P_host.min())  # score tokens after the first patched position (NLL index t predicts t+1)
            res = {"native": float(host_nll[(dom, k)][start:].mean())}
            if (dom, k) in host_states:
                self_vals = host_states[(dom, k)][lh][P_host]
                res["self"] = float(_nll(host, ids, lh, P_host, self_vals)[start:].mean())
            for name, (P, vals) in arms.items():
                res[name] = float(_nll(host, ids, lh, P, vals)[start:].mean())
            # pooled donors at positions shared by every donor (same host positions only)
            rot = {n: v for n, v in arms.items() if n.endswith(":rotation")}
            if len(rot) > 1:
                common = set(rot[next(iter(rot))][0].tolist())
                for P, _ in rot.values():
                    common &= set(P.tolist())
                if common:
                    cp = torch.tensor(sorted(common))
                    pooled = torch.stack([v[torch.searchsorted(P, cp)] for P, v in rot.values()]).mean(0)
                    res["pooled:rotation"] = float(_nll(host, ids, lh, cp, pooled)[start:].mean())
            rows.append({"domain": dom, "doc": k, "lh": lh, "lh_type": host.layer_types()[lh],
                         "frac_patched": len(P_host) / len(ids), **res})

    summary = {}
    for lh in lh_list:
        for dom in texts_by_dom:
            rs = [r for r in rows if r["lh"] == lh and r["domain"] == dom]
            if not rs:
                continue
            skip = {"domain", "doc", "lh", "lh_type", "frac_patched", "native", "_:mean"}
            arms = sorted({a for r in rs for a in r} - skip)
            out = {}
            for a in arms:
                rr = [r for r in rs if a in r]
                rec = [(r["_:mean"] - r[a]) / max(1e-6, r["_:mean"] - r["native"]) for r in rr]
                out[a] = {"recovery": float(sum(rec) / len(rec)), "n_docs": len(rr),
                          "nll_minus_native": stats.paired_diff([r[a] for r in rr], [r["native"] for r in rr])}
            summary[f"L{lh}/{dom}"] = out
            run.log({f"recovery/L{lh}/{dom}/{a}": v["recovery"] for a, v in out.items()})
    run.finish({"summary": summary, "rows": rows, "document_split": manifest})
    return summary
