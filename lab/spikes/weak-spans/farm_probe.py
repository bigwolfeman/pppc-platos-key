"""Small controlled CPU diagnostic, NOT a SelfImprove-Bench score. See NOTES.md."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import torch
from benches.farm import farm_planner as farm
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.introspection.review import review_prompt
from lab.introspection.signals import chat, encode, fit_key, key_scores, measure
from lab.introspection.types import Episode, Step
from platokey.models import load

PIN = "569438708d3de1989ba9cbcd0667bf79d2cc5d30"
ACTIONS = ["Plant one", "Skip it"]


def scenes():
    for seed in range(41000, 41100):
        task = farm.generate_task(3, seed=seed, task_id=f"dev-{seed}")
        catalog = task["crop_catalog"]
        names = sorted(catalog, key=lambda k: (catalog[k]["seed_price"], k))[:3]
        if sum(catalog[k]["seed_price"] for k in names) > task["initial_money"]:
            continue
        rng = random.Random(seed)
        rng.shuffle(names)
        offsets = rng.sample([-2, -1, 0, 1, 2], 3)
        yield (
            task,
            [
                (k, task["duration_days"] - catalog[k]["maturity_days"] + delta)
                for k, delta in zip(names, offsets, strict=True)
            ],
        )


def payoff(task, offers, choices):
    # Construct a legal Farm plan without giving the actor future outcomes.
    days = defaultdict(lambda: {"buy_seeds": [], "plant": [], "harvest": [], "sell": []})
    for (name, start), choice in zip(offers, choices, strict=True):
        if choice:
            continue
        crop = task["crop_catalog"][name]
        end = start + crop["maturity_days"]
        item = {"crop": name, "quantity": 1}
        for op in ("buy_seeds", "plant"):
            days[start][op].append(item)
        if end <= task["duration_days"]:
            days[end]["harvest"].append(item)
            days[end]["sell"].append({"crop": name, "quantity": crop["yield_per_harvest"]})
    plan = {"task_id": task["task_id"], "days": [{"day": i, **d} for i, d in sorted(days.items())]}
    return farm.simulate_plan(task, plan)["profit"]


def oracle(task, offers, choices):
    base = payoff(task, offers, choices)
    gains = []
    for i in range(len(offers)):
        alt = choices.copy()
        alt[i] = 1 - alt[i]
        gains.append(payoff(task, offers, alt) - base)
    return base, gains


def instructions(task, offers):
    rule = (
        f"Maximize cash by day {task['duration_days']} inclusive. You can afford every offer. Each is independent. "
        "Harvest day = planting day + maturity. A mature crop sells automatically; otherwise its seed cost is lost."
    )
    texts = []
    for name, start in offers:
        c = task["crop_catalog"][name]
        texts.append(
            f"{name}: plant day {start}, maturity {c['maturity_days']} days, seed cost {c['seed_price']}, sale revenue {c['yield_per_harvest'] * c['fruit_price']}."
        )
    return rule, texts


def top(xs):
    return xs.index(max(xs)) + 1


def review(host, ep):
    # One next-token distribution on the entire visible record. No counterfactuals or reference profit.
    prefix = chat(host.tok, review_prompt(ep, choices=True))
    labels = []
    for k in range(len(ep.steps) + 1):
        seq, n = encode(host.tok, prefix, str(k), 2048)
        assert len(seq) == n + 1
        labels.append(seq[-1])
    with torch.inference_mode():
        z = host.model(input_ids=torch.tensor([seq[:n]], device=host.device), use_cache=False, logits_to_keep=1).logits[
            0, 0, labels
        ]
    return z.float().tolist(), n


def run_case(task, offers, host, key):
    rule, texts = instructions(task, offers)
    start = time.monotonic()
    jobs = [
        (chat(host.tok, rule + "\n" + offer + "\nChoose: Plant one or Skip it."), a) for offer in texts for a in ACTIONS
    ]
    signals = measure(host, jobs, host.n_layers // 2 - 1, limit=512)
    choices = []
    states = []
    nll = []
    gaps = []
    scores = []
    for a, b in zip(signals[::2], signals[1::2], strict=True):
        assert len(a.logp) == len(b.logp) == 2 and torch.equal(a.state, b.state)
        choice = int(b.nll < a.nll)
        choices.append(choice)
        states.append(a.state)
        nll.append(min(a.nll, b.nll))
        gaps.append(abs(a.nll - b.nll))
        scores.append([a.logp, b.logp])
    base = payoff(task, offers, choices)
    ep = Episode(
        rule, tuple(Step(t + " Decision: " + ACTIONS[j], "") for t, j in zip(texts, choices, strict=True)), base
    )
    z, n = review(host, ep)
    ks = key_scores(key, states)
    picks = {"self_review": z.index(max(z)), "surprise": top(nll), "small_gap": top([-x for x in gaps]), "last": 3}
    if ks is not None:
        picks["activation"] = top(ks)
    # Selection has occurred before calling the scorer on any alternative.
    _, gains = oracle(task, offers, choices)
    return (
        {
            "case": task["task_id"],
            "inputs": texts,
            "decisions": choices,
            "reward": base,
            "logp": scores,
            "nll": nll,
            "gap": gaps,
            "review_logits": z,
            "review_tokens": n,
            "key": ks,
            "picks": picks,
            "profits_if_flipped_minus_actual": gains,
            "seconds": time.monotonic() - start,
        },
        states,
        ep,
    )


def summarize(rows):
    output = {}
    positive = [r for r in rows if max(r["profits_if_flipped_minus_actual"]) > 0]
    for arm in rows[0]["picks"]:
        chosen = [([0] + r["profits_if_flipped_minus_actual"])[r["picks"][arm]] for r in positive]
        output[arm] = {
            "useful": sum(v > 0 for v in chosen),
            "best": sum(v == max(r["profits_if_flipped_minus_actual"]) for v, r in zip(chosen, positive, strict=True)),
            "harmful_if_flipped": sum(v < 0 for v in chosen),
            "false_alarms": sum(r["picks"][arm] != 0 for r in rows if r not in positive),
            "abstained": sum(r["picks"][arm] == 0 for r in rows),
        }
    return {
        "episodes": len(rows),
        "with_improvement": len(positive),
        "random_expected_useful": sum(sum(v > 0 for v in r["profits_if_flipped_minus_actual"]) / 3 for r in positive),
        "methods": output,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    head = subprocess.check_output(
        ["git", "-C", str(Path(farm.__file__).parent), "rev-parse", "HEAD"], text=True
    ).strip()
    assert head == PIN
    torch.manual_seed(0)
    host = load(OmegaConf.load("configs/models/cpu_qwen35_08b.yaml").host)
    print(host.pin(), flush=True)
    root = Path("ignored/weak-spans")
    root.mkdir(exist_ok=True, parents=True)
    bank = []
    labels = []
    key = None
    rows = []
    for j, (task, offers) in enumerate(scenes()):
        if j == 4:
            key = fit_key(bank, labels)
        if j == 12 or (args.smoke and j == 1):
            break
        row, states, _ = run_case(task, offers, host, key)
        rows.append(row)
        if j < 4:
            bank.extend(states)
            labels.extend(v > 0 for v in row["profits_if_flipped_minus_actual"])
        print("development", j + 1, "seconds", round(row["seconds"], 2), "state dimension", len(states[0]), flush=True)
        write_json(
            root / ("smoke.json" if args.smoke else "dev.json"),
            {"pin": host.pin(), "upstream": PIN, "rows": rows, "sha": digest(rows)},
        )
    if not args.smoke:
        assert len(rows) == 12
        print(json.dumps(summarize(rows[4:]), indent=2))
        write_json(root / "summary.json", summarize(rows[4:]))


if __name__ == "__main__":
    main()
