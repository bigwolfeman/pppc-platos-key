# Moving authority: CPU readiness and writer audit · 2026-12-12

**The 9B primary prediction has not been scored in this audit.** This is a CPU measurement of the writer, task construction and scripted comparators, not a verdict about the language model. The [method](PROTOCOL.md) and [test cue inventory](history.py) were locked before the writer saw any test reviews. Code commit `142115f`. The [frozen memory](prior/registered.json) contains only synthetic records, development-fit weights, and old review outputs. The [audit](prior/audit.json) binds the later prompts, including both renderings, to that memory. Do not regenerate another set if a host scores poorly.

## What was measured

The two reports originally share no positive conditions: one has both, the other neither. The old action identifies the chosen report but not which of the two conditions justified choosing it. The review specifies the priority. Later, a single property moves to the other report. The task requires changing trust if that property mattered and preserving trust if it did not. A pair needs both choices right. Swapping the user's goal inverts both correct choices while keeping the rest of the evidence fixed.

- A signed bag-of-words ridge writer fitted to 96 independent development reviews read only the cue phrases in the old two-clause review. It selected the right criterion on **112/128**, abstained on 16, and selected the wrong criterion on none. This is **14 out of 16 shared cue pairs** working, not 128 independent phrasings. Two individual cues also occur verbatim in development; no complete cue pair does. Reversing the two clauses left all 128 extraction outcomes unchanged.
- All abstentions came from `takes precedence` vs `of secondary interest`, and `must be present` vs `makes no difference`. The fixed writer was not retuned. A missing criterion counts as failure in the scripted tool audit; for the language model it falls back to the incident alone. These describe a restricted input grammar, not unstructured human feedback.
- With the correct criterion the structured checker solves **128/128** by construction. With the learned writer and direct access to the fixture's semantic dictionary it solves **112/128**. Always taking the previously trusted source solves **0/128** pairs. Neither ceiling measures how well a model reads current evidence.
- A [text-only word matcher](../spikes/authority-lexical/NOTES.md) without that dictionary still solves **98/128** from the true criterion and **85/128** with extracted criteria. The remaining 30 are a useful prespecified-before-host diagnostic but not a different primary cohort. Software contributes only four of them.

## Resume

Use Python 3.12 in the project environment. No model downloads or rental for these checks. The exact grid is 64 scenarios × 2 policies × 2 edits × 2 renderings, 512 requests. The 11 routing arms plus source probe give 6,144 logical slots, 4,096 unique prompts. Pinned 9B tokenizer preflight passed on all prompts, including bare single-token source names, native chat and maximum length 235 under a 512-token cap.

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
python -m lab.authority.run mode=check root=lab/authority
python lab/spikes/authority-lexical/check.py lab/authority/prior
python -m pytest tests/unit/test_authority*.py -q
```

For a new measurement only after approval, copy the tracked `lab/authority/prior` directory into a fresh ignored `ignored/authority/` root. Do not include any practice model's cache. Verify the inventory with `mode=check` first. Run the pinned 9B in `mode=smoke` then `mode=registered` in separate processes on the same clean checkout. Restore both archives locally, validate their hashes and run `mode=verify`. The 0.8B model is engineering only. Never let a smaller reader stand in for the 9B verdict. See [protocol](PROTOCOL.md) for exact resource limits and checks. Keep this package frozen; adding even an unrelated Python sibling changes its source digest.
