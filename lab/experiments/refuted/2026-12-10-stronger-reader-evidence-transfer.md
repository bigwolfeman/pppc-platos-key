# Experiment: Stronger reader evidence transfer

Status: refuted

Date proposed: 2026-12-10
Date run: 2026-12-11
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
Artifacts: [results/2026-12-10-stronger-reader-evidence-transfer](../results/2026-12-10-stronger-reader-evidence-transfer/)
Task: `task=reader_transfer` ([src/platokey/evals/reader_transfer.py](../../../src/platokey/evals/reader_transfer.py))

## Question

The PPPC teacher limit: the 9B host often fails to use evidence that sits in its own context. If a stronger model reads the same evidence and its translated states replace the host's states over the evidence span, does the host then answer items it fails with that evidence in its own context? This is the main question of the repo.

## Hypothesis

The host fails these items because its own lower layers do not compute the right representation of a long, noisy evidence span (aggregation, multi-hop links). The 27B computes it. Its states, written into the host's residual stream over the evidence span through the shared frame, give the host's upper layers the computed representation, so the host's answer improves.

## Predictions

Main prediction (only this one answers the Question):

- On screened items (donor right with evidence, host wrong with evidence, host wrong without), `donor_rotation` at the best layer pair scores above `host_evidence` (paired interval above 0, clustered by dataset). Fixed anchor: host_evidence = 0 on screened items by construction.

Other predictions (at most two):

- `donor_rotation` scores above `position_shuffled` (paired interval above 0): the gain comes from the content at each position, not from a generic shift.
- On the harm-check items (host right with evidence), `donor_rotation` is the same as `host_evidence` (paired interval includes 0).

If supported, we do: the stronger-reader route is real. Build the PPPC v2 writer around a strong model: compress its states into a small prior bank (latent note), and test it against the text note on the owner's private benchmark.

If not supported, we do: latent transfer cannot pass the teacher limit at this scale. Compare to `donor_note`: if the text note wins, the program's writer emits text notes and activation space is the compression and portability layer only.

Gates (the run is broken if one fails; gates are not predictions):

- `self_replay` equals `host_evidence` on every item (the patch path is clean).
- The screen keeps at least 40 items. If fewer, add BABILong 32k/64k configs or more HotpotQA rows before running arms.
- `random_rotation` does not score above `host_evidence` on screened items.

## Method

```
datasets: BABILong qa2 / qa3 at 16k (facts hidden in long noise), HotpotQA distractor (multi-hop), QuALITY (long MCQ)
screen: donor(evidence) right AND host(evidence) wrong AND host(no evidence) wrong   -> screened set
        plus 100 items the host gets right with evidence                              -> harm check
prompt = "Read the document and answer..." + Document: <evidence> + Question (+ options)
for (donor depth, host depth) in (0.125, 0.125), (0.25, 0.25), (0.375, 0.375), (0.5, 0.5):
    P = aligned positions inside the evidence span; D = donor state_ld over the same prompt text (early exit)
    arms: host_evidence (control) | self_replay (gate) | donor_rotation | donor_ridge | random_rotation |
          position_shuffled | donor_note (host reads the donor's notes, no evidence) | evidence_plus_note
    answer: greedy, first line, gold string match (MCQ: letter argmax)
```

- One donor per run (`models=qwen_9b_from_27b`). Repeat with a non-Qwen donor in the probe bank.
- Report per dataset; screened and harm-check subsets separately; the donor's own accuracy on harm-check items as context.
- Note: the screen picks items where the host is wrong, so some gain on any arm can be regression to the mean from greedy decoding noise. `random_rotation` and `position_shuffled` measure that floor.
- Throw at the wall (probe bank): write at several layers at once; write only the last 25% of evidence positions; write donor states into the QUESTION positions only (the donor read evidence + question); drop the evidence tokens and give the host only translated states at placeholder positions.

**Method amendment (2026-12-11, written after the run; the Predictions are unchanged).** Budget cut. (1) One layer pair, donor 31 / host 15 (depth 0.5), instead of the four pairs in the plan. (2) `n_per_dataset` 120 for HotpotQA and QuALITY, 100 for each BABILong set (the dataset holds 100), instead of 400. (3) `n_harm_check` 30 instead of 100. (4) `note_tokens` 256 instead of 512. (5) The first run (two layer pairs, 100 harm items, 512-token notes) ran 69 minutes after its screen finished without writing arm results (it had no progress output, so I do not know exactly where it was; the rerun spent about 21 s per 256-token note, which puts note generation for 156 items alone near an hour) and was stopped; its screen (`screen.jsonl`) was reused. (6) Empty `<think>` blocks are stripped before the first answer line (without this every donor answer parsed as `<think>`).

## Results

Run: `python scripts/run.py task=reader_transfer models=qwen_9b_from_27b task.n_per_dataset=120 'task.layer_pairs=[[0.5,0.5]]' task.n_harm_check=30 task.note_tokens=256` with the screen from the first (killed) run reused (`task.screen_path`). 2 x H100, 2294 s for the arm stage plus 20 minutes for the screen in the first run. Data: [results/2026-12-10-stronger-reader-evidence-transfer/](../results/2026-12-10-stronger-reader-evidence-transfer/). One donor layer pair: donor layer 31 and host layer 15 (depth 0.5, the best pair in the frame-transfer experiment). Rotation map, ridge map and random rotation fitted on the same web, code and agent anchors as frame transfer.

Gates: `self_replay` equals `host_evidence` on all 86 items (56 screened, 30 harm-check). `random_rotation` scores 1 of 56 on screened items, not above `host_evidence` (2 of 56). The screen kept 56 items (the plan's floor is 40). Screen counts out of 440 items: donor right with evidence 233; host right with evidence 198; kept 56 (BABILong qa2 15, qa3 13, HotpotQA 11, QuALITY 17).

One thing that does not match the screen: `host_evidence` is 0 on screened items by construction, but the host answers 2 of 56 right when the item is run again (greedy decoding differs between the screen pass and the arm pass). That is the noise floor on this set: 2 of 56 = 0.036.

Screened items (donor right with evidence, host wrong with evidence and without it), n = 56, correct answers out of 56:

| arm | correct | share |
|---|---|---|
| `host_evidence` (control) | 2 | 0.036 |
| `self_replay` (gate) | 2 | 0.036 |
| `random_rotation` (control) | 1 | 0.018 |
| `donor_rotation` | 4 | 0.071 |
| `donor_ridge` | 6 | 0.107 |
| `position_shuffled` (control) | 6 | 0.107 |
| `donor_note` (text competitor, no evidence) | 3 | 0.054 |
| `evidence_plus_note` (text competitor) | 7 | 0.125 |

`donor_rotation` minus `host_evidence`: +0.036, interval [0.000, +0.125] (paired, clustered by dataset); 4 items gained, 2 lost. `donor_rotation` minus `position_shuffled`: 3 gained, 5 lost (shuffled is higher). `donor_rotation` minus `donor_note`: +0.018 [-0.071, +0.107]; 4 gained, 3 lost. `donor_rotation` minus `evidence_plus_note`: 3 gained, 6 lost. By dataset (rotation correct / items): BABILong qa2 0/15, BABILong qa3 2/13, HotpotQA 2/11, QuALITY 0/17. `donor_ridge` got 5 of its 6 on BABILong qa3. About 9,700 host positions were patched per item (median).

Harm-check items (host right with evidence), n = 30 (HotpotQA 13, QuALITY 13, BABILong qa3 4): `host_evidence` 30, `self_replay` 30, `evidence_plus_note` 29, `donor_rotation` 27, `donor_ridge` 27, `position_shuffled` 26, `donor_note` 16, `random_rotation` 17. `donor_rotation` minus `host_evidence`: -0.100 (3 items lost, 0 gained), cluster interval [-0.5, 0.0] over 3 datasets. `donor_rotation` minus `donor_note`: +0.367 [+0.200, +0.533].

Not run: layer pair 0.25 (the first run was killed before arms; see the Method amendment), BABILong 32k, non-Qwen donors, the 400-per-dataset size.

## Verdict

can't tell. `donor_rotation` answers 4 of 56 screened items against 2 of 56 for `host_evidence` (+0.036, interval [0.000, +0.125], 4 items gained and 2 lost). The interval does not lie above 0, and the difference equals the noise floor (the host's own 2 of 56 on items it was screened to fail). The test is too small to answer the question: at most 4 items moved. It is not a verdict on the idea.

The controls point against the content effect: `position_shuffled` scores 6 of 56 and `donor_ridge` 6 of 56, both at or above `donor_rotation`. The text arm `evidence_plus_note` scores 7 of 56. The bigger test is written as a new planned experiment below.

## Updated hypothesis

At one layer pair (donor 31, host 15) and on 56 screened items, writing translated 27B states over the evidence span did not measurably help the 9B answer items it fails (4 of 56 against 2 of 56 from the noise floor), and a shuffled-position control did as well or better (6 of 56). On items the host already answers right, rotation lost 3 of 30 and gained none, so the patch is not free. The text arm that keeps the evidence and adds a 256-token donor note was the best arm (7 of 56 screened, 29 of 30 harm-check). The numbers do not support routing the stronger reader through activation space over the evidence span at this layer; a text note remains the competitor to beat (constitution, Principle 3).

Next, as a NEW planned experiment with fresh predictions (not filed here, because predictions are never backfilled): the same task at `n_per_dataset=400` or more so the screen keeps a few hundred items, the layer pairs 0.25 and 0.375 as well as 0.5, `position_shuffled` as the explicit comparison, and BABILong at 32k where the host's own reading fails more often. Hotpot and QuALITY screened items are mostly cases where the host fails WITHOUT evidence and with it, so some of those may just be too hard for any arm.

## Related

- [docs/reference/pppc-history.md](../../../docs/reference/pppc-history.md) (the teacher limit)
- [Stronger donor state transplant](2026-12-10-stronger-donor-state-transplant.md)
