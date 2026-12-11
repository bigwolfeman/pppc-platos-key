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
