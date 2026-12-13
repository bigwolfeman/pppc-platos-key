# A local mistake detector · engineering spike

```
commit a specific choice or observable prediction before receiving the outcome
choose the check and recovery option before failure; expose only the pending receipt to the checker
match later independent evidence to that receipt, artifact, policy and check; unknown is not wrong
separate predicting an outcome incorrectly from choosing an action that failed a goal
compare with the pre-change control to avoid blaming the actor for an existing failure
open a scoped review ticket on verified contradiction, not on low confidence alone
retain successes, failures and paired alternate outcomes under the identical context
on a later decision consult only resolved past examples; ask for verification, not an automatic memory write
retract invalid evidence; replay after restart; count distinct cases rather than retries
```

This is a CPU-only prototype and an exploratory replay on archived decisions. No new model calls or registered hypothesis. A synthetic failing patch and a real test runner exercise the feedback loop; they cannot establish generalization. The trusted harness owns the checks and the ledger. Model output, including descriptions of tests or a claimed user correction, is never checker evidence. No weight or prompt modification in a live agent.

## Decision rule before running this spike

This is a decision-level detector, not an oracle. A failed check and a bad forecast are different errors. In `answer` mode compare the committed answer to the independent reference. In `effect` mode compare the committed forecast with a measured result and also compare the result to a declared goal. If the control also fails the goal, do not label the change a regression. A failed goal with no matched control has unresolved attribution. An alternative is paired only if registered with the original plan and evaluated against the same criterion. A differing unsupported answer can request verification, not trigger a lesson.

One verified miss opens investigation; at least two distinct cases of the same type under one predecision key put a pattern into rehearsal. Two is a definition of recurrence, not a statistical confidence threshold. A substitute needs repeated rescues; track gains **and** regressions on the whole group including original successes. An observed regression blocks promotion. A predicted net advantage may justify a shadow comparison but never deploys a rule. The practical learning action is to schedule a targeted check **before** the next similar decision. Retracted or contradictory evidence cannot support a lesson. This prototype does not prove a causal explanation.

Offline diagnostic: replay old semantic authority rows where the answerer was given the criterion with the old trace. The paired alternative is the compact criterion with no incident, not a more informed oracle. Never run inference. Key by whether the proposed answer reuses the old report under the **current** table (available before checking). Split sorted families by a fixed seed-0 shuffle into 32 discovery and 32 test families. Record all four history decisions per family but count at most one vote per family per pattern for recurrence; seal alarms before inspecting future reference decisions. Compare test error concentration with a same-budget low-margin alarm and an unconditional policy. Report whether the alternate would rescue mistakes or hurt correct decisions. The score grid and overall contrast have been seen before. This is retrospective, not a new prediction verdict.

A risk cue is fitted on verified, attributable decisions only. For each binary feature supplied before the check, compare action-error fractions on the two sides. Weight each distinct block once within each side. Select the largest positive gap with at least two distinct failing blocks on the higher-risk side and at least one observed alternative context. This is a cheap one-split warning, not an estimate of a causal mechanism or statistical significance. Missing features and unsupported contexts must not silently certify an action. In the code fixture offer both tied scores and negative scores; the detector must choose from before/after evidence. Keep the test context and the candidate action separate. Demonstrate the warning after reopening SQLite on a third patch. Never infer that a passing test proves the whole task or that the proposed fix is safe.

## Additional check after the one-feature replay

The stale-report cue was weaker than a simple confidence margin. Also count disagreements between the neutralized (criterion only) and full (criterion + old trace) prompts on the same archived test events. This screen is more expensive (two reads), and by definition it catches every fix and every regression arising from swapping those two answers. Compare verification workloads, not compute parity. Agreement is not ground truth. Exclude conflicting or withdrawn evidence from future cues; never infer a correct intervention from the disagreement itself.

## Run locally

From the repository root with the Python environment active:

```bash
M=lab/spikes/mistake-detector
python "$M/demo.py"      # real pytest subprocesses on built-in temporary fixtures, no project code
python "$M/replay.py"    # archived decisions only; no model, network or GPU
python -m pytest tests/unit/test_mistake*.py -q
```

The detector is not a prompt. It is a SQLite-backed API outside the actor. [detector.py](detector.py) stores pending expectations, matched observations, warnings and retractions, [monitor.py](monitor.py) accepts controller events, [patch_watch.py](patch_watch.py) binds JUnit tests to decisions, and [pytest_probe.py](pytest_probe.py) parses trusted local reports. It does not automatically watch an editor, train, or deploy. The demo's temporary database is discarded; use your own path for persistent calls.

### Smallest integration

```bash
mkdir -p ignored
export PYTHONPATH="$PWD/lab/spikes/mistake-detector:$PYTHONPATH"
```

```python
from detector import Detector, Key, Finding, fingerprint

# In an agent harness, before execution. Give the same retry the same id.
key = Key('demo','actor-v1','export','contract-v3','roundtrip-v1','empty fields','none','effect')
patch = fingerprint(b'demo: immutable candidate + test snapshot')
with Detector('ignored/watch.sqlite') as watch:
    receipt, prior = watch.begin(key, 'change-001', patch, expected='pass', goal='pass',
                                 features={'contains_blank': True})
    # Schedule a targeted verification if prior['targeted']. Never bypass mandatory checks.

# Later, in a trusted verifier, not in the model. Here the results are illustrative.
with Detector('ignored/watch.sqlite') as watch:
    outcome = watch.observe(receipt, Finding(patch, 'roundtrip-v1', fingerprint(b'demo witness'),
                                              actual='fail', baseline='pass'))
    print(outcome['attribution'], watch.queue()[0]['next'])  # regression investigate
```

Use stable case and independent-block identifiers. Hiding a retry behind a fresh block will double-count it. For a delayed categorical fact, choose `answer` mode, set `expected` to the selected answer and supply `actual` only once an independent reference becomes available. A trusted correction to an earlier preference is evidence; a newly changed preference belongs to a new revision. For effects, `actual` and `baseline` are measured outcomes, not the answer the agent was supposed to pick. No baseline means no attribution, even if the forecast failed. For uncertain evidence use `actual=None`. An `alternative` in answer mode is an independently computed competing answer; a disagreement triggers verification, not a wrong label. In effect mode provide the paired observed effect in `Finding.alternate` for the predeclared recovery. Neither is required to notice an error.

### Event interface

`python lab/spikes/mistake-detector/monitor.py ignored/watch.sqlite queue` prints outstanding review bundles, including case receipts to revisit and positive controls to preserve. The other commands consume one JSON object on stdin. The controller, **not the model**, must own and validate that input:

- `begin`: `key` (the fields of `Key`) and `decision` (keywords of `begin` except key). Save the returned receipt outside model context. `observe`: `receipt` and `finding` (fields of `Finding`). `inspect` takes `receipt`. `retract` takes `receipt` and a short reason code. A contradiction between verified observations quarantines that decision instead of selecting the last arrival.
- `before-patch`: `key` in effect mode, `block`, `artifact`, `baseline`, and optional `features` keyed by test id. A report reference is `{"path":"/local/path/report.xml","exit":1}`. Capture `pytest --junitxml=...` from a known base with the same tests and environment. The result gives `tickets` plus priority test ids. Tests passing before the change have the machine-generated prediction that they will still pass. Existing failures are not fresh regressions.
- `after-patch`: same `key`, `artifact` and `baseline`, returned `tickets`, `after` and `repeat` independent runs of the same patch, a reference `evidence` digest, and optional `alternative` array of two report references. Capture actual exit codes (not `|| true` output). A new regression requires pass → fail → fail. A missing test, skip, error or inconsistent repeat yields no training label. New tests without controls are not blamed on the patch. Do not let the patch replace the test contract.

**Trust boundary:** the receipt associates an earlier decision with an observation. A digest is not proof of authenticity. The controller must isolate untrusted code, independently capture outcomes, authenticate explicit corrections and bind exact artifacts, test code, execution environment and versioned checks. The CLI does not enforce that operating-system boundary. Use an access-controlled local database and short opaque ids; retain the original trace separately under its own privacy policy. This prototype recomputes the small ledger on demand; it is not a concurrent multi-tenant service.

## What happened

The built-in patch changed a stable score sort to a tuple sort, allowing a name to break ties. Two pre-action features were available: ties and negative scores. On each of the first two distinct edits pytest found two new failures and two still-correct ranking cases. A pre-existing failure was not attributed; a skipped check was not graded. Both failing tests on the first edit counted as **one** occasion, not two. After two edits the detector selected `equal_scores`, not `negative_scores`. On the third edit, before any results, a new connection loaded the cue and ran the two priority checks first. Both failed. The two other ranking checks passed. A scripted alternative sorting by score alone rescued all six regressions without breaking a passing case. Eligible for more testing, not automatic adoption. These are controlled variations of one known bug, not independent evidence on software projects.

[Replay](replay.py) is retrospective. In 32 discovery families, incident-plus-criterion made 45/128 mistakes. Compact display fixed 38 and harmed eight, so it was quarantined. In the remaining 32 families, the one-feature warning selected 91/128 decisions and caught 37/47 mistakes; 91 smallest logit gaps caught 40/47. This simple risk cue did **not** beat uncertainty. An extra read without the historical incident disagreed on 50/128 decisions; **40 of those 50** were wrong initially, versus **seven of 78** agreements. At a budget of 50 checks a smallest-gap screen caught 20/47. Full and compact were already scored for all requests. Choosing 50 by gap requires the batch; the extra read costs another forward. Blindly switching would break ten correct choices. This illustrates why a request for verification and a confirmed mistake are separate events. This archived comparison has been inspected before and is not a prospective estimate.
