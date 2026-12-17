# Reproduce an outcome-trained address

Tutorial · first clone `pppc/home-decision-replay` and enter the repository. Use Python 3.12 with NumPy. No torch, model, network or GPU is used for the demo. For a different machine, export to an empty destination and copy the resulting folder. No private database inputs or background service.

```sh
python -m lab.portable_learn.demo
# Or extract the required subset from a Git checkout and run outside it:
mkdir ../pppc-learn
git archive HEAD lab/portable_learn lab/portable_route/workload.py lab/portable_route/__init__.py | tar -x -C ../pppc-learn
cd ../pppc-learn
python -m lab.portable_learn.demo
```

This is an **engineering reproduction** of the [registered return study](../experiments/successes/2026-12-17-return-trained-switch.md), not a new statistical trial. Freeze selection before export: take stream **0** regardless of performance, its 16 uniform observations from the registered budget, and all 16 held-out families in that stream under just the two practiced expressions. Use both original BF16 label views; no quantization after capture. Different streams have different inherited readers. The result on this particular stream may be better or worse than the average.

```
load old gate and old value weights + 16 frozen practice states, no test data
measure both alternative costs with stock in-memory SQLite and verify answers against arithmetic
compare the two branches' chosen plans; fit a centered gate to strict return comparisons alone
write gate and untouched value vectors in a temporary directory
start a clean Python process; use inference weights and test activation vectors, not practice states or outcomes
only after prediction: remeasure fixed test plan costs and compare with sealed choices and costs
```

The SQLite VM step counts depend on the local library. Report differences; never substitute archived tick labels silently. The default demonstration measures local executions; `--recorded` explicitly uses archived numeric costs for exact replay, independent of SQLite. Serving never sees targets or interpreter tags. `data/` contains a small fixed extract from the original public synthetic workloads, not a genuine new Qwen inference. `extract.py` is for rebuilding it with an archived capture; **only** this extraction step requires PyTorch. Future readers require the same model revision, layer, final-token position, two prompt orders and state conventions described in `../query_voice/PROTOCOL.md`. The labels are *which existing proposal won*, not the identity of the instruction. See [the prior reader](../portable_route/README.md) for the architecture and ABI. Cost counts cover SQL work only. No claim that the model beats a task-specific formula or repays practice by the end of 16 test families.

## Expected checkpoint

On SQLite 3.45.1 and on the archived costs, nine of 16 jobs distinguished the experts. Replacing only the gate improved 12 new decisions, hurt six, and left 14 tied: 20/32 optimal before, 26/32 after. On this fixed stream, 22,026 practice ticks for **both** plans compare with only 291 saved in the test. This is not a net calculation: a plan had to run anyway, and host cost is excluded. The full result uses all 32 streams. The extracted data correspond to the [original frozen run](../experiments/results/2026-12-17-return-trained-switch/capture-seal.json); `python -m lab.portable_learn.extract CAPTURE_FOLDER NEW_DATA_FOLDER` recreates this subset from its two raw tensor files, not from the model. The learning code never sees the job metadata used by the local executor. A frozen policy with two wrong choices cannot learn a third action through this update.
