# PPPC research continuation log

Read latest dated entries first, then [the technical handoff](docs/reference/continual-learning-handoff.md). This is the decision trail, not a list of every run. The experiment records are authoritative for predictions and results.

## 2026-12-17 · Next question: can feedback teach addressing?

At `1e296e5` we had a compact gate and two value functions. The gate needs a direction for expressing the current condition. Routing by closeness of whole states is too coarse; supplying the correct branch produced a large gain on the same state. That suggests **freeze both value functions first**. For each independently executed comparison, evaluate which branch would have reduced cost. Train the gate only where it could matter; count uninformative agreements, ties, and both-wrong cases. Do not train with the true sense, counterpart query or a preferred answer unless marked as a privileged comparator. Require a direct policy trained on exactly the same outcomes, an always-one-branch baseline and an oracle ceiling.

Decision sequence: (1) cheap engineering and retrospective learning curves on the archived bank, (2) independent fresh-family test with new calibration and audit examples, (3) transfer to unseen expressions and a domain without a complete handwritten expert, (4) test branch selection vs updating values on cases where existing options are insufficient, (5) measure verification economics and rejection. Change course if a simple rule wins, a gate has little leverage, or an apparent benefit depends on a repeated phrase. A meaningful result is a deployable small mechanism with measured boundaries, not a requirement that our preferred neural design win.
