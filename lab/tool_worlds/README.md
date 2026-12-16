# Priced compression choice

Real compression with a decoder-memory proxy (traced peak for zlib and xz, manual formula for bz2), six fixed actions, and a price per KiB of decoder memory that changes per world. Question and verdicts: [trial](../experiments/successes/2026-12-16-tool-worlds-priced-choice.md) and [follow-up](../experiments/refuted/2026-12-16-tool-worlds-fresh-prices.md). Rules, split, choosers and gates: [PROTOCOL.md](PROTOCOL.md). Reads pinned public archives as data only (never extracts or executes); commits aggregates and digests, not corpus bytes.

- `actions.py`: encode, decode, traced decoder memory. `corpus.py`: family rules and digest exclusion. `features.py`: serve-time features. `policies.py`: fixed, table, ridge and gap choosers. `stats.py`: whole-group interval. `run.py`: stages. `summarize.py`: Markdown.
- Run: `lab/tool_worlds/execute.sh ARCHIVES ROOT smoke|trial|followup` from the repository root; config in `configs/tool_worlds.yaml`; tests in `tests/unit/test_tool_worlds*.py`.
- A price table is not a CPU-time claim; only memory is priced. Not an official benchmark.
