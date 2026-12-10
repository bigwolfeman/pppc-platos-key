# Source

`platokey/` is the experiment harness: the map library, the residual-stream hooks and one module per task. It is not a memory product. New tasks go in `platokey/evals/<name>.py` with a `run(cfg)` and a matching `configs/task/<name>.yaml`. A memory component that proves itself in `lab/` is promoted here only after the owner reviews it (root AGENTS.md).

Contracts that every task relies on: [platokey/AGENTS.md](platokey/AGENTS.md).
