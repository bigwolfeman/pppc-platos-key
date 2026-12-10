"""platokey: shared-geometry tools for PPPC (portable activation memory for frozen LLMs).

Modules:
    align      closed-form maps between activation spaces (rotation + scale, ridge, controls)
    positions  token-position matching across tokenizers by character offsets
    hooks      read and write the residual stream of any HF decoder (dense or hybrid)
    models     model loading, layer types, relative depth
    extract    batched state extraction with early exit
    stats      paired bootstrap intervals
    runlog     W&B + result.json with pins
    data       public dataset loaders (ids live in configs/data)
    evals/     one module per task; scripts/run.py dispatches task.name -> evals.<name>.run(cfg)

Design record: docs/constitution.md and .agents/notes/proposed/architecture/2026-12-10-pppc-v2-writer-format-reader.md
"""
