# Reproduce the second-bank transfer test

From a repository clone on the research branch, in a virtual environment, install `numpy==2.5.5` (tested Python 3.12.3, Linux). Start with the report audit. No model or network access is required.

```sh
python -m lab.rehearsal_transfer.audit
```

For fresh re-execution from the same data install `hydra-core==1.3.8` or the matching project environment. In a clean git checkout run:

```sh
ROOT=$(mktemp -d)
bash lab/rehearsal_transfer/execute.sh "$ROOT" smoke
bash lab/rehearsal_transfer/execute.sh "$ROOT" trial
```

Each stage requires a new output directory. Do not edit tracked files between stages. Use a Python on PATH with NumPy and Hydra. The scripts restrict BLAS threads to one per worker. The first run uses only a fabricated fixture. The full trial uses two CPU workers and produces about half a GiB of local checkpoints. Results are in `$ROOT/trial/grade/result.json`. Hardware and linear algebra settings can change close decisions. The first command post-checks the original committed records, not a fresh training run. The `--pack` option is an author-side packaging operation, **not** part of ordinary replay; it refuses an existing receipt directory.

The [design](PROTOCOL.md) and [results](../experiments/results/2026-12-18-rehearsal-transfer/summary.md) specify data, arms and caveats. Source [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data), Casanueva et al. (2020), CC BY 4.0. The transformed extract uses the same license. Features in `data/` are losslessly packed two-byte BF16 bit patterns of the raw request view, not model weights. This is a public derivative, not a privacy guarantee. `extract.py` requires the original archive only to *regenerate* those committed files; it is unnecessary for replay. No personal data collection, API key or accelerator needed.
