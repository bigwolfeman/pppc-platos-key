"""Run the published reader on byte counts alone, with NumPy and no corpus checkout."""

import argparse
import json
from pathlib import Path

import numpy as np

from lab.codec_choice.tools import CODECS, _size_row

HERE = Path(__file__).resolve().parents[1] / "experiments/results/2026-12-16-matched-feedback-tool-choice"


class Selector:
    def __init__(self):
        with np.load(HERE / "weights.npz", allow_pickle=False) as w:
            self.weights = np.stack([w["size"], w["runner"]]).reshape(2, 3, 17)
        self.table = json.loads((HERE / "tables.json").read_text())["gain"]

    def predict(self, n):
        if type(n) is not int or not 64 <= n <= 2**20:
            raise ValueError("expected an integer byte count from 64 through 1048576")
        size, runner = np.argmax(self.weights @ _size_row(n), axis=1)
        table = np.argmax(self.table[str(min(18, n.bit_length() - 1))])
        return {"size": int(size), "runner": int(runner), "table": int(table)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", nargs="+", type=int)
    args = parser.parse_args()
    model = Selector()
    for n in args.lengths:
        print(n, {k: CODECS[v] for k, v in model.predict(n).items()})
