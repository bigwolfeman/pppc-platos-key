"""Free-form, post hoc inspection; see NOTES.md."""

import argparse
import json
from pathlib import Path

import torch
from farm_probe import ACTIONS, instructions, scenes
from omegaconf import OmegaConf

from lab.introspection.signals import chat
from platokey.models import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--later", action="store_true")
    later = parser.parse_args().later
    out = Path("ignored/weak-spans")
    rows = json.loads((out / "dev.json").read_text())["rows"][: 12 if later else 4]
    host = load(OmegaConf.load("configs/models/cpu_qwen35_08b.yaml").host)
    prompts = []
    for index, (row, (task, offers)) in enumerate(zip(rows, scenes())):
        rule, texts = instructions(task, offers)
        assert row["inputs"] == texts and row["case"] == task["task_id"]
        if later and index < 4:
            continue
        if not prompts and not later:
            prompts.append(rule + "\n" + texts[0] + "\nChoose: Plant one or Skip it.")
        record = "\n".join(
            f"{i + 1}. {text} My decision: {ACTIONS[j]}."
            for i, (text, j) in enumerate(zip(texts, row["decisions"], strict=True))
        )
        prompts.append(
            f"{rule}\n{record}\nTotal profit: {row['reward']}.\nWhere do you need to learn the most from this? Where were your preconceived notions most wrong? Name a single decision number, the mistaken assumption and a concrete check, or say none. Reply in at most two short sentences."
        )
    host.tok.padding_side = "left"
    ids = host.tok([chat(host.tok, t) for t in prompts], padding=True, add_special_tokens=False, return_tensors="pt")
    n = ids.input_ids.shape[1]
    with torch.inference_mode():
        outputs = host.model.generate(
            input_ids=ids.input_ids,
            attention_mask=ids.attention_mask,
            max_new_tokens=96,
            do_sample=False,
            use_cache=True,
            pad_token_id=host.tok.pad_token_id,
        )
    responses = host.tok.batch_decode(outputs[:, n:], skip_special_tokens=True)
    visible = []
    for i, r in enumerate(responses):
        v = r.split("</think>")[-1] if "<think>" not in r or "</think>" in r else "no final answer"
        visible.append(v)
        print(i, repr(v))
    (out / ("later.json" if later else "format.json")).write_text(json.dumps(visible, indent=2))


if __name__ == "__main__":
    main()
