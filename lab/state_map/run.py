"""Reuse the registered frozen extractor, with a distinct input lock."""

from pathlib import Path

import hydra

from lab.active_voice.run import ROOT, execute


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="state_map")
def main(cfg):
    execute(cfg, Path(__file__).parent)


if __name__ == "__main__":
    main()
