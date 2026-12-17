"""Same frozen bank capture; only workloads and lock differ."""

import hydra

from lab.format_bridge.run import ROOT, encoding, execute, writer

from .build import HERE


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="return_gate")
def main(cfg):
    execute(cfg, HERE, writer, encoding, ["repeat", "zero", "last", "spread", "pin", "resume", "budget"])


if __name__ == "__main__":
    main()
